#!/usr/bin/env python3
"""Exercise the managed native benchmark on a generated local GGUF, no downloads."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
from tempfile import TemporaryDirectory

import benchmark
import select_profile


def replay(server, generator, work, require_shared):
    model = work / "tiny.gguf"
    subprocess.run([generator, "--write-fixture", model], check=True, timeout=60)
    model_sha = hashlib.sha256(model.read_bytes()).hexdigest()
    image = work / "input.ppm"
    image.write_bytes(b"P6\n56 56\n255\n" + bytes(56 * 56 * 3))
    manifest = work / "pages.jsonl"
    count = 24
    manifest.write_text("".join(json.dumps({"id": str(i), "image": image.name, "reference": "A",
                                            "class": "synthetic"}) + "\n" for i in range(count)))
    for cap in (1, 2):
        output = work / f"cap-{cap}"
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = str(sock.getsockname()[1])
        cmd = shlex.join([str(server), "--host", "127.0.0.1", "--port", port, "--offline",
                          "-t", "1", "--ocr", str(model)])
        args = [str(manifest), str(output), "--unit", "page", "--model", model.name,
                "--model-revision", model_sha, "--model-sha256", model_sha, "--model-file", str(model),
                "--profile", "synthetic", "--hardware", "cpu", "--backend", "crispembed-cpu",
                "--source-revision", "local-test", "--server-command", cmd, "--startup-timeout", "30",
                "--endpoint", f"http://127.0.0.1:{port}/v1", "--prompt", "OCR:", "--max-tokens", str(cap),
                "--warmup", "1", "--concurrency", "4", "--paddle-batch-slots", "4"]
        if require_shared and cap == 2:
            args.append("--require-shared")
        code = benchmark.main(args)
        summary = json.loads((output / "summary.json").read_text())
        rows = [json.loads(line) for line in (output / "records.jsonl").read_text().splitlines()]
        expected = "paddle_limit" if cap == 1 else "verified_eos"
        if (code != int(cap == 1) or summary["completion_evidence_counts"] != {expected: count}
                or len(rows) != count or any(r["text"] != "A" or r["token_ids"] != [3, 2][:cap] for r in rows)):
            raise RuntimeError(f"unexpected managed Paddle benchmark result at cap {cap}")
        if cap == 2:
            select_profile.load_run(output, 0)
        elif summary["truncated"] != count or summary["good"] != 0:
            raise RuntimeError("cap incorrectly accepted as EOS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("generator", type=Path)
    parser.add_argument("--require-shared", action="store_true")
    args = parser.parse_args()
    for key in list(os.environ):
        if key.startswith("CRISPEMBED_"):
            del os.environ[key]
    os.environ["QWEN2VL_OCR_FORCE_CPU"] = "1"
    with TemporaryDirectory() as tmp:
        replay(args.server.resolve(), args.generator.resolve(), Path(tmp), args.require_shared)


if __name__ == "__main__":
    main()
