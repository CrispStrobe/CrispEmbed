"""Run native stage 27 with each pinned Lector alias in an isolated cache."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import register_lector as registry


def replay(cli, root, page, alias, item, url):
    args = [str(cli), "--ocr-pipeline", str(page), "--ocr-engine", "lector",
            "--ocr-rec", alias, "--json", "--ocr-min-chars", "0"]
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("CRISPEMBED_", "HF_"))}
    env.update(CRISPEMBED_QWEN35_OCR="1", CRISPEMBED_LECTOR_OCR="1",
               CRISPEMBED_QWEN35_QUANT="1", CRISPEMBED_CACHE_DIR=str(root))

    def invoke(*extra, reject=None, **changes):
        p = subprocess.run([*args, *extra], cwd=root, env={**env, **changes},
                           text=True, capture_output=True, timeout=1800, stdin=subprocess.DEVNULL)
        if reject is not None:
            if p.returncode != 1 or reject not in p.stderr:
                raise RuntimeError(f"{alias}: unexpected rejection {p.returncode}, {p.stderr[-500:]}")
            return p.stderr
        if p.returncode:
            raise RuntimeError(f"{alias}: stage failed {p.returncode}, {p.stderr[-500:]}")
        return json.loads(p.stdout)["full_text"].strip()

    if any(root.iterdir()):
        raise ValueError("Expected an empty cache")
    gate = "lector needs --ocr-rec"
    invoke("--offline", "--ocr-prompt", "override", reject=gate)
    invoke("--offline", CRISPEMBED_LECTOR_OCR="0", reject=gate)
    invoke("--offline", CRISPEMBED_QWEN35_OCR="0", reject=gate)
    miss = invoke("--offline", reject="is not cached and offline mode is on")
    if url not in miss or any(root.iterdir()):
        raise ValueError(f"{alias}: offline miss did not select the immutable URL")
    online = invoke("--ocr-max-tokens", "64")
    cached = root / item["filename"]
    stamp = cached.stat()
    if stamp.st_size != item["bytes"] or registry.pub["sha"](cached) != item["sha256"]:
        raise ValueError(f"{alias}: cached file differs from the publication receipt")
    offline = invoke("--offline", "--ocr-max-tokens", "64", PATH="")
    prefix = invoke("--offline", "--ocr-max-tokens", "1", PATH="")
    if (online != registry.pub["TEXT"] or offline != online or not prefix
            or prefix == online or not online.startswith(prefix)):
        raise ValueError(f"{alias}: unexpected online, offline or capped reading: "
                         f"{online!r}, {offline!r}, {prefix!r}")
    if cached.stat().st_mtime_ns != stamp.st_mtime_ns or cached.stat().st_ino != stamp.st_ino:
        raise ValueError(f"{alias}: offline replay replaced or modified cached model")
    return dict(alias=alias, url=url, sha256=item["sha256"], bytes=stamp.st_size,
                online=online, offline=offline, capped=prefix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("reports", nargs=2, type=Path)
    args = parser.parse_args()
    reports = [json.loads(p.read_text()) for p in args.reports]
    _, pins = registry.entries(reports, registry.hashes.fetch_tree)
    aliases = registry.hashes.registry_sizes(registry.hashes.REGISTRY_CPP)
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    checks = []
    for path, report in zip(args.reports, reports):
        page = path.resolve().with_name("page.png")
        if registry.pub["sha"](page) != report["fixture_sha256"]:
            raise ValueError("Fixture digest changed")
        for item in report["files"].values():
            alias = Path(item["filename"]).stem
            url = next(u for u in pins if u.endswith("/" + item["filename"]))
            if aliases[url][0] != alias:
                raise ValueError(f"Wrong registry alias for {url}")
            with tempfile.TemporaryDirectory(dir=work) as cache:
                row = replay(args.cli.resolve(), Path(cache), page, alias, item, url)
                print(json.dumps(row), flush=True)
                checks.append(row)
    registry.pub["write"](work / "replay.json", dict(cli_sha256=registry.pub["sha"](args.cli),
                                                     commit=os.environ.get("GITHUB_SHA"), checks=checks))


if __name__ == "__main__":
    main()
