"""Optional local F16 HTTP check against frozen upstream text and token IDs."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import threading

from test_server_paddle import CHAT, request, server


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    root = Path(__file__).resolve().parent
    frozen = json.loads((root / "results/paddleocr-vl/1.8/hosted-parity.json").read_text())
    sha = digest(args.model)
    server_sha = digest(args.server)
    sources = ["examples/server/server.cpp", "examples/server/openai_compat.h",
               "examples/server/paddle_worker.h", "src/paddle_batch.cpp", "src/paddle_batch.h",
               "src/core/ocr_throughput_admission.h", "src/qwen2vl_ocr.cpp",
               "tests/results/paddleocr-vl/1.8/hosted-parity.json"]
    pins = {name: digest(root.parent / name) for name in sources}
    assert sha == frozen["provenance"]["gguf_sha256"]["f16"], sha
    cases = {item["id"]: item for item in frozen["cases"]}
    # Both caps are exactly the expected number of sampled IDs including EOS.
    samples = [("fox", "fox.png", "OCR:"), ("formula", "formula_quadratic.png", "Formula Recognition:")]
    start = threading.Barrier(len(samples), timeout=30)

    def verify(sample):
        name, image, prompt = sample
        ref = cases[name]
        data = (root / "regression/images" / image).read_bytes()
        url = "data:image/png;base64," + base64.b64encode(data).decode()
        parts = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": prompt}]
        request_body = {"messages": [{"role": "user", "content": parts}], "temperature": 0,
                        "max_tokens": len(ref["reference_ids"])}
        start.wait()
        body = request(port, CHAT, request_body, timeout=300)
        choice, evidence = body["choices"][0], body["crispembed"]
        assert evidence["finish_reason_provenance"] == "crispembed_paddle_terminal", body
        assert evidence["eos_verified"] is True and evidence["status"] == "eos" and evidence["terminal_token"] == 2, body
        assert choice["finish_reason"] == evidence["finish_reason"] == "stop", body
        assert choice["message"]["content"] == ref["reference_text"], body
        assert evidence["token_ids"] == ref["reference_ids"], body
        assert body["usage"]["completion_tokens"] == evidence["completion_tokens"] == len(ref["reference_ids"]), body
        return {"fixture": name, "image_sha256": hashlib.sha256(data).hexdigest(),
                "text": choice["message"]["content"], **evidence}

    with server(args.server.resolve(), args.model.resolve(), threads=args.threads, CRISPEMBED_PADDLEOCR_VL_MMAP="1",
                CRISPEMBED_SERVER_PADDLE_SLOTS="2", CRISPEMBED_PADDLE_ADMISSION="1",
                QWEN2VL_OCR_FORCE_CPU="0" if args.require_gpu else "1") as port:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(verify, samples))
        stats = request(port, "/health")["paddle_batch"]
        assert stats["peak_width"] == 2 and stats["shared_steps"] > 0, stats
        if args.require_gpu:
            assert "CPU" not in stats["backend"].upper() and stats["gpu_projection_steps"] == stats["shared_steps"], stats
    print(json.dumps({"schema": "crispembed.paddle_http.v1", "model_sha256": sha,
                      "server_sha256": server_sha, "source_sha256": pins, "threads": args.threads,
                      "results": results, "stats": stats}, indent=2))


if __name__ == "__main__":
    main()
