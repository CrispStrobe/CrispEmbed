"""Optional local F16 HTTP check against frozen upstream text and token IDs."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

from test_server_paddle import CHAT, request, server, validate_placement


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
               "src/core/ocr_throughput_admission.h", "src/qwen2vl_ocr.cpp", "src/core/paddle_sequence.h",
               "src/core/paddle_placement_json.h", "tests/test_server_paddle.py", "tests/test_server_paddle_live.py",
               "tools/paddle_batch_validate.py",
               "tests/results/paddleocr-vl/1.8/hosted-parity.json"]
    pins = {name: digest(root.parent / name) for name in sources}
    assert sha == frozen["provenance"]["gguf_sha256"]["f16"], sha
    cases = {item["id"]: item for item in frozen["cases"]}
    # Each cap is exactly the expected number of sampled IDs including EOS.
    text = ("fox", "fox.png", "OCR:")
    math = ("formula", "formula_quadratic.png", "Formula Recognition:")

    def verify(sample):
        name, image, prompt = sample
        ref = cases[name]
        data = (root / "regression/images" / image).read_bytes()
        url = "data:image/png;base64," + base64.b64encode(data).decode()
        parts = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": prompt}]
        request_body = {"messages": [{"role": "user", "content": parts}], "temperature": 0,
                        "max_tokens": len(ref["reference_ids"])}
        body = request(port, CHAT, request_body, timeout=300)
        choice, evidence = body["choices"][0], body["crispembed"]
        assert evidence["finish_reason_provenance"] == "crispembed_paddle_terminal", body
        assert evidence["eos_verified"] is True and evidence["status"] == "eos" and evidence["terminal_token"] == 2, body
        assert choice["finish_reason"] == evidence["finish_reason"] == "stop", body
        assert choice["message"]["content"] == ref["reference_text"], body
        assert evidence["token_ids"] == ref["reference_ids"] and all(type(i) is int for i in evidence["token_ids"]), body
        assert body["usage"]["completion_tokens"] == evidence["completion_tokens"] == len(ref["reference_ids"]), body
        return {"fixture": name, "image_sha256": hashlib.sha256(data).hexdigest(),
                "text": choice["message"]["content"], **evidence}

    with server(args.server.resolve(), args.model.resolve(), threads=args.threads,
                CRISPEMBED_PADDLEOCR_VL_MMAP="0" if args.require_gpu else "1",
                CRISPEMBED_SERVER_PADDLE_SLOTS="3", CRISPEMBED_PADDLE_ADMISSION="1",
                QWEN2VL_OCR_FORCE_CPU="0" if args.require_gpu else "1") as port:
        initial = request(port, "/health")["paddle_batch"]
        assert not any(validate_placement(initial).values()), initial
        assert (initial["backend"] == "CPU") != args.require_gpu, "unexpected initial device: " + initial["backend"]
        with ThreadPoolExecutor(max_workers=3) as pool:
            # While a heterogeneous request is in prefill, queue two equal
            # grids for the next turn. Require actual observed packing below.
            first = pool.submit(verify, math)
            deadline = time.monotonic() + 30
            while not request(port, "/health")["paddle_batch"]["admission"]["active_requests"]:
                assert not first.done() and time.monotonic() < deadline, "could not stage a shared batch"
                time.sleep(0.002)
            pair = [pool.submit(verify, text) for _ in range(2)]
            results = [first.result()] + [job.result() for job in pair]
        stats = request(port, "/health")["paddle_batch"]
        assert all(stats[k] == initial[k] for k in ("backend", "device_description", "slots")), stats
        assert stats["peak_width"] == 3 and stats["shared_steps"] > 0, stats
        assert stats["decoded_tokens"] + len(results) == sum(r["completion_tokens"] for r in results), stats
        assert stats["admission"]["eos"] == 3 and not stats["admission"]["active_requests"], stats
        assert stats["cancelled_requests"] == stats["rejected_requests"] == stats["admission"]["queued_requests"] == 0
        validate_placement(stats, gpu=args.require_gpu, require_packed=True)
    print(json.dumps({"schema": "crispembed.paddle_http.v1", "model_sha256": sha,
                      "server_sha256": server_sha, "source_sha256": pins, "threads": args.threads,
                      "results": results, "stats": stats}, indent=2))


if __name__ == "__main__":
    main()
