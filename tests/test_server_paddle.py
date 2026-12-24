"""Loopback HTTP controls for the native batch driver using a generated CPU GGUF.

python3 tests/test_server_paddle.py build/crispembed-server build/test-paddle-sequence
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from paddle_batch_validate import validate_placement

CHAT = "/v1/chat/completions"


def request(port, route, payload=None, expected=200, timeout=30):
    client = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        body = None if payload is None else json.dumps(payload).encode()
        client.request("GET" if body is None else "POST", route, body, {"Content-Type": "application/json"})
        response = client.getresponse()
        data = response.read()
        assert response.status == expected, (route, response.status, data[:500])
        return json.loads(data) if response.headers.get_content_type() == "application/json" else data
    finally:
        client.close()


@contextmanager
def server(binary, model, *, reject=False, cap=0, threads=1, **gates):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CRISPEMBED_")}
    env.update(QWEN2VL_OCR_FORCE_CPU="1", CRISPEMBED_PADDLE_BATCH="1", CRISPEMBED_SERVER_PADDLE_BATCH="1",
               CRISPEMBED_SERVER_PADDLE_SLOTS="4", CRISPEMBED_SERVER_OPENAI_CHAT="1")
    env.update(gates)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [binary, "--host", "127.0.0.1", "--port", str(port), "--offline", "-t", str(threads),
               "--image-root", model.parent, "--ocr", model, "--ocr-max-tokens", str(cap)]
    with subprocess.Popen(command, env=env) as process:
        try:
            if reject:
                # Require a startup error. A signal, successful exit or running scalar fallback fails the test.
                assert process.wait(timeout=15) == 1, process.returncode
                yield None
                return
            deadline = time.monotonic() + 30
            while True:
                assert process.poll() is None, "unexpected server exit"
                try:
                    request(port, "/health/ready")
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.05)
            yield port
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()


def exercise(binary, model, image):
    url = "data:image/x-portable-pixmap;base64," + base64.b64encode(image.read_bytes()).decode()

    def payload(route, cap, prompt="OCR:"):
        if route == CHAT:
            parts = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": prompt}]
            return {"messages": [{"role": "user", "content": parts}], "max_tokens": cap, "temperature": 0}
        return {"image": str(image), "max_tokens": cap, "prompt": prompt}

    # The fixture always emits A (ID 3), then EOS (ID 2). Compare prompt-specific
    # scalar scores too, since even a swap between lanes would preserve the text.
    prompts = ("OCR:", "Table Recognition:")
    with server(binary, model, CRISPEMBED_SERVER_PADDLE_BATCH="0") as port:
        scalar = request(port, CHAT, payload(CHAT, 2))
        assert scalar["choices"][0]["finish_reason"] == "length", scalar
        assert scalar["crispembed"]["finish_reason_provenance"] == "crispembed_step_cap_heuristic", scalar
        assert scalar["crispembed"]["eos_verified"] is False, scalar
        reference = {prompt: request(port, "/ocr/model", payload("/ocr/model", 2, prompt))["token_confidences"]
                     for prompt in prompts}
        assert abs(reference[prompts[0]][0] - reference[prompts[1]][0]) > 0.001, reference

    with server(binary, model) as port:
        assert request(port, "/capabilities")["modules"]["paddle_batch"] is True
        assert request(port, "/v1/models")["data"][0]["id"] == model.name
        before = request(port, "/health")["paddle_batch"]
        assert before["device_description"].strip() and not any(validate_placement(before).values()), before

        def verify(case):
            route, cap, prompt = case
            body = request(port, route, payload(route, cap, prompt))
            eos = cap > 1
            ids = [3, 2] if eos else [3]
            finish = "stop" if eos else "length"
            evidence = body["crispembed"]
            assert evidence["finish_reason_provenance"] == "crispembed_paddle_terminal", body
            assert evidence["status"] == ("eos" if eos else "limit"), body
            assert evidence["terminal_token"] == (2 if eos else -1), body
            assert evidence["eos_verified"] is eos and evidence["finish_reason"] == finish, body
            assert evidence["token_ids"] == ids and evidence["completion_tokens"] == len(ids), body
            scores = reference[prompt][:len(ids)]
            # HTTP emits four decimal places, including for the separately rounded mean.
            reported = evidence if route == CHAT else body
            assert reported["prompt_applied"] is True, body
            assert abs(reported["confidence"] - sum(scores) / len(ids)) < 0.0002, body
            if route == CHAT:
                choice = body["choices"][0]
                assert choice["message"]["content"] == "A" and choice["finish_reason"] == finish, body
                assert body["usage"]["completion_tokens"] == len(ids), body
            else:
                assert body["latex"] == "A" and len(body["token_confidences"]) == len(ids), body
                assert all(abs(a - b) < 0.0002 for a, b in zip(scores, body["token_confidences"])), body

        with ThreadPoolExecutor(max_workers=4) as pool:
            cases = [(CHAT, 1), ("/ocr/model", 2), (CHAT, 2), ("/math/ocr", 1), (CHAT, 8), ("/ocr/model", 1)]
            list(pool.map(verify, [(route, cap, p) for route, cap in cases for p in prompts]))
        # A request without overrides must still use the startup prompt and cap.
        default = request(port, "/ocr/model", {"image": str(image)})
        assert default["crispembed"]["token_ids"] == [3, 2], default
        assert abs(default["token_confidences"][0] - reference["OCR:"][0]) < 0.0002, default
        stats = request(port, "/health")["paddle_batch"]
        assert stats["available"] is True and stats["slots"] == 4 and stats["backend"] == "CPU", stats
        assert 1 <= stats["peak_width"] <= 4 and 1 <= stats["peak_prefill_width"] <= 4, stats
        assert 0 <= stats["shared_steps"] <= stats["decode_steps"] and stats["decode_steps"] > 0, stats
        assert stats["gpu_projection_steps"] == stats["cancelled_requests"] == 0, stats
        assert stats["device_description"] == before["device_description"], stats
        assert stats["schedule"]["interactive_weight"] == 3, stats
        assert stats["schedule"]["bulk_admitted"] + stats["schedule"]["interactive_admitted"] > 0, stats
        assert stats["memory"] == {"reserve_bytes": 0, "recover_bytes": 0, "recover_samples": 2,
                                   "constrained": 0, "backoffs": 0, "rejections": 0}, stats
        assert validate_placement(stats)["shared_decode_steps"] == stats["shared_steps"], stats
        print("Synthetic CPU batch counters", json.dumps(stats, sort_keys=True))
        # The optional request priority selects the bulk or interactive class on
        # both routes and rejects every other shape without running a request.
        for route in (CHAT, "/ocr/model"):
            for value in ("bulk", "interactive"):
                body = request(port, route, dict(payload(route, 2), priority=value))
                assert body["crispembed"]["token_ids"] == [3, 2], (route, value, body)
            for bad in ("fast", 1, None, ["interactive"], {"class": "interactive"}):
                assert "error" in request(port, route, dict(payload(route, 2), priority=bad), 400)
        prioritize = request(port, "/health")["paddle_batch"]["schedule"]
        assert prioritize["bulk_admitted"] >= 2 and prioritize["interactive_admitted"] >= 2, prioritize
        for route in (CHAT, "/ocr/model"):
            for cap, prompt in [(8193, "OCR:"), (2, "A\0B"), (2, "x" * 4097)]:
                assert "error" in request(port, route, payload(route, cap, prompt), 400)
            assert "error" in request(port, route, dict(payload(route, 2), temperature=0.5), 400)
        assert b"A" in request(port, "/ocr/document", {"images": [str(image)], "format": "text"})

    with server(binary, model, CRISPEMBED_PADDLEOCR_STD_PROMPT="1") as port:
        default = request(port, "/ocr/model", {"image": str(image)})
        standard = "Read all the text in this image. Output the exact text content only."
        explicit = request(port, "/ocr/model", payload("/ocr/model", 2, standard))
        assert default["token_confidences"] == explicit["token_confidences"], (default, explicit)

    with server(binary, model, CRISPEMBED_PADDLE_ADMISSION="1", CRISPEMBED_PADDLE_ACTIVE_TOKENS="2") as port:
        assert "error" in request(port, CHAT, payload(CHAT, 3), 413)
        assert request(port, CHAT, payload(CHAT, 2))["crispembed"]["eos_verified"] is True
        stats = request(port, "/health")["paddle_batch"]
        assert stats["admission"]["token_limit"] == 2 and stats["rejected_requests"] == 1, stats
        assert stats["admission"]["admitted_requests"] == 1, stats

    with server(binary, model, cap=1, CRISPEMBED_SERVER_OPENAI_CHAT="off") as port:
        request(port, CHAT, payload(CHAT, 2), 404)
        request(port, "/v1/models", expected=404)
        assert request(port, "/ocr/model", {"image": str(image)})["crispembed"]["status"] == "limit"
        assert "error" in request(port, "/ocr/document", {"images": [str(image)]}, 500)

    with server(binary, model, CRISPEMBED_PADDLE_INTERACTIVE_WEIGHT="1") as port:
        assert request(port, "/health")["paddle_batch"]["schedule"]["interactive_weight"] == 1
    with server(binary, model, CRISPEMBED_PADDLE_ADMISSION="1",
                CRISPEMBED_PADDLE_MEMORY_RESERVE_BYTES="100",
                CRISPEMBED_PADDLE_MEMORY_RECOVER_BYTES="200") as port:
        memory = request(port, "/health")["paddle_batch"]["memory"]
        assert memory == {"reserve_bytes": 100, "recover_bytes": 200, "recover_samples": 2,
                          "constrained": 0, "backoffs": 0, "rejections": 0}, memory
        assert request(port, "/ocr/model", payload("/ocr/model", 2))["crispembed"]["token_ids"] == [3, 2]
        assert request(port, "/health")["paddle_batch"]["memory"]["constrained"] == 0
    with server(binary, model, CRISPEMBED_PADDLE_ADMISSION="1",
                CRISPEMBED_PADDLE_MEMORY_RESERVE_BYTES="100",
                CRISPEMBED_PADDLE_MEMORY_RECOVER_BYTES="200",
                CRISPEMBED_PADDLE_MEMORY_SAMPLE_DEVICE="1") as port:
        assert request(port, "/ocr/model", payload("/ocr/model", 2))["crispembed"]["token_ids"] == [3, 2]
        assert request(port, "/health")["paddle_batch"]["memory"]["constrained"] == 0
    for gates in [{"CRISPEMBED_PADDLE_BATCH": "0"}, {"CRISPEMBED_SERVER_PADDLE_SLOTS": "17"},
                  {"CRISPEMBED_PADDLE_INTERACTIVE_WEIGHT": "0"}, {"CRISPEMBED_PADDLE_INTERACTIVE_WEIGHT": "1x"},
                  {"CRISPEMBED_PADDLE_ADMISSION": "1", "CRISPEMBED_PADDLE_MEMORY_RESERVE_BYTES": "100"},
                  {"CRISPEMBED_PADDLE_ADMISSION": "1", "CRISPEMBED_PADDLE_MEMORY_RESERVE_BYTES": "100",
                   "CRISPEMBED_PADDLE_MEMORY_RECOVER_BYTES": "100"},
                  {"CRISPEMBED_PADDLE_ADMISSION": "1", "CRISPEMBED_PADDLE_MEMORY_RESERVE_BYTES": "100",
                   "CRISPEMBED_PADDLE_MEMORY_RECOVER_BYTES": "200", "CRISPEMBED_PADDLE_MEMORY_RECOVER_SAMPLES": "0"},
                  {"CRISPEMBED_PADDLE_ADMISSION": "1", "CRISPEMBED_PADDLE_MEMORY_SAMPLE_DEVICE": "1"}]:
        with server(binary, model, reject=True, **gates):
            pass
    # Remove the required profile marker while preserving a valid GGUF.
    legacy = model.with_name("legacy.gguf")
    legacy.write_bytes(model.read_bytes().replace(b"upstream-1.5", b"legacy------", 1))
    with server(binary, legacy, reject=True):
        pass


def disconnect_and_reuse(binary, model, image):
    # This fixture alternates IDs 3 and 4 until the repetition guard fires.
    # A full-length request gives the socket time to close during decoding.
    with server(binary, model, CRISPEMBED_PADDLE_ADMISSION="1", CRISPEMBED_SERVER_PADDLE_SLOTS="1") as port:
        def wait_until(predicate):
            deadline = time.monotonic() + 10
            while True:
                stats = request(port, "/health")["paddle_batch"]
                if predicate(stats):
                    return
                assert time.monotonic() < deadline, stats
                time.sleep(0.002)

        pending = HTTPConnection("127.0.0.1", port, timeout=30)
        body = json.dumps({"image": str(image), "max_tokens": 400})
        try:
            pending.request("POST", "/ocr/model", body, {"Content-Type": "application/json"})
            wait_until(lambda s: s["admission"]["active_requests"] == 1)
        finally:
            pending.close()
        wait_until(lambda s: s["cancelled_requests"] == 1 and s["admission"]["cancelled"] == 1)
        replacement = request(port, "/ocr/model", {"image": str(image), "max_tokens": 1})
        assert replacement["crispembed"]["token_ids"] == [3], replacement
        wait_until(lambda s: s["admission"]["queued_requests"] == s["admission"]["active_requests"] == 0)

    with server(binary, model, CRISPEMBED_VLM_REPEAT_STOP="16") as port:
        repeat = request(port, "/ocr/model", {"image": str(image), "max_tokens": 64})["crispembed"]
        assert repeat["status"] == "repeat" and repeat["token_ids"] == [3, 4] * 8, repeat
        assert repeat["finish_reason"] == "length" and repeat["eos_verified"] is False, repeat


def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("generator", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        model = Path(temp) / "tiny.gguf"
        subprocess.run([args.generator.resolve(), "--write-fixture", model], check=True, timeout=60)
        image = Path(temp) / "crop.ppm"
        image.write_bytes(b"P6\n56 56\n255\n" + bytes(56 * 56 * 3))
        exercise(args.server.resolve(), model, image)
        repeating = Path(temp) / "repeat.gguf"
        subprocess.run([args.generator.resolve(), "--write-repeat-fixture", repeating], check=True, timeout=60)
        disconnect_and_reuse(args.server.resolve(), repeating, image)
    print("Paddle HTTP ownership, completion evidence, document and startup controls passed")


if __name__ == "__main__":
    main()
