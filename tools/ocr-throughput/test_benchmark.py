#!/usr/bin/env python3
"""Dependency-free local HTTP mock controls; no real inference or paid jobs."""
import base64
import contextlib
import io
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import benchmark as b
import paddle_evidence as paddle
from types import SimpleNamespace


def native(status="eos"):
    eos = status == "eos"
    finish = "stop" if eos else "length"
    return {"choices": [{"message": {"content": "ab cd"}, "finish_reason": finish}],
            "usage": {"completion_tokens": 2},
            "crispembed": {"completion_tokens": 2, "token_ids": [3, 2 if eos else 4],
                           "finish_reason_provenance": paddle.PROVENANCE, "status": status,
                           "terminal_token": 2 if eos else -1, "eos_verified": eos,
                           "finish_reason": finish, "prompt_applied": True}}


def health(calls=0):
    return {"slots": 2, "backend": "CPU", "available": True, "peak_width": 2,
            "peak_prefill_width": 2, "decode_steps": calls, "shared_steps": 0,
            "decoded_tokens": calls, "gpu_projection_steps": 0,
            "cancelled_requests": 0, "rejected_requests": 0}


def gpu_health(groups):
    counts = {}
    for phase, kinds in paddle.PHASES.items():
        counts[f"shared_{phase}_steps"] = groups
        for kind in kinds:
            counts[f"gpu_{phase}_{kind}_steps"] = groups
    return dict(health(groups), backend="CUDA0", device_description="test GPU", decoded_tokens=groups * 2,
                shared_steps=groups, gpu_projection_steps=groups, placement=counts)


class MockOCR(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        if self.path != "/health":
            self.send_error(404)  # Saturate probes optional monitoring routes.
            return
        state = next(self.server.snapshots) if hasattr(self.server, "snapshots") else health(self.server.calls)
        self.reply({"paddle_batch": state})

    def do_POST(self):
        value = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls += 1
        if self.path == "/ocr/pipeline":
            assert Path(value["image"]).exists()
            body = {"text": "ab cd", "n_regions": 1, "results": [{"text": "ab cd"}]}
        else:
            assert self.path == "/v1/chat/completions"
            url = value["messages"][0]["content"][0]["image_url"]["url"]
            raw = base64.b64decode(url.split(",")[1])
            if raw == b"bad":
                self.send_error(429)
                return
            time.sleep(0.005)
            body = {"choices": [{"message": {"content": "ab cd"}, "finish_reason": "length" if raw == b"cap" else "stop"}],
                    "usage": {"completion_tokens": 2}}
            if getattr(self.server, "paddle", False) or raw == b"native":
                body = native()
        self.reply(body)

    def reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), MockOCR)
        self.server.calls = 0
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(self.server.shutdown)

    def inputs(self, names):
        rows = []
        for i, raw in enumerate(names):
            name = f"{i}.png"
            (self.path / name).write_bytes(raw)
            rows.append({"id": str(i), "image": name, "reference": "ab ce",
                         "sha256": b.digest(raw), "class": "owned-test"})
        p = self.path / "manifest.jsonl"
        p.write_text("\n".join(map(json.dumps, rows)))
        return p

    def run_harness(self, names, *flags):
        manifest = self.inputs(names)
        out = self.path / "out"
        args = [str(manifest), str(out), "--model", "mock", "--model-revision", "test",
                "--source-revision", "test-engine", "--unit", "page", "--endpoint",
                f"http://127.0.0.1:{self.server.server_port}/v1", *flags]
        with contextlib.redirect_stdout(io.StringIO()):
            code = b.main(args)
        result = json.loads((out / "summary.json").read_text())
        rows = [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]
        return code, result, rows

    def test_fixed_cap_failure_quality(self):
        code, summary, rows = self.run_harness([b"ok", b"cap", b"bad"],
                                                "--concurrency", "2")
        self.assertEqual(code, 1)
        self.assertEqual(summary["requests"], 3)
        self.assertEqual((summary["succeeded"], summary["good"], summary["failed"]), (2, 1, 1))
        self.assertEqual(summary["truncated"], 1)
        self.assertEqual(summary["generated_tokens"], 4)
        self.assertEqual(summary["completion_evidence_counts"], {"server_reported": 2, "unavailable": 1})
        direct = b.decoded({"id": "test", "sha256": "test"}, {
            "choices": [{"message": {"content": "text"}, "finish_reason": "stop"}],
            "crispembed": {}}, type("Args", (), {"route": "chat"})())
        self.assertEqual(direct["completion_evidence"], "crispembed_step_cap_heuristic")
        self.assertEqual(summary["quality"]["matched_reference_count"], 2)
        self.assertAlmostEqual(summary["quality"]["cer"], 0.2)
        self.assertEqual(summary["quality"]["wer"], 0.5)
        self.assertEqual(set(r["id"] for r in rows), {"0", "1", "2"})
        self.assertEqual(rows[0]["class"], "owned-test")
        self.assertEqual(rows[0]["reference"], "ab ce")
        self.assertIsNone(summary["startup_s"])

    def test_adaptive_completes_every_id(self):
        code, summary, rows = self.run_harness([b"ok"] * 32, "--mode", "adaptive",
                                                "--max-concurrency", "4", "--warmup", "1")
        self.assertEqual(code, 0)
        self.assertEqual(summary["good"], 32)
        self.assertEqual(len(set(r["id"] for r in rows)), 32)
        self.assertEqual(self.server.calls, 33)
        self.assertTrue(summary["controller_history"])
        self.assertTrue(all(1 <= event["window"] <= 4 for event in summary["controller_history"]))

    def test_optional_actual_saturate_adapter(self):
        try:
            if version("saturate") != "0.3.7":
                self.skipTest("requires pinned saturate 0.3.7")
        except PackageNotFoundError:
            self.skipTest("optional saturate client not installed")
        code, summary, rows = self.run_harness([b"ok", b"cap", b"native"], "--mode", "saturate",
                                                "--concurrency", "1", "--max-concurrency", "1")
        self.assertEqual(code, 0)
        self.assertEqual(summary["succeeded"], 3)
        self.assertEqual(summary["good"], 2)
        self.assertEqual(summary["truncated"], 1)
        self.assertEqual(len(set(r["id"] for r in rows)), 3)
        self.assertEqual(summary["latency_sample_count"], 0)
        row = next(r for r in rows if r["id"] == "2")
        self.assertTrue(paddle.check_terminal(row, 2))
        self.assertEqual(row["token_ids"], [3, 2])
        self.assertEqual(row["completion_evidence"], "verified_eos")

    def test_native_terminal_contract(self):
        source = {"id": "test", "sha256": "test"}
        args = SimpleNamespace(route="chat", max_tokens=2)
        for status in ("eos", "limit", "repeat"):
            result = b.decoded(source, native(status), args)
            self.assertTrue(paddle.check_terminal(result, 2))
            self.assertEqual(result["completion_evidence"], paddle.RESULTS[status])
            self.assertEqual(b.good(result), status == "eos")
        for missing in (*paddle.FIELDS, "completion_tokens", "finish_reason"):
            body = native()
            del body["crispembed"][missing]
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                b.decoded(source, body, args)
        for update in ({"eos_verified": 1}, {"eos_verified": False}, {"terminal_token": 2.0},
                       {"terminal_token": 3}, {"status": "repeat"}, {"status": "cancelled"},
                       {"token_ids": [2, 2]}, {"token_ids": [True, 2]}, {"token_ids": [2]},
                       {"token_ids": [3, 4]}, {"token_ids": [3, 2.0]}, {"completion_tokens": 3},
                       {"finish_reason": "length"}, {"finish_reason_provenance": paddle.HEURISTIC}):
            body = native()
            body["crispembed"].update(update)
            with self.subTest(update=update), self.assertRaises(ValueError):
                b.decoded(source, body, args)
        with self.assertRaises(ValueError):
            b.decoded(source, native(), SimpleNamespace(route="chat", max_tokens=1))
        no_prompt = native()
        del no_prompt["crispembed"]["prompt_applied"]
        with self.assertRaises(ValueError):
            b.decoded(dict(source, prompt="OCR:"), no_prompt, args)
        legacy = native()
        legacy["crispembed"] = {"finish_reason_provenance": paddle.HEURISTIC, "eos_verified": False,
                                "completion_evidence": "verified_eos"}
        self.assertEqual(b.decoded(source, legacy, args)["completion_evidence"], paddle.HEURISTIC)

    def test_paddle_excludes_warmup_and_rejects_missing_shared_steps(self):
        self.server.paddle = True
        code, summary, rows = self.run_harness([b"native"] * 4, "--warmup", "1",
                                              "--paddle-batch-slots", "2", "--require-shared")
        self.assertEqual(code, 1)
        self.assertEqual(summary["completion_evidence_counts"], {"verified_eos": 4})
        self.assertEqual(summary["paddle_batch"]["before"]["decode_steps"], 1)
        self.assertEqual(summary["paddle_batch"]["measured"]["decode_steps"], 4)
        self.assertIn("no shared", summary["paddle_gate_error"])

    def test_paddle_gate_fails_closed_on_legacy(self):
        code, summary, _ = self.run_harness([b"ok"], "--paddle-batch-slots", "2")
        self.assertEqual(code, 1)
        self.assertEqual(summary["failed"], 1)
        self.assertIn("unverified", summary["paddle_gate_error"])

    def test_gpu_requires_new_shared_placements_and_exclusive_counters(self):
        before, after = gpu_health(1), gpu_health(3)
        def verify(end):
            receipt = dict(before=before, after=end, measured=paddle.placement(before, end, 2, require_gpu=True))
            paddle.validate_run(dict(paddle_batch_slots=2, paddle_batch=receipt,
                                     require_gpu=True, require_shared=False, good=4,
                                     requests=4, generated_tokens=8), 4)
        verify(after)
        for end in (before, dict(after, gpu_projection_steps=2), dict(after, backend="CPU"),
                    dict(after, decoded_tokens=5), dict(after, rejected_requests=1),
                    dict(after, cancelled_requests=1), dict(after, available=False)):
            with self.subTest(end=end), self.assertRaises(ValueError):
                verify(end)
        self.assertEqual(b.server_env(SimpleNamespace(paddle_batch_slots=2))["CRISPEMBED_SERVER_PADDLE_SLOTS"], "2")

    def test_gpu_rejects_missing_partial_stale_and_software_placement(self):
        before, after = gpu_health(1), gpu_health(3)
        for key in after["placement"]:
            for mode in ("missing", "partial", "wrong_type", "stale"):
                end = gpu_health(3)
                counters = end["placement"]
                if mode == "missing":
                    del counters[key]
                elif mode == "partial":
                    counters[key] -= 1
                elif mode == "wrong_type":
                    counters[key] = True
                else:
                    counters[key] = 1
                with self.subTest(key=key, mode=mode), self.assertRaises(ValueError):
                    paddle.placement(before, end, 2, require_gpu=True)
        for identity in ("", None, "CPU", "unknown", "llvmpipe (LLVM)", "SwiftShader"):
            with self.subTest(identity=identity), self.assertRaises(ValueError):
                paddle.placement(dict(before, device_description=identity),
                                 dict(after, device_description=identity), 2, require_gpu=True)
        with self.assertRaises(ValueError):
            paddle.placement(before, dict(after, device_description="other device"), 2, require_gpu=True)
        # Shared prefill/vision from earlier work cannot qualify a decode-only interval.
        end = gpu_health(3)
        for key in end["placement"]:
            if "decode" not in key:
                end["placement"][key] = before["placement"][key]
        with self.assertRaises(ValueError):
            paddle.placement(before, end, 2, require_gpu=True)
        # Unobserved KV placement before the measurement does not count against this run.
        before["placement"]["gpu_decode_kv_steps"] -= 1
        after["placement"]["gpu_decode_kv_steps"] -= 1
        self.assertEqual(paddle.placement(before, after, 2, require_gpu=True)["placement"],
                         gpu_health(2)["placement"])

    def test_gpu_measurement_roundtrip(self):
        self.server.paddle = True
        self.server.snapshots = iter([gpu_health(1), gpu_health(3)])
        code, summary, _ = self.run_harness([b"native"] * 4, "--paddle-batch-slots", "2", "--require-gpu")
        self.assertEqual(code, 0)
        receipt = summary["paddle_batch"]["measured"]
        self.assertEqual(receipt["placement"], gpu_health(2)["placement"])
        self.assertEqual(receipt["device_description"], "test GPU")
        paddle.validate_run(summary, 4)
        receipt["placement"]["gpu_prefill_kv_steps"] = 1
        with self.assertRaises(ValueError):
            paddle.validate_run(summary, 4)

    def test_gpu_rejects_previous_projection_only_receipts(self):
        before, after = gpu_health(1), gpu_health(3)
        for state in (before, after):
            del state["placement"], state["device_description"]
        measured = paddle.placement(before, after, 2)
        receipt = dict(before=before, after=after, measured=measured)
        summary = dict(paddle_batch_slots=2, paddle_batch=receipt, require_gpu=False, require_shared=True,
                       good=4, requests=4, generated_tokens=8)
        paddle.validate_run(summary, 4)
        with self.assertRaises(ValueError):
            paddle.validate_run(dict(summary, require_gpu=True), 4)

    def test_pipeline_separate_tokens_unavailable(self):
        code, summary, rows = self.run_harness([b"ok"], "--route", "pipeline")
        self.assertEqual(code, 0)
        self.assertIsNone(summary["generated_tokens"])
        self.assertEqual(summary["unknown_finish"], 1)
        self.assertEqual(rows[0]["n_regions"], 1)

    def test_controller_backoff_and_bounds(self):
        c = b.Controller(2, 4)
        c.observe(10, False)
        self.assertEqual(c.window, 3)
        c.observe(10, False)
        self.assertEqual(c.window, 2)
        c.observe(1, True)
        self.assertEqual(c.window, 1)
        c.observe(100, False)
        self.assertEqual(c.window, 2)

    def test_manifest_rejects_mismatch_and_duplicate(self):
        p = self.inputs([b"ok"])
        row = json.loads(p.read_text())
        p.write_text(json.dumps(dict(row, sha256="wrong")))
        with self.assertRaisesRegex(ValueError, "sha256 mismatch"):
            b.manifest(p, None, 100)
        p.write_text(json.dumps(row) + "\n" + json.dumps(row))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            b.manifest(p, None, 100)

    def test_edit_distance(self):
        self.assertEqual(b.edit_distance("kitten", "sitting"), 3)
        self.assertEqual(b.edit_distance("abcXYZ", "abXYZ"), 1)
        self.assertEqual(b.edit_distance("abc", "abc"), 0)
        self.assertEqual(b.edit_distance("", "abc"), 3)


if __name__ == "__main__":
    unittest.main()
