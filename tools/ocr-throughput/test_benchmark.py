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


class MockOCR(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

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
        code, summary, rows = self.run_harness([b"ok", b"cap", b"ok"], "--mode", "saturate",
                                                "--concurrency", "1", "--max-concurrency", "1")
        self.assertEqual(code, 0)
        self.assertEqual(summary["succeeded"], 3)
        self.assertEqual(summary["good"], 2)
        self.assertEqual(summary["truncated"], 1)
        self.assertEqual(len(set(r["id"] for r in rows)), 3)
        self.assertEqual(summary["latency_sample_count"], 0)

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
