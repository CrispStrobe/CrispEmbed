#!/usr/bin/env python3
"""Model-free negative controls for bounded candidate identity acquisition."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest import mock
import urllib.request

SOURCE = Path(__file__).with_name("ppocrv6_training_identity.py")
spec = importlib.util.spec_from_file_location("identity", SOURCE)
identity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(identity)


class Response(io.BytesIO):
    def __init__(self, data, headers=None):
        super().__init__(data)
        self.headers = headers or {}


class IdentityTests(unittest.TestCase):
    def environment(self):
        return {"GITHUB_ACTIONS": "true", "RUNNER_ENVIRONMENT": "github-hosted",
                "GITHUB_REPOSITORY": "CrispStrobe/CrispEmbed",
                "GITHUB_EVENT_NAME": "workflow_dispatch", "GITHUB_SHA": "a" * 40,
                "PPOCR_TRAINING_IDENTITY_REVIEWED_SHA": "a" * 40}

    def test_exact_hosted_admission(self):
        env = self.environment()
        identity.validate_environment(env, "a" * 40)
        for key in env:
            with self.subTest(key=key), self.assertRaises(ValueError):
                identity.validate_environment({**env, key: "wrong"}, "a" * 40)
        with self.assertRaises(ValueError):
            identity.validate_environment(env, "b" * 40)

    def test_local_rejected_before_io(self):
        with mock.patch.dict(identity.os.environ, {}, clear=True), \
             mock.patch.object(identity.subprocess, "check_output") as child, \
             mock.patch.object(identity.urllib.request, "build_opener") as network, \
             contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(identity.main(), 1)
        child.assert_not_called()
        network.assert_not_called()
        report = json.loads(output.getvalue())
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["parameter_deserialization_count"], 0)

    def test_known_bytes(self):
        result = identity.scan_stream(Response(b"abc", {"Content-Length": "3"}))
        self.assertEqual(result["bytes"], 3)
        self.assertEqual(result["sha256"], hashlib.sha256(b"abc").hexdigest())

    def test_stream_without_length(self):
        self.assertEqual(identity.scan_stream(Response(b"abc"))["bytes"], 3)

    def test_bad_lengths(self):
        for value in ("4", "0", "-1", "abc", "100"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                identity.scan_stream(Response(b"abc", {"Content-Length": value}), limit=8)

    def test_empty_and_oversize(self):
        for data in (b"", b"12345"):
            with self.subTest(data=data), self.assertRaises(ValueError):
                identity.scan_stream(Response(data), limit=4)

    def test_error_documents(self):
        for content_type in ("text/html; charset=utf-8", "application/json", "text/xml", "application/xml"):
            with self.subTest(content_type=content_type), self.assertRaises(ValueError):
                identity.scan_stream(Response(b"error", {"Content-Type": content_type}))

    def test_deadline(self):
        with self.assertRaises(TimeoutError):
            identity.scan_stream(Response(b"abc"), clock=lambda: 2, deadline=1)

    def test_redirect_boundaries(self):
        identity.validate_redirect(identity.SOURCE_URL)
        for url in ("http://x.bcebos.com/a", "https://evil.example/a",
                    "https://x.bcebos.com.evil.example/a", "https://u:p@x.bcebos.com/a",
                    "https://x.bcebos.com:444/a"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                identity.validate_redirect(url)

    def test_redirect_drops_credentials(self):
        req = urllib.request.Request(identity.SOURCE_URL, headers={"Authorization": "fixture"})
        redirected = identity.RestrictedRedirect().redirect_request(
            req, None, 302, "", {}, "https://other.bcebos.com/a")
        self.assertIsNone(redirected.get_header("Authorization"))

    def test_error_redaction(self):
        with mock.patch.object(identity, "require_hosted",
                               side_effect=ValueError("at https://x.example/?secret=fixture")), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(identity.main(), 1)
        self.assertNotIn("secret", output.getvalue())
        self.assertIn("[URL omitted]", json.loads(output.getvalue())["error"])

    def test_no_framework_or_deserializer(self):
        import ast
        tree = ast.parse(SOURCE.read_text())
        forbidden = {"paddle", "numpy", "torch", "safetensors", "pickle", "gguf"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.assertFalse(forbidden.intersection(x.name.split(".")[0] for x in node.names))
            if isinstance(node, ast.ImportFrom):
                self.assertNotIn((node.module or "").split(".")[0], forbidden)
        self.assertEqual(identity.MAX_BYTES, 256 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
