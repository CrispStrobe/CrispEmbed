"""Lightweight validation controls. No model files or model execution required."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import nuqta_ocr_4b as large
from nuqta_ocr_dump import original_profile


def encode(spec):
    data = json.dumps(spec).encode()
    return len(data).to_bytes(8, "little") + data


class FourBTests(unittest.TestCase):
    def test_explicit_profile(self):
        small_id, small_rev, small_pins, small_depth = original_profile(False)
        model_id, revision, pins, depth = original_profile(True)
        self.assertNotEqual(model_id, small_id)
        self.assertNotEqual(revision, small_rev)
        self.assertNotEqual(pins["tokenizer.json"], small_pins["tokenizer.json"])
        self.assertEqual(pins["processor_config.json"], small_pins["processor_config.json"])
        self.assertEqual(set(pins) - set(small_pins), {"mtp.safetensors"})
        self.assertEqual((small_depth, depth), ((12, 26), (24, 34)))

    def test_full_verification_requires_payload(self):
        raw = encode({"x": dict(shape=[1], dtype="BF16", data_offsets=[0, 2])})
        full = raw + b"ab"
        spec = len(full), hashlib.sha256(full).hexdigest(), len(raw), hashlib.sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory() as work, patch.object(large, "FILES", {}), patch.object(
                large, "WEIGHTS", {"test": spec}):
            root = Path(work)
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "test"}}))
            (root / "test.header").write_bytes(raw)
            self.assertEqual(large.headers(root, True), {"test": {"x": [1]}})
            for bad in (raw, raw + b"ac", bytes(len(full))):
                (root / "test").write_bytes(bad)
                with self.assertRaises(ValueError):
                    large.headers(root, False)
            (root / "test").write_bytes(full)
            self.assertEqual(large.headers(root, False), large.headers(root, True))

    def test_header_layout(self):
        a = dict(shape=[3, 5], dtype="BF16", data_offsets=[0, 30])
        b = dict(shape=[2], dtype="BF16", data_offsets=[30, 34])
        raw = encode({"a": a, "b": b})
        self.assertEqual(large.inventory(raw, len(raw) + 34, {"a", "b"}), {"a": [3, 5], "b": [2]})
        for payload, n, names in [(raw[:-1], 34, {"a", "b"}), (raw, 34, {"a"}), (raw, 33, {"a", "b"})]:
            with self.assertRaises(ValueError):
                large.inventory(payload, len(payload) + n, names)
        for change in (dict(shape=[-2]), dict(dtype="F16"), dict(data_offsets=[28, 32]),
                       dict(data_offsets=[32, 36]), dict(data_offsets=[30, 33])):
            bad = encode({"a": a, "b": dict(b, **change)})
            with self.assertRaises(ValueError):
                large.inventory(bad, len(bad) + 34, {"a", "b"})


if __name__ == "__main__":
    unittest.main()
