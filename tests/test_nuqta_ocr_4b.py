"""Lightweight validation controls. No model files or model execution required."""
import hashlib
import math
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import nuqta_ocr_4b as large
from nuqta_ocr_dump import original_profile
from nuqta_ocr_grouped import LAYERS, PARAMS, stages
from nuqta_ocr_grouped_report import shapes
from nuqta_ocr_operator_report import read_log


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

    def test_grouped_state_coverage(self):
        manifest = {s for i in LAYERS for s in stages(i)}
        self.assertEqual(len(LAYERS), 24)
        self.assertEqual(len(manifest) + len(LAYERS) * len(PARAMS), 552)
        dims = shapes(114)
        self.assertTrue(set(dims) <= manifest)
        self.assertEqual(len(dims), 168)
        self.assertEqual(dims["full_prefix.linear.0.norm"], (115 * 32, 128))
        self.assertNotIn("cached.cache.3.recurrent_states", dims)
        self.assertEqual(dims["cached.cache.31.recurrent_states"], (1, 32, 128, 128))
        for bad in [0, -1, 1025]:
            with self.assertRaises(ValueError):
                shapes(bad)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "trace"
            rows = [f"DIFF {key} {math.prod(shape)} 1 1 0 0 0 1 1 0 1" for key, shape in dims.items()]
            rows.append("GROUPED mode=--carry comparisons=168 strict_failures=0")
            path.write_text("\n".join(rows))
            self.assertEqual(len(read_log(path, dims, summary_name="GROUPED", summary_fields=["mode=--carry"])), 168)
            with self.assertRaises(ValueError):
                read_log(path, dims, summary_name="GROUPED", summary_fields=["mode=--original"])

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
