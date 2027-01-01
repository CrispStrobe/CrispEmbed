"""Small diagnostic fixtures. No checkpoint, PyTorch or network required."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from nuqta_ocr_compare_cpu import compare, KEYS
from nuqta_ocr_patch import project
from nuqta_ocr_isolate import cache_rows, check_stats, raw_tensor


@unittest.skipIf(np is None, "NumPy required for raw tensor checks")
class IsolationChecks(unittest.TestCase):
    def test_cross_cpu_requires_matched_inputs_and_taps(self):
        anchor = Path(__file__).parent / "results/ocr-portfolio/nuqta/08b/invoice-capture.json"
        with tempfile.TemporaryDirectory() as work:
            paths = [Path(work) / label / "cpu.npz" for label in ("one", "two")]
            for index, path in enumerate(paths):
                path.parent.mkdir()
                (path.parent / "capture.json").write_bytes(anchor.read_bytes())
                values = np.array([[1.], [index]], dtype="<f4")
                np.savez(path, **{key: values for key in KEYS})
                spec = dict(shape=[2, 1], dtype="float32", sha256=hashlib.sha256(values.tobytes()).hexdigest())
                manifest = dict(version=1, layout="numpy C", tensors={key: spec for key in KEYS})
                (path.parent / "taps.json").write_text(json.dumps(manifest))
            result = compare(*paths)
            self.assertEqual(result["differences"][KEYS[-1]], dict(row=1, max_abs=1.0))
            paths[1].write_bytes(paths[0].read_bytes())
            with self.assertRaisesRegex(ValueError, "Unverified tap"):
                compare(*paths)
            changed = json.loads(anchor.read_text())
            changed["threads"] += 1
            (paths[1].parent / "capture.json").write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "Different control: threads"):
                compare(*paths)

    def test_patch_layout_and_bias_rounding(self):
        pixels = np.zeros((2, 1536), dtype="<f4")
        weight = np.zeros((768, 3, 2, 16, 16), dtype="<f4")
        bias = np.zeros(768, dtype="<f4")
        weight[17, 1, 1, 3, 4:6] = 1
        pixels[1, 820:822] = [1, 2**-24]
        bias[17] = -1
        original = np.zeros((2, 768), dtype="<f4")
        original[0, 17] = -1
        native = original.copy()
        native[1, 17] = 2**-24
        result = project(pixels, weight, bias, original, native)
        self.assertEqual(result["native_vs_f64"]["max_abs"], 0)
        self.assertEqual(result["split_vs_original"]["max_abs"], 0)
        worst = result["original_vs_f64"]
        self.assertEqual((worst["row"], worst["channel"], worst["max_abs"]), (1, 17, 2**-24))
        with self.assertRaises(ValueError):
            project(pixels, weight.reshape(768, -1), bias, original, native)

    def test_signed_rows_and_energy(self):
        ref = np.array([[[[100., 0.], [0., 0.]], [[0., 1.], [0., 0.]]]], dtype="<f4")
        native = ref.copy()
        native[0, 1, 0, 1] = -2
        report = cache_rows(native, ref)
        self.assertEqual((report["negative"], report["worst_head"], report["worst_row"]), (1, 1, 0))
        self.assertEqual(report["min_cos"], -1)
        self.assertGreater(report["global_cos"], 0.999)
        self.assertEqual(report["worst_max_abs"], 3)
        self.assertAlmostEqual(report["negative_ref_energy_fraction"], 1 / 10001)

    def test_zero_convention(self):
        ref = np.ones((1, 2, 2, 3), dtype="<f4")
        ref[0, 0, 0] = 0
        self.assertEqual(cache_rows(ref, ref)["min_cos"], 1)
        native = ref.copy()
        native[0, 0, 0] = 1
        self.assertEqual(cache_rows(native, ref)["min_cos"], 0)
        for bad in (ref[0], ref * np.nan, ref * 0, ref[..., :1]):
            with self.assertRaises(ValueError):
                cache_rows(bad, ref)

    def test_stale_dump_with_unchanged_peak(self):
        ref = np.ones((2, 2), dtype="<f4")
        native = np.array([[1., 1.], [3., 1.]], dtype="<f4")
        # Count, cosines, peak, mean, RMS, both norms, peak row and strict flag.
        fields = "4 0 0 2 0.5 1 3.46410162 2 1 0".split()
        self.assertTrue(check_stats(native, ref, fields))
        native[0, 0] = 2.
        self.assertFalse(check_stats(native, ref, fields))

    def test_dump_length_and_finiteness(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            path = root / "state.f32"
            values = np.arange(8, dtype="<f4").reshape(2, 4)
            values.tofile(path)
            np.testing.assert_array_equal(raw_tensor(root, "state", values.shape), values)
            for data in (values.tobytes()[:-1], values.tobytes() + b"x", (values * np.nan).tobytes()):
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    raw_tensor(root, "state", values.shape)


if __name__ == "__main__":
    unittest.main()
