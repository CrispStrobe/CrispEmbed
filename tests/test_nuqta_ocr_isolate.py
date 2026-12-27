"""Small diagnostic fixtures. No checkpoint, PyTorch or network required."""
from pathlib import Path
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from nuqta_ocr_isolate import cache_rows, check_stats, raw_tensor


@unittest.skipIf(np is None, "NumPy required for raw tensor checks")
class IsolationChecks(unittest.TestCase):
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
