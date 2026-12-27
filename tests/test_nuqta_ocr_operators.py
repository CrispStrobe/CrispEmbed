"""Small offline controls for the optional Nuqta operator comparison."""
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

try:
    import numpy as np
except ImportError:
    np = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from nuqta_ocr_operators import MATRIX, PREFIX, PROBE, VISION, collect, compare_weights
from nuqta_ocr_operator_report import expected_shapes, read_log


class OperatorTests(unittest.TestCase):
    def test_inventory_and_verdict(self):
        shapes = expected_shapes(114, [[1, 16, 17]], True)
        self.assertEqual(len(shapes), 23)
        self.assertEqual(shapes["prefill.linear.1.qkv"], (1, 114, 6144))
        self.assertEqual(shapes["cached.linear.1.output"], (1, 1, 1024))
        self.assertEqual(len(expected_shapes(114, [[1, 16, 17]], False)), 14)
        for grid in ([], [[2, 4, 4]], [[1, 33, 32]], [[1, 0, 4]]):
            with self.assertRaises(ValueError):
                expected_shapes(114, grid, True)
        rows = [f"DIFF {key} {math.prod(shape)} 1 1 0 0 0 1 1 0 1" for key, shape in shapes.items()]
        summary = "OPERATORS comparisons=23 strict_failures=0"
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "probe"
            path.write_text("\n".join(rows + [summary]))
            self.assertEqual(list(read_log(path, shapes)), list(shapes))
            for bad in [rows, rows[1:] + [summary], rows[::-1] + [summary], rows + [summary, summary],
                        rows + rows[:1] + [summary], rows + [summary[:-1] + "1"],
                        [rows[0].replace(" 1 1 ", " nan 1 ", 1)] + rows[1:] + [summary],
                        [rows[0].replace(" 1 1 ", " 0.9 1 ", 1)] + rows[1:] + [summary]]:
                path.write_text("\n".join(bad))
                with self.assertRaises(ValueError):
                    read_log(path, shapes)

    @unittest.skipIf(np is None, "NumPy required")
    def test_residual_and_original_anchors(self):
        taps = {PROBE + op: np.ones((4, width), dtype=np.float32) for op, width in VISION.items()}
        taps[PREFIX + "embedded"] = np.ones((4, 768), dtype=np.float32)
        taps[PREFIX + "layer.0"] = taps[PREFIX + "embedded"] * 3
        source = {key: value.copy() for key, value in taps.items()}
        source["input.image_grid_thw"] = np.array([[1, 2, 2]])
        for key in ["rotary_cos", "rotary_sin"]:
            source[PREFIX + key] = np.ones((4, 64), dtype=np.float32)
        for key, shape in expected_shapes(2, [[1, 2, 2]], False).items():
            source[key] = np.ones(shape, dtype=np.float32)
        for phase, n in [("prefill", 2), ("cached", 1)]:
            source[f"{phase}.linear.1.input"] = np.ones((1, n, 1024), dtype=np.float32)
        self.assertEqual(len(collect(taps, source)), 29)
        for key in [PREFIX + "embedded", PROBE + "attention", PROBE + "down"]:
            with self.assertRaises(AssertionError):
                collect({**taps, key: taps[key] + 1}, source)
        with self.assertRaises(ValueError):
            collect({**taps, PROBE + "unused": None}, source)

    @unittest.skipIf(np is None, "NumPy required")
    def test_only_selected_weight_can_change(self):
        def tensor(name, kind):
            return SimpleNamespace(name=name, tensor_type=SimpleNamespace(name=kind),
                                   shape=np.array([1024, 6144]), data=np.zeros(4, dtype=np.uint8))

        common = [tensor(str(i), "F16") for i in range(494)]
        a = SimpleNamespace(tensors=[*common, tensor(MATRIX, "Q4_K")])
        b = SimpleNamespace(tensors=[*common, tensor(MATRIX, "Q8_0")])
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"gguf": SimpleNamespace(
                GGUFReader=lambda p: a if p.name == "base" else b)}):
            base, candidate = [Path(tmp) / s for s in ("base", "candidate")]
            base.write_bytes(b"a")
            candidate.write_bytes(b"bb")
            self.assertEqual(compare_weights(base, candidate, "Q8_0")["growth"], 1)
            with self.assertRaises(ValueError):
                compare_weights(base, candidate, "F16")
            b.tensors[3] = tensor("3", "F16")
            b.tensors[3].data[0] = 4
            with self.assertRaisesRegex(ValueError, "Unexpected change"):
                compare_weights(base, candidate, "Q8_0")


if __name__ == "__main__":
    unittest.main()
