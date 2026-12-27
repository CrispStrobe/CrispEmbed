"""Small offline controls for the Nuqta matched-boundary replays."""
import hashlib
import math
from pathlib import Path
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from nuqta_ocr_cross import inventory, validate
from nuqta_ocr_cross_report import CODES, summarize, targets
from nuqta_ocr_history import key
from nuqta_ocr_operator_report import read_log
from nuqta_ocr_propagate import anchor, compare, sha


class CrossTests(unittest.TestCase):
    def test_inventory(self):
        for tokens, steps in [(1, 1), (0, 3), (2, 257), (4097, 3), (True, 4), (1, 2.0)]:
            with self.assertRaises(ValueError):
                targets(tokens, steps)
        mapping = targets(114, 6)
        self.assertEqual(len(mapping), 54)
        self.assertEqual(list(mapping)[:4], ["cross.0.input", "cross.0.conv", "cross.0.ooo", "cross.0.noo"])
        self.assertEqual(CODES, ("ooo", "oon", "ono", "onn", "noo", "non", "nno", "nnn"))
        for step in range(1, 6):
            for code in CODES:
                self.assertEqual(mapping[f"cross.{step}.{code}"], f"cross.{step}.state")
        self.assertEqual(inventory(114, 6)["cross.0.input"], (1, 114, 1024))
        self.assertEqual(inventory(114, 6)["cross.5.input"], (1, 1, 1024))

    def test_mixed_log(self):
        shapes = inventory(114, 2)
        dims = {name: shapes[k] for name, k in targets(114, 2).items()}
        lines = [f"CROSS {name} {math.prod(shape)} 1 1 0 0 0 1 1 0 1" for name, shape in dims.items()]
        lines.insert(0, "DIFF other 1 1 1 0 0 0 1 1 0 1")
        lines.append("CROSSED comparisons=14 strict_failures=0")
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "trace"
            path.write_text("\n".join(lines))
            self.assertEqual(len(read_log(path, dims, label="CROSS", summary_name="CROSSED")), 14)
            for bad in [lines[:-1], lines[:1] + lines[2:], lines + lines[-2:], lines[:3] + lines[2:]]:
                path.write_text("\n".join(bad))
                with self.assertRaises(ValueError):
                    read_log(path, dims, label="CROSS", summary_name="CROSSED")

    def test_continuation_excludes_prefill(self):
        results = {name: dict(rows=2048, negative=99 if name.startswith("cross.0.") else int(name == "cross.1.oon"),
                              negative_ref_energy_fraction=0.1, min_cos=-1, global_cos=0.99,
                              max_abs=0.1, rms=0.01, passed=False) for name in targets(3, 3)}
        totals = summarize(results, 3)
        self.assertEqual(totals["oon"]["negative"], 1)
        self.assertEqual(totals["oon"]["negative_steps"], 1)
        self.assertEqual(totals["ooo"]["negative"], 0)
        self.assertEqual(totals["noo"]["rows"], 4096)

    @unittest.skipIf(np is None, "NumPy required")
    def test_capture_anchors_and_state_history(self):
        arrays = {name: np.ones(shape, np.float32) for name, shape in inventory(3, 2).items()}
        source = {}
        for step, phase in enumerate(("prefill", "cached")):
            for field, stage in (("input", "linear.1.input"), ("conv", "cache.1.conv_states"),
                                 ("state", "cache.1.recurrent_states")):
                source[f"{phase}.{stage}"] = arrays[f"cross.{step}.{field}"].copy()
        history = {key(i, 1): hashlib.sha256(arrays[f"cross.{i}.state"].tobytes()).hexdigest() for i in range(2)}
        self.assertEqual(len(validate(arrays, source, history, 3, 2)), 6)
        for field in ("input", "conv", "state"):
            name = "cross.1." + field
            with self.assertRaises((ValueError, AssertionError)):
                validate({**arrays, name: arrays[name] + 1}, source, history, 3, 2)
        with self.assertRaises(ValueError):
            validate({**arrays, "cross.1.input": arrays["cross.0.input"]}, source, history, 3, 2)

    @unittest.skipIf(np is None, "NumPy required")
    def test_propagation_anchor_and_error(self):
        a = np.ones((3, 4), np.float32)
        taps = {"stage": dict(sha256=sha(a), dtype="float32", shape=[3, 4])}
        anchor("stage", a, taps)
        b = a.copy()
        b[1, 2] += 0.125
        with self.assertRaises(ValueError):
            anchor("stage", b, taps)
        stats = compare(b, a)
        self.assertEqual((stats["max_abs"], stats["peak_row"]), (0.125, 1))
        self.assertLess(stats["min_cos"], stats["global_cos"])
        for bad in [b.astype(np.float64), b.T, np.full_like(b, np.nan)]:
            with self.assertRaises(ValueError):
                compare(bad, a)


if __name__ == "__main__":
    unittest.main()
