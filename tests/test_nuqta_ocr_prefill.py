"""Lightweight coverage for the prefill and sensitive-weight probes."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from nuqta_ocr_overrides import compare, overrides
from nuqta_ocr_prefill import CONV, FIELDS, INPUT, STATE
from nuqta_ocr_prefill_report import TRIALS, check_restorations, segments, targets


class PrefillTests(unittest.TestCase):
    def test_inventory(self):
        names = targets()
        self.assertEqual(len(names), 51)
        self.assertEqual(len(set(FIELDS)), 15)
        self.assertEqual(set(FIELDS) - set(names.values()), {"input.rgb", "input.input_ids"})
        for trial in TRIALS:
            self.assertEqual(names[f"trace.{trial}.state"], STATE)
            self.assertEqual(names[f"trace.{trial}.conv"], CONV)
            self.assertEqual(names[f"trace.{trial}.input"], INPUT)
        self.assertNotIn("trace.mlp.attention", names)
        self.assertNotIn("trace.input.layer0", names)

    def test_weight_groups(self):
        self.assertEqual(overrides(["down"]), {"l.layers.0.mlp.down_proj.weight": "Q8_0"})
        self.assertEqual(overrides(["ab0", "ab1"]),
                         {f"l.layers.{i}.linear_attn.in_proj_{key}.weight": "F16" for i in [0, 1] for key in "ab"})
        for groups in [[], ["ab1", "ab1"]]:
            with self.assertRaises(ValueError):
                overrides(groups)

    @unittest.skipIf(np is None, "NumPy required")
    def test_restore_subsets(self):
        masks = segments(np.array([[0, 1, 1, 0, 0, 0, 0, 0]], dtype=np.float32))
        self.assertEqual([int(v.sum()) for v in masks.values()], [2, 6, 4])
        for bad in ([0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0, 1], [2, 0, 0, 0, 0]):
            with self.assertRaises(ValueError):
                segments(np.array([bad]))
        x = np.arange(16).reshape(1, 8, 2)
        original = x + 1
        trials = {k + "1": x + v[None, :, None] for k, v in masks.items()}
        trials["input"] = original
        check_restorations(original, x, trials, masks)
        for key in trials:
            with self.assertRaises(AssertionError):
                check_restorations(original, x, {**trials, key: x}, masks)

    @unittest.skipIf(np is None, "NumPy required")
    def test_byte_growth_and_unrelated_mutations(self):
        def tensor(name, kind="Q4_K"):
            return SimpleNamespace(name=name, tensor_type=SimpleNamespace(name=kind), shape=np.array([1024, 16]),
                                   data=np.zeros(4 if kind == "Q4_K" else 8, dtype=np.uint8))

        names = list(overrides(["ab1"])) + [str(i) for i in range(493)]
        before = SimpleNamespace(tensors=[tensor(n) for n in names])
        after = SimpleNamespace(tensors=[tensor(n, "F16" if i < 2 else "Q4_K") for i, n in enumerate(names)])
        with tempfile.TemporaryDirectory() as work, patch.dict(sys.modules, {"gguf": SimpleNamespace(
                GGUFReader=lambda p: before if p.name == "base" else after)}):
            a, b = [Path(work) / name for name in ("base", "trial")]
            a.write_bytes(bytes(1))
            b.write_bytes(bytes(9))
            self.assertEqual(compare(a, b, ["ab1"])["growth"], 8)
            with self.assertRaises(ValueError):
                compare(a, b, ["ab0"])
            b.write_bytes(bytes(7))
            with self.assertRaisesRegex(ValueError, "growth"):
                compare(a, b, ["ab1"])
            after.tensors[3].data[0] = 1
            with self.assertRaisesRegex(ValueError, "Unrelated"):
                compare(a, b, ["ab1"])


if __name__ == "__main__":
    unittest.main()
