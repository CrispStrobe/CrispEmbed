"""Small cache-history controls for the offline Nuqta diagnostic."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import numpy as np
except ImportError:
    np = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from nuqta_ocr_history import LAYERS, SHAPE, key, record, verify_anchors
from nuqta_ocr_history_report import read_states, aggregate


class HistoryTests(unittest.TestCase):
    def test_log_order_and_completeness(self):
        rows = [f"STATE {key(i, layer)} 262144 1 1 0 0 0 1 1 0 1"
                for i in range(2) for layer in LAYERS]
        totals = "HISTORY steps=2 comparisons=6 strict_failures=0"
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "trace"
            path.write_text("\n".join(rows + [totals]))
            self.assertEqual(len(read_states(path, 2)), 6)
            boundary = rows[0].replace(" 1 1 0 ", " 0.999989986 1 0.00200000009 ", 1)
            path.write_text("\n".join([boundary] + rows[1:] + [totals]))
            self.assertEqual(len(read_states(path, 2)), 6)
            for bad in [rows, rows[1:] + [totals], rows[::-1] + [totals], rows * 2 + [totals],
                        rows + [totals, totals], rows + [totals[:-1] + "1"],
                        [rows[0].replace(" 0 1", " 2048 1")] + rows[1:] + [totals],
                        [rows[0].replace(" 1 1 0 ", " 0.9 1 0 ", 1)] + rows[1:] + [totals],
                        [rows[0].replace("262144", "1")] + rows[1:] + [totals],
                        [rows[0].replace(" 1 ", " nan ")] + rows[1:] + [totals]]:
                path.write_text("\n".join(bad))
                with self.assertRaises(ValueError):
                    read_states(path, 2)

    def test_prefill_is_separate(self):
        rows = [dict(step=i, min_cos=v, global_cos=v, negative=i + 1, rows=2048,
                     negative_ref_energy_fraction=0.1) for i, v in enumerate([0, 0.9, 0.7, 0.8])]
        report = aggregate(rows)
        self.assertEqual(report["negative_rows"], 9)
        self.assertEqual(report["steps"], 3)
        self.assertEqual(report["rows"], 6144)
        self.assertEqual(report["worst_global"]["step"], 2)
        for incomplete in [rows[:1], rows[1:], rows[::-1]]:
            with self.assertRaises(ValueError):
                aggregate(incomplete)

    @unittest.skipIf(np is None, "NumPy required for capture")
    def test_snapshots_own_storage_and_match_anchors(self):
        class Tensor:
            data = np.zeros(SHAPE, dtype="<f4")

            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self.data

        tensor = Tensor()
        output = SimpleNamespace(past_key_values=SimpleNamespace(
            layers=[SimpleNamespace(recurrent_states=tensor) for _ in range(26)]))
        states = {}
        record(output, states)
        tensor.data.fill(1)
        record(output, states)
        tensor.data.fill(2)
        ids = [12, 248046]
        source = {"generated.ids": [ids]}
        for i, phase in enumerate(["prefill", "cached"]):
            for layer in LAYERS:
                source[f"{phase}.cache.{layer}.recurrent_states"] = np.full(SHAPE, i, dtype="<f4")
        verify_anchors(states, ids, source)
        with self.assertRaises(ValueError):
            verify_anchors(states, [12, 13, 248046], source)
        states[key(1, 23)][0, 0, 0, 0] = 0
        with self.assertRaises(AssertionError):
            verify_anchors(states, ids, source)
        tensor.data.fill(np.nan)
        with self.assertRaises(ValueError):
            record(output, {})


if __name__ == "__main__":
    unittest.main()
