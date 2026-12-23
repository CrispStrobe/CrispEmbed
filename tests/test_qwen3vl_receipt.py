"""Cross-platform checks of the retained native CPU comparison."""
import json
from pathlib import Path
import unittest

LANE = Path(__file__).parent / "results/ocr-portfolio/qwen3vl/20261222"


class NativeReceipt(unittest.TestCase):
    def test_matched_pages_and_controls(self):
        data = json.loads((LANE / "native.json").read_text(encoding="utf-8"))
        refs = json.loads((LANE / "followup-cases.json").read_text(encoding="utf-8"))["references"]
        self.assertTrue(data["complete"])
        self.assertEqual(data["mismatches"], [])
        self.assertEqual(len(refs), 8)
        self.assertEqual(data["counts"]["skipped"], 9)
        shipped = [(r["quant"], r["page"]) for r in data["cases"] if r["mode"] == "shipped"]
        self.assertCountEqual(shipped, [("q8_0", p) for p in
                              ("simple_form.png", "commons_example_receipt.png", "de_prose.png")])
        receipt = next(r for r in data["cases"] if r["mode"] == "shipped"
                       and r["page"] == "commons_example_receipt.png")
        self.assertIn(["48.04", "36.04"], receipt["edits_against_free"]["first"])
        shifts = [r["score_shift"] for r in data["logits"] if r["source"] == "forced"]
        self.assertEqual(len(shifts), 12)
        self.assertTrue(all(s["kv_slots"][0] > s["kv_slots"][1] for s in shifts))
        self.assertEqual(sum(s["changed"] > 0 for s in shifts), 10)
        for quant, threshold, passed, minimum, flips, exact, eos in (
            ("q8_0", 0.97, 7, 0.938034, 5, 4, 8),
            ("q4_k", 0.94, 0, 0.584182, 38, 0, 7),
        ):
            with self.subTest(quant=quant):
                rows = [r for r in data["logits"] if r["quant"] == quant]
                free = [r for r in data["cases"] if r["quant"] == quant and r["mode"] == "free"]
                for group in (rows, free):
                    self.assertCountEqual([r["page"] for r in group], list(refs))
                for row in rows:
                    self.assertTrue(row["complete"])
                    self.assertEqual(row["positions"], len(refs[row["page"]]["tokens"]))
                self.assertEqual(sum(r["positions"] for r in rows), 1977)
                self.assertEqual(sum(r["cos_min"] > threshold for r in rows), passed)
                self.assertEqual(min(r["cos_min"] for r in rows), minimum)
                self.assertEqual(sum(r["flips"] for r in rows), flips)
                self.assertEqual(sum(r["exact"] for r in free), exact)
                self.assertEqual(sum(r["eos"] for r in free), eos)
