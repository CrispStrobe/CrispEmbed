"""No inference required. Reject incomplete parity evidence and visual-order RTL."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from tesseract_languages_gate import LINES, STAGES, check_lines


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(truth=text, numpy=text, official=text, native={
            "f16": dict(text=text, parity=True, cosine=dict.fromkeys(STAGES, 1.0))
        }) for text in LINES["heb"]]

    def check(self):
        check_lines("heb", dict(lines=self.rows), "f16")

    def test_requires_full_panel(self):
        self.check()
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.check()

    def test_agreeing_reversal_is_wrong(self):
        row = self.rows[1]
        row["numpy"] = row["native"]["f16"]["text"] = row["truth"][::-1]
        with self.assertRaisesRegex(ValueError, "transcript"):
            self.check()

    def test_missing_and_nonfinite_stages(self):
        scores = self.rows[0]["native"]["f16"]["cosine"]
        del scores["logits"]
        with self.assertRaisesRegex(ValueError, "parity"):
            self.check()
        for value in (float("nan"), 0.989):
            scores["logits"] = value
            with self.assertRaisesRegex(ValueError, "parity"):
                self.check()
