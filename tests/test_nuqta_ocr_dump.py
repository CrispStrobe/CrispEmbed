"""Lightweight coverage checks for the Nuqta diagnostic tools."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import nuqta_ocr_dump as dump
from nuqta_ocr_report import summarize
from nuqta_ocr_panel import score


class ProbeChecks(unittest.TestCase):
    def test_pins_before_import(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / "preprocess.py").write_text("raise AssertionError()")
            with self.assertRaisesRegex(ValueError, "Pin mismatch"):
                dump.upstream(root, "preprocess.py")
            with self.assertRaisesRegex(ValueError, "Pin mismatch"):
                dump.check(root, {"preprocess.py": "bad"})

    def test_stop_and_coverage(self):
        for stop in dump.STOPS:
            dump.validate_ids([42, stop], 2)
        for ids, n in [([], 0), ([42], 1), ([42, 248046], 1), ([42, 248044, 248046], 3)]:
            with self.assertRaises(ValueError):
                dump.validate_ids(ids, n)

    def test_score(self):
        self.assertEqual(score("ا\u0654", "أ"), dict(nfc_characters=1, edits=0, digits_equal=None,
                                                    combining_marks_equal=None))
        self.assertEqual(score("ثَ ٢", "تَ ٢"), dict(nfc_characters=4, edits=1, digits_equal=True,
                                                   combining_marks_equal=True))
        self.assertEqual(score("ثَ ٢", "ث 2"), dict(nfc_characters=4, edits=2, digits_equal=False,
                                                  combining_marks_equal=False))

    def test_native_trace(self):
        names = ["input.mm_token_type_ids"] + [f"tensor.{i}" for i in range(233)]
        rows = [f"DIFF {name} 47 1 1 0 0 0 2 2 0 1" for name in names]
        for i, token in enumerate([42, 248046]):
            rows.extend([f"DIFF generated.scores.{i} 248320 1 1 0 0 0 2 2 0 1",
                         f"DIFF generated.{i}.decoder.position_ids {4 if i else 188} 1 1 0 0 0 2 2 0 1",
                         f"STEP {i} {token} 10 1 {token} 10 1"])
        rows.extend(["GREEDY 42 248046", "COMPLETE steps=2 min_cos=1 strict_failures=0 first_diff=-1 eos=1",
                     "METRICS comparisons=238 calibrated_failures=0 seconds=1 peak_kib=1"])
        prefix = "FRONTEND rgb=exact prompt=exact tokens=47\n"
        text = 'NATIVE_TEXT "خط\u2028عربي"\n'
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "probe.diff"

            def parse(extra):
                path.write_text(extra + "\n".join(rows))
                return summarize(path, [42, 248046], "f32")

            self.assertEqual(parse("")["native"], {})
            self.assertEqual(parse(prefix + text)["native"], dict(prompt_tokens=47, decoded="خط\u2028عربي"))
            for bad in [prefix, text, prefix * 2 + text, prefix + text * 2, prefix + "NATIVE_TEXT null\n",
                        prefix.replace("47", "48") + text, prefix.replace("exact", "wrong") + text]:
                with self.assertRaises(ValueError):
                    parse(bad)

    def test_partial_or_corrupt_diagnostic(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "probe.diff"
            row = "DIFF input.pixel_values 2 1 1 0 0 0 2 2 0 1\n"
            for bad in ["", "PARTIAL --prefill", row + row, row.replace("2 2", "nan 2"),
                        "STEP 1 42 17 2 42 17 2", "GREEDY 42 248046\nGREEDY 42 248046"]:
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    summarize(path, [42, 248046], "f32")


if __name__ == "__main__":
    unittest.main()
