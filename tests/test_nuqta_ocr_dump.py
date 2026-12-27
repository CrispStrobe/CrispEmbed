"""Lightweight coverage checks for the Nuqta diagnostic tools."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import nuqta_ocr_dump as dump
from nuqta_ocr_report import summarize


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
