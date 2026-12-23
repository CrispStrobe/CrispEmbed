"""Tests of the correction and of the imported capture. Runs no model.

  python3 -m unittest test_corrected
"""
import hashlib
import json
import unittest

import corrected
import layout_score as ls

PAGES = ls.load(ls.HERE / "pages.json")
SIZES = {p["name"]: p["size"] for p in PAGES["pages"]}
CAPTURE = ls.load(ls.HERE / "capture.json")


class Correction(unittest.TestCase):
    def test_inverts_the_runtime(self):
        """The two scalings of layout_detect.cpp, then the correction."""
        for w, h in ((1920, 2079), (512, 512), (500, 650)):
            page = [0.1 * w, 0.2 * h, 0.7 * w, 0.9 * h]
            captured = [page[0] / (640 / w), page[1] / (640 / h), page[2] / (640 / w), page[3] / (640 / h)]
            for a, b in zip(corrected.unscale(captured, (w, h)), page):
                self.assertAlmostEqual(a, b)

    def test_rejects_new_runtime_capture(self):
        for key in ("base", "commit"):
            other = dict(CAPTURE, source={**CAPTURE["source"], key: "f" * 40})
            with self.assertRaisesRegex(ValueError, "original double-scaled capture"):
                corrected.correct(other, SIZES)

    def test_only_regions_change(self):
        fixed = corrected.correct(CAPTURE, SIZES)
        for name, page in CAPTURE["pipeline"].items():
            for key in ("boxes", "text", "reading_order"):
                self.assertEqual(fixed["pipeline"][name][key], page[key])
        for name, runs in CAPTURE["layout"].items():
            self.assertEqual([r[:2] for r in fixed["layout"][name][0]["regions"]], [r[:2] for r in runs[0]["regions"]])
        self.assertEqual(fixed["boxes"], CAPTURE["boxes"])


class Capture(unittest.TestCase):
    def test_coverage_and_pins(self):
        receipt = ls.load(ls.HERE / "receipt.json")
        self.assertEqual((len(CAPTURE["layout"]), len(CAPTURE["pipeline"]), len(CAPTURE["boxes"]), len(CAPTURE["no_layout"])), (47, 39, 8, 3))
        self.assertEqual((CAPTURE["blocked"], CAPTURE["skipped"], CAPTURE["complete"], receipt["finished"]), ({}, [], True, True))
        self.assertEqual(CAPTURE["source"]["models"][PAGES["layout_model"]["file"]], PAGES["layout_model"]["sha256"])
        self.assertEqual({s["rc"] for s in receipt["steps"].values()}, {0})
        for name, want in receipt["overlay"].items():
            if "/layout/" in name:
                self.assertEqual(hashlib.sha256((ls.ROOT / name).read_bytes()).hexdigest(), want, name)

    def test_runtime_order_in_32_bit(self):
        for name, page in CAPTURE["pipeline"].items():
            self.assertEqual(page["reading_order"], corrected.runtime_rows(page["boxes"]), name)


if __name__ == "__main__":
    unittest.main()
