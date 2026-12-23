"""Tests of the evaluator and the collector. Uses only committed files."""
import copy
import json
import re
import unittest
from hashlib import sha256

import collect
import rule
import score

REVIEW = dict(
    schema="crispembed.ocr.review", schema_version=1,
    geometry=dict(collect.SPACES, input_width=200, input_height=100, recognition_width=200,
                  recognition_height=100, coordinates_valid_for_input=True),
    capabilities=dict(layout_configured=True), reading_order=[1, 0],
    regions=[dict(bbox=[10, 10, 20, 10], text="a"), dict(bbox=[10, 60, 20, 10], text="b")],
    layout=[dict(label="table", raw_label="table", confidence=0.9, bbox=[0, 50, 100, 40]),
            dict(label="text", raw_label="text", confidence=0.9, bbox=[0, 0, 100, 40])])


class Score(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = score.build()

    def test_rule_is_the_preregistered_one(self):
        want = re.search(r"SHA-256: `(\w{64})`", (score.HERE / "PREREGISTRATION.md").read_text(encoding="utf-8"))[1]
        self.assertEqual(sha256((score.HERE / "rule.py").read_bytes()).hexdigest(), want)

    def test_committed_files_are_current(self):
        self.assertEqual((score.HERE / "report.json").read_text(encoding="utf-8"), score.gs.dump(self.report))
        self.assertEqual((score.HERE / "SUMMARY.md").read_text(encoding="utf-8"), score.summary(self.report))

    def test_agrees_with_the_earlier_reports(self):
        arms = self.report["frozen"][score.LARGE]["pipeline"]
        self.assertEqual([arms[s]["edits"][k] for k in ("rows", score.MANUAL) for s in ("unset", "on")],
                         [2268, 2323, 1867, 289])  # FOLLOWUP.md
        totals = self.report["totals"]["frozen"]
        self.assertEqual([totals[k]["rows"] for k in ("pipeline unset", "pipeline on", "cli unset", "cli on")],
                         [3759, 3255, 3951, 3312])
        for page in self.report["frozen"].values():
            self.assertTrue(all(a["rows_equal_printed_text"] for a in page["cli"].values()))

    def test_inversions(self):
        self.assertEqual([score.inversions(o) for o in ([0, 1, 2], [2, 1, 0], [1, 0, 2])], [0, 3, 1])

    def test_marker_cut(self):
        left, right = ([[x, 20 * k, x + 80, 20 * k + 10] for k in range(1, 5)] for x in (0, 120))
        self.assertEqual(score.marker(left + right, 200), list(range(8)))
        heading = [[0, 0, 200, 10]]
        self.assertEqual(score.marker(heading + left + right, 200), list(range(9)))
        self.assertEqual(score.marker(left[:1] + right[:1], 200), [0, 1])

    def test_simulated_words_stay_in_their_box(self):
        area = [10, 10, 110, 60]
        words = score.fill(["one two three\nfour five"], [area])
        self.assertEqual(len(words), 5)
        self.assertTrue(all(b[0] >= 10 and b[1] >= 10 and b[2] <= 110.001 and b[3] <= 60.001 for b in words))
        self.assertEqual(rule.order(words), list(range(5)))


class Collect(unittest.TestCase):
    def review(self, **geometry):
        out = copy.deepcopy(REVIEW)
        out["geometry"].update(geometry)
        return out

    def test_tables(self):
        got = collect.collect(self.review())
        self.assertEqual((got["in_table"], got["not_comparable"], got["boxes"][1]), ([1], None, [10, 60, 30, 70]))
        json.dumps(got, allow_nan=False)

    def test_unknown_is_not_empty(self):
        self.assertIsNone(collect.collect(self.review(coordinates_valid_for_input=False))["in_table"])
        no_model = self.review()
        no_model["capabilities"]["layout_configured"], no_model["layout"] = False, []
        self.assertIsNone(collect.collect(no_model)["in_table"])
        no_table = self.review()
        no_table["layout"] = []
        self.assertEqual(collect.collect(no_table)["in_table"], [])

    def test_bad_input_is_refused(self):
        bad = [self.review(layout_space="recognition_image"), dict(self.review(), schema_version=2),
               dict(self.review(), reading_order=[0, 0]), self.review(), self.review()]
        bad[3]["regions"][0]["bbox"] = [0, 0, float("nan"), 1]
        bad[4]["layout"][0]["bbox"] = [0, 0, -1, 1]
        for review in bad:
            with self.assertRaises(ValueError):
                collect.collect(review)


if __name__ == "__main__":
    unittest.main()
