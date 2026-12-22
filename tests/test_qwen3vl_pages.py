"""Checks for the reduced Qwen3-VL 2B page and form replay. Standard library only."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

LANE = Path(__file__).parent / "results/ocr-portfolio/qwen3vl/20261222"
sys.path.insert(0, str(LANE))
import pages  # noqa: E402
import recipes  # noqa: E402
import replay  # noqa: E402


class Scoring(unittest.TestCase):
    def test_cer(self):
        self.assertEqual(pages.cer("<b>a  b</b>\nc &amp;", "a b c &"), 0)
        self.assertEqual(pages.cer("kitten", "sitting"), round(3 / 7, 4))
        self.assertEqual(pages.cer("", "abcd"), 1)

    def test_edits(self):
        self.assertEqual(pages.edits("one 2 three", "one two three"), dict(count=1, first=[["two", "2"]]))
        self.assertEqual(pages.edits("same", "same")["count"], 0)

    def test_failed_client_log_is_not_reduced(self):
        log = LANE / "HANDOFF.md"  # any text without rows
        with self.assertRaisesRegex(ValueError, "run rejected"):
            pages.reduce(log, log, LANE, "0")

    def test_only_missing_rows_may_be_kept(self):
        for problems, kept in ((["text: missing [('q8_0', 'a.png')]"], True), (["text: missing []", "exit 1"], False)):
            error = ValueError("run rejected")
            error.problems = problems
            with mock.patch.object(replay, "check", side_effect=error), tempfile.TemporaryDirectory() as truth:
                for name in json.loads((pages.ROOT / "tests/results/vlm-runtime-panel-20261220.json").read_text(encoding="utf-8"))["pages"]:
                    (Path(truth) / name).with_suffix(".txt").write_text("a")
                # A kept run goes on to read the rows, and this file has none.
                with self.assertRaises(KeyError if kept else ValueError):
                    pages.reduce(LANE / "HANDOFF.md", LANE / "HANDOFF.md", truth, "0")


@unittest.skipUnless((LANE / "pages.json").exists(), "no page run yet")
class Receipt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((LANE / "pages.json").read_text(encoding="utf-8"))

    def test_required_rows(self):
        panel = json.loads((pages.ROOT / "tests/results/vlm-runtime-panel-20261220.json").read_text(encoding="utf-8"))["pages"]
        names = {*panel, *replay.FORMS}
        self.assertEqual(set(self.data["pages"]), names)
        for arm in recipes.PAGE_REQUIRED:
            self.assertEqual(set(self.data["arms"][arm]), names)
        gone = [(a, n) for a in recipes.PAGE_TEXT for n in sorted(names) if "text" not in self.data["arms"][a][n]]
        self.assertEqual(self.data["missing"], [f"text: missing {gone}"] if gone else [])
        self.assertEqual(self.data["complete"], not gone)
        self.assertEqual(self.data["counts"]["page"], sum(map(len, self.data["arms"].values())))

    def test_scores_and_text_agree(self):
        for rows in self.data["arms"].values():
            for page, row in rows.items():
                ref = self.data["pages"][page]
                self.assertEqual(row["positions"], ref["tokens"])
                self.assertEqual(row["flips"] == 0, not row["first_flips"])
                if "text" in row:
                    self.assertEqual(row["text"]["exact"], row["text"]["tokens_sha256"] == ref["tokens_sha256"])
                    self.assertEqual(row["text"]["start"], row["first_flips"][0][0] if row["flips"] else None)

    def test_tables_match_the_handoff(self):
        # The other two tables also need the follow-up job, see test_qwen3vl_followup.
        self.assertIn(pages.tables(self.data)[1], (LANE / "HANDOFF.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
