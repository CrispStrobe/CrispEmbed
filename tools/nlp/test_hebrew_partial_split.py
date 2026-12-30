import json
from pathlib import Path
import tempfile
import unittest

from hebrew_clitic_source import split_rows
from train_split import IDENTITY, metrics, read


class PartialSplitTests(unittest.TestCase):
    def test_partial_verse_preserves_context_and_masks_scoring(self):
        words = ["וכתב", "ובית", "מלך"]
        row = [
            "verse",
            words,
            words,
            [None] * 3,
            [None] * 3,
            [
                None,
                [["ו", "בית"], ["ו", "בית"], ["CCONJ", "NOUN"], 1],
                [["מלך"], ["מלך"], ["NOUN"], 0],
            ],
        ]
        data = {"train": [row], "dev": [row]}
        self.assertEqual(list(split_rows(data)), [])
        projected = list(split_rows(data, allow_partial=True))
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "rows.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in projected))
            parsed = list(read(path, "dev"))
        self.assertEqual(
            parsed, [(words, [None, ["ו", "בית"], ["מלך"]], [None, 1, 0])] * 2
        )
        rule = ("ו", "", "ו ", "", 1)
        guesses = [(1, 1.0), (1, 1.0), (0, 1.0)] * 2
        score = metrics(parsed, guesses, [IDENTITY, rule], 0, set())
        self.assertEqual(score["tokens"], 4)
        self.assertEqual(score["correct"], 4)
        self.assertEqual(score["predicted"], 2)
        self.assertEqual(score["matched"], 2)

    def test_null_group_requires_null_representative(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "rows.jsonl"
            path.write_text(json.dumps(["dev", "verse", ["ואף"], [None], [0], [None]]))
            with self.assertRaisesRegex(ValueError, "invalid surface expansion"):
                list(read(path, "dev"))
