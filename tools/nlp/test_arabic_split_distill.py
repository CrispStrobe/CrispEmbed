"""Check that teacher and student positions refer to the same written word."""

import json
from pathlib import Path
import tempfile
import unittest

from arabic_split_distill import read_examples


class SplitAlignmentTest(unittest.TestCase):
    def test_same_pieces_with_a_different_representative(self):
        forms = ["والكتاب", "مفيد"]
        groups = [["و", "الكتاب"], ["مفيد"]]
        tags = ["NOUN", "ADJ"]

        def expand(words):
            self.assertEqual(words, forms)
            return ["و", "الكتاب", "مفيد"], [0, 2]

        with tempfile.TemporaryDirectory() as work:
            source = Path(work) / "rows.jsonl"
            lines = [[part, "example", forms, groups, [1, 0], tags]
                     for part in ("train", "dev")]
            lines.append(["test", "example", ["excluded"], None, None, None])
            source.write_text("".join(json.dumps(row) + "\n" for row in lines))
            train, dev, counts = read_examples(source, expand)
        (student, (teacher, before, after, targets)), = train
        self.assertEqual(student[1], ["NOUN", None, "ADJ"])
        self.assertEqual(teacher[1], [None, "NOUN", "ADJ"])
        self.assertEqual((before, after, targets), ([1, 2], [0, 2], tags))
        self.assertEqual(dev, [student])
        self.assertEqual(counts["representative_only"], 1)
        self.assertEqual(counts["changed_words"], 0)
