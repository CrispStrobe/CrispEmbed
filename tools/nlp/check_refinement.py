"""Small component alignment and partition checks for a hosted PyTorch setup."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from expand_train import Word, select
from paired_pos import compare
from refine_pos import component_row, prepare, projected


class ComponentTraining(unittest.TestCase):
    def test_paired_masks(self):
        report = compare(
            [["VERB", None], ["ADV", "NOUN"]],
            [["NOUN", "X"], ["ADV", "NOUN"]],
            [["VERB", "Y"], ["ADJ", "NOUN"]],
            draws=128,
        )
        self.assertEqual(report["tokens"], 3)
        self.assertEqual((report["fixed"], report["broken"]), (1, 1))
        self.assertEqual(report["delta_points"], 0)

    def test_external_head(self):
        group = [Word(1, "ב", "ADP", 2), Word(2, "ירושלים", "PROPN", 3)]
        groups, heads, tags, labels = select([group])
        self.assertEqual((heads, tags), ([1], ["PROPN"]))
        self.assertEqual(
            component_row(groups, heads, tags, labels),
            (["ב", "ירושלים"], ["ADP", "PROPN"]),
        )
        with self.assertRaises(ValueError):
            component_row(groups, [0], tags, labels)

    def test_projection(self):
        words, tags = projected(["وبعد"], ["ADV"], lambda _: (["و", "بعد"], [1]))
        self.assertEqual(words, ["و", "بعد"])
        self.assertEqual(tags, [None, "ADV"])

    def test_replay_does_not_train_on_dev_or_test(self):
        rows = [
            [
                "train",
                "work",
                ["وبعد"],
                [["و", "بعد"]],
                [1],
                ["ADV"],
                [["CCONJ", "ADV"]],
            ],
            ["dev", "held", ["كتب"], [["كتب"]], [0], ["VERB"]],
            ["test", "external", ["رفض"], [["رفض"]], [0], ["VERB"]],
        ]
        with TemporaryDirectory() as temp:
            path = Path(temp) / "rows"
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            train, dev, counts = prepare(
                path, {"upos": ["ADV", "VERB", "CCONJ"]}, lambda forms: (forms, [0])
            )
        self.assertEqual(train, [(["و", "بعد"], ["CCONJ", "ADV"]), (["وبعد"], ["ADV"])])
        self.assertEqual(dev, [(["كتب"], ["VERB"])])
        self.assertEqual(counts["extra_labels"], 1)


if __name__ == "__main__":
    unittest.main()
