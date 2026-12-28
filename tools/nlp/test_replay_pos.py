"""Small controlled checks of clitic replay and Hebrew exclusions."""

from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from bare_alias import extend
from replay_pos import surface_row, training_rows, update_average


class ReplayTests(unittest.TestCase):
    def test_change_only_representative(self):
        forms = ["قال", "وبعد"]
        parts = [["قال"], ["و", "بعد"]]
        tags = ["VERB", "ADV"]

        def expand(_):
            return ["قال", "و", "بعد"], [0, 1]

        projected, changed = surface_row(forms, parts, [0, 1], tags, expand)
        self.assertTrue(changed)
        self.assertEqual(projected[1], ["VERB", "ADV", None])
        self.assertFalse(surface_row(forms, parts, [0, 0], tags, expand)[1])
        row = ["train", "edition", forms, parts, [0, 1], tags, [["VERB"], ["CCONJ", "ADV"]]]
        with TemporaryDirectory() as d:
            counts = Counter()
            source = Path(d, "rows.jsonl")
            heldout = ["test", *row[1:6]]
            source.write_text(json.dumps(row) + "\n" + json.dumps(heldout) + "\n")
            train, dev = training_rows(source, expand, counts)
            self.assertEqual(train[1], projected)
            self.assertEqual(counts["representative_only"], 1)
            self.assertEqual(counts["different_words"], 0)
            self.assertEqual(dev, [])

    def test_reject_supplemental_dev_and_duplicate_representatives(self):
        with TemporaryDirectory() as d:
            source = Path(d, "bad.jsonl")
            source.write_text('["dev", "pby-classics/42", [], [], [], []]\n')
            with self.assertRaisesRegex(ValueError, "supplemental"):
                training_rows(source, None, {}, extra=True)
        with self.assertRaisesRegex(ValueError, "representative"):
            surface_row(["a", "b"], [["a"], ["b"]], [0, 0], ["X", "X"],
                        lambda forms: (forms, [0, 0]))

    def test_averaging_includes_parent(self):
        parent = torch.nn.Linear(1, 1, bias=False)
        new = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            parent.weight.fill_(1)
            new.weight.fill_(3)
        update_average(parent, new, 1)
        self.assertEqual(parent.weight.item(), 2.0)
        update_average(parent, new, 2)
        self.assertAlmostEqual(parent.weight.item(), 7 / 3, places=5)

    def test_keep_existing_embeddings_and_hamza(self):
        words = ["علم", "عَلَم", "كَتَبَ", "كُتُب", "أَمَل"]
        table = torch.arange(len(words), dtype=torch.float).view(-1, 1)
        original = {"vocab": {"word": words}, "model": {"word.weight": table}}
        state, count = extend(original)
        self.assertEqual(count, 2)
        self.assertEqual(state["vocab"]["word"], words + ["أمل", "كتب"])
        self.assertEqual(state["model"]["word.weight"][-1].item(), 2.5)
        self.assertTrue(torch.equal(state["model"]["word.weight"][:5], table))
        self.assertEqual(len(words), 5)
