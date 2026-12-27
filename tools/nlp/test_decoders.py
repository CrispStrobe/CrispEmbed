"""Contract checks for fixed-root parsing, calibration masks and paired POS training."""
import json
import unittest

import torch

from audit_parser import attachment, entities, ROOT
from contrast_pos import adjust


class Decoders(unittest.TestCase):
    def test_scored_rows(self):
        sentences = [[
            ((-100, 0, 0, -100), "VERB", "root", 0, 0, 0, 1, -3),
            ((-100, 1, 1, 0), "PROPN", "nsubj", 0, 2, 0, 1, -1),
            ((-100, -100, -100, -100), "X", "other", 2, 0, 1, 2, 5),
            ((-100, -100, 0, -100), "PUNCT", "punct", 0, 0, 1, 1, 2),
        ]]
        a = attachment(sentences)
        self.assertEqual((a["uas_tokens"], a["tree_las"], a["fixed"]), (2, 2, 1))
        self.assertEqual(entities(sentences, None)["hits"], 0)
        self.assertEqual(entities(sentences, -2)["f1"], 1)
        self.assertEqual(entities(sentences, -1)["predicted"], 0)

    def test_residual(self):
        logits = torch.tensor([[2., 4., 7.]])
        x = torch.tensor([[2., 3.]])
        delta = torch.tensor([1., 2., 4.])
        result = adjust(logits, x, (0, 2), delta, 0.5)
        torch.testing.assert_close(result, torch.tensor([[5., 4., 4.]]))
        torch.testing.assert_close(adjust(logits, x, (0, 2), delta, 0), logits)

    def test_receipts(self):
        folder = ROOT / "docs/validation/nlp/trees"
        paired = json.loads((folder/"parser.json").read_text())
        integrated = json.loads((folder/"integrated.json").read_text())
        self.assertEqual(set(paired), {"ar", "fa", "grc", "he", "la"})
        for lang, a in paired.items():
            s = integrated[lang]
            self.assertEqual(a["tree_uas"] - a["greedy_uas"], a["fixed"] - a["broken"])
            for k in ("uas", "las"):
                self.assertEqual((a[k+"_tokens"], a["tree_"+k]), (s[k+"_n"], s[k+"_hits"]))
        he = paired["he"]
        self.assertEqual(max(he["dev"], key=lambda r: r["f1"])["threshold"], he["threshold"])
        self.assertEqual(integrated["he"]["ner_f1"], he["calibrated"]["f1"])
