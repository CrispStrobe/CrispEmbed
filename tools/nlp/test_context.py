"""Small CPU checks for training masks, evaluation denominators and alignment."""
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from context_pos import adjacent_loss
from report_context import audit, baseline, LANGUAGES
from tafsir_rows import parse


class TestContext(unittest.TestCase):
    def test_isolated_tokens(self):
        heads = [nn.Identity(), nn.Identity()]
        x = torch.zeros(2, 3, 2)
        y = torch.tensor([[0, -100, 1], [1, -100, 0]])
        self.assertEqual(adjacent_loss(x, y, heads).item(), 0.0)

    def test_direction_and_boundary(self):
        x = torch.tensor([[[1., 0.], [0., 1.], [1., 1.]]], requires_grad=True)
        y = torch.tensor([[1, 0, -100]])
        heads = [nn.Identity(), nn.Identity()]
        loss = adjacent_loss(x, y, heads)
        self.assertAlmostEqual(loss.item(), F.cross_entropy(x[:, 0], y[:, 1]).item())
        loss.backward()
        self.assertFalse(x.grad[0, 2].any())

    def test_published_results(self):
        for lang in LANGUAGES:
            values = audit(baseline(lang))
            n = values["tokens"]
            target = values["correct"] + values["gap_to_95"]
            self.assertGreaterEqual(100 * target, 95 * n)
            if values["gap_to_95"]:
                self.assertLess(100 * (target - 1), 95 * n)

    def test_order(self):
        self.assertEqual(parse("1. قُلْ [قول] فعل"), [("قُلْ", "قول", "فعل")])
        self.assertEqual(parse("1. قُلْ [قول] فعل • 3. هو ضمير"), [])
        self.assertEqual(parse("2. قُلْ [قول] فعل"), [])


if __name__ == "__main__":
    unittest.main()
