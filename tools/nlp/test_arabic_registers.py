"""Small, corpus-free checks for Arabic POS and entity alignment and calibration."""

from itertools import product
import unittest

import numpy as np
import torch

from arabic_entities import MASK, TARGETS, align, collect
from arabic_entity_margin import rows
from arabic_registers import entity_loss, project_targets, schedule
from calibrate_arabic_entities import GRID, fit, groups, metrics, paired, predict
from report_arabic_registers import confusions


class Alignment(unittest.TestCase):
    def test_offsets_nested_and_partial_mentions(self):
        text = "في دار مصر. وبيروت"
        labels = [[3, 10, "ORG"], [7, 10, "GPE"], [13, 18, "LOC"]]
        first, second = list(align(text, labels))
        self.assertEqual(first[0], ("في", "دار", "مصر", "."))
        self.assertEqual(first[1], [0, TARGETS.index("ORG"), TARGETS.index("GPE"), 0])
        self.assertEqual(second[1], [MASK])
        # Preserve the older entity head's longest-overlap scoring convention.
        legacy = list(rows({"text": text, "label": labels}))
        self.assertEqual(legacy[0][1], [0, 3, 3, 0])
        self.assertEqual(legacy[1][1], [2])

    def test_annotation_conflict_and_subset(self):
        examples = [{"text": "عمر جاء", "label": [[0, 3, tag]]} for tag in ("PER", "ORG")]
        examples.append({"text": "نص آخر", "label": []})
        key = ("عمر", "جاء")
        self.assertEqual(collect(examples, {key}), {key: [MASK, 0]})
        with self.assertRaisesRegex(ValueError, "offsets"):
            list(align("مصر", [[0, 4, "GPE"]]))

    def test_component_projection_and_gradient(self):
        labels = project_targets([["و", "بيروت"], ["مصر"]], [1, 0], [3, 2])
        self.assertEqual(labels, [MASK, 3, 2])
        logits = torch.zeros(1, 3, len(TARGETS), requires_grad=True)
        loss = entity_loss(logits, torch.tensor([labels]))
        loss.backward()
        self.assertFalse(logits.grad[0, 0].any())
        self.assertLess(float(logits.grad[0, 1, 3]), 0)
        self.assertEqual(float(entity_loss(logits.detach(), torch.full((1, 3), MASK))), 0)

    def test_budget_and_replay(self):
        book, news = list(range(4)), list(range(6))
        normal = list(schedule(book, news, False, 2, 42))
        boosted = list(schedule(book, news, True, 2, 42))
        self.assertEqual(normal, list(schedule(book, news, False, 2, 42)))
        for left, right in zip(normal, boosted, strict=True):
            self.assertEqual(len(left), len(right))
            self.assertEqual(sum(f for f, _ in left), 6)
            self.assertEqual(sum(f for f, _ in right), 9)

    def test_masked_error_labels(self):
        errors = confusions([[None, "X", "NOUN"]], [["X", "NOUN", "X"]])
        self.assertEqual(sum(errors.values()), 2)
        self.assertEqual(errors["X_to_NOUN"], 1)


class Margins(unittest.TestCase):
    def test_optimizer_matches_complete_grid(self):
        gold = np.array([0, 1, 0, 2, 2, 3, 0])
        best = np.array([1, 1, 1, 2, 2, 3, 3])
        x = np.array([True, True, False, False, True, False, True])
        margins = np.array([-1., -.25, .6, .75, .2, 1., -np.inf])
        limits = fit(gold, best, margins, groups("x", x, best))
        def score(t):
            return metrics(gold, predict("x", t, x, best, margins))["f1"]
        self.assertEqual(score(limits), max(map(score, product(GRID, repeat=2))))

    def test_order_ties_and_punctuation(self):
        names = np.array([1, 2, 3, 1, 2, 3])
        x = np.arange(6) > 2
        np.testing.assert_array_equal(groups("x_class", x, names), np.arange(6))
        values = np.array([0., .1, .2, -np.inf, -.5, .5])
        actual = predict("x", [0., -.5], x, names, values)
        self.assertEqual(actual.tolist(), [0, 2, 3, 0, 0, 3])

    def test_paired_unchanged(self):
        gold = np.array([0, 1, 1])
        result = paired(np.array([0, 0, 1]), gold, gold, gold, draws=15)
        self.assertEqual(result["changed"], 0)
        self.assertEqual(result["document_percentile_95"], [0., 0.])
