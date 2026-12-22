"""Tests of the ordering rule on drawn layouts. Needs no page data."""
import random
import unittest

import layouts
import rule
from evaluate import rows_order


class Rule(unittest.TestCase):
    def test_layouts(self):
        for seed in range(20):
            for name, case in layouts.cases(seed).items():
                with self.subTest(name=name, seed=seed):
                    boxes, truth = case["boxes"], list(range(len(case["boxes"])))
                    got = rule.order(boxes)
                    if case["expect"] == "columns":
                        self.assertEqual(got, truth)
                        self.assertNotEqual(rows_order(boxes), truth)
                    elif case["expect"] == "rows":
                        self.assertEqual(got, rows_order(boxes))
                        self.assertEqual(got, truth)
                    else:
                        self.assertNotEqual(got, truth)

    def test_input_order_scale_and_position_do_not_matter(self):
        for name, case in layouts.cases(1).items():
            boxes = case["boxes"]
            want = [boxes[i] for i in rule.order(boxes)]
            shuffled = random.Random(3).sample(boxes, len(boxes))
            self.assertEqual([shuffled[i] for i in rule.order(shuffled)], want, name)
            moved = [[4 * v + 64 for v in b] for b in boxes]
            self.assertEqual([moved[i] for i in rule.order(moved)], [[4 * v + 64 for v in b] for b in want], name)

    def test_ties_and_degenerate_boxes(self):
        self.assertEqual(rule.order([]), [])
        same = [[0, 0, 10, 10]] * 12
        self.assertEqual(rule.order(same), list(range(12)))
        self.assertEqual(rule.order([[5, 5, 5, 5]] * 9), list(range(9)))
        for seed in range(50):  # any input gives a permutation
            r = random.Random(seed)
            boxes = [[x, y, x + r.randint(0, 80), y + r.randint(0, 30)]
                     for x, y in ((r.randint(0, 400), r.randint(0, 400)) for _ in range(60))]
            self.assertEqual(sorted(rule.order(boxes)), list(range(60)))

    def test_rows_are_the_pipeline_rows(self):
        for case in layouts.cases(2).values():
            rows = rule.rows(case["boxes"], list(range(len(case["boxes"]))))
            self.assertEqual([i for row in rows for i in row], rows_order(case["boxes"]))


if __name__ == "__main__":
    unittest.main()
