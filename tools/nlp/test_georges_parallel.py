import unittest
from unittest.mock import patch
import numpy as np
from georges_parallel import labels, paired, score


class ParallelTests(unittest.TestCase):
    def test_require_both_edition_links(self):
        item = dict(ref="PSA.139.12", text="Nacht")
        self.assertTrue(paired(dict(luther=item, elberfelder=item)))
        self.assertFalse(paired(dict(luther=item, elberfelder=None)))
        for bad in (
            dict(luther=item),
            dict(luther=item, elberfelder=dict(ref="?", text="foo")),
            dict(luther=item, elberfelder=dict(ref="GEN.1.1", text="  ")),
        ):
            with self.assertRaises(ValueError):
                paired(bad)

    def test_distinct_verse_sets(self):
        main, trial = list(labels()), list(labels(True))
        self.assertEqual((len(main), len(trial)), (88, 22))
        self.assertEqual(len({line.split("\t")[0] for line in main + trial}), 110)
        self.assertFalse(
            {line.split("\t")[2] for line in main}
            & {line.split("\t")[2] for line in trial}
        )

    @patch("georges_parallel.rank", return_value=([{"id": "a"}], 0, False))
    def test_control_uses_other_verses_of_same_lemma_and_skips_singletons(self, _rank):
        rows = [dict(id="a"), dict(id="b")]
        cases = [
            (str(i), key, (), [0, 1], gold)
            for i, (key, gold) in enumerate([("amo", "a"), ("amo", "b"), ("lego", "b")])
        ]
        a, b = np.eye(2)
        result = score(
            cases,
            rows,
            None,
            [None] * 3,
            dict(a=a, b=b),
            np.array([[a, a], [b, b], [a, b]]),
        )
        total = result["total"]
        self.assertEqual(total["control_size"], 2)
        self.assertEqual(total["aligned_control_correct"], 2)
        self.assertEqual(result["other_verse_expected_correct"], 0)
        self.assertEqual(total["agree"], 2)
        self.assertEqual(total["unanimous"], 1)
