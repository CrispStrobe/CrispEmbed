import unittest
import numpy as np
from georges_rerank import (
    calibrate,
    episodes,
    features,
    fit,
    metrics,
    partition,
    probabilities,
)


def rows_for(lemma):
    return [
        dict(
            lemma=lemma,
            pos="VERB",
            id=label,
            ctx=("", lemma, group),
            group=group,
            reviewed=False,
        )
        for label, group in (("A", "one"), ("A", "two"), ("B", "three"), ("B", "four"))
    ]


class RerankTests(unittest.TestCase):
    def test_group_and_lemma_exclusions(self):
        rows = rows_for("amo")
        self.assertEqual(partition("uolo"), partition("Volō"))

        def items(blocked=set(), excluded=set()):
            vectors = np.eye(len(rows))
            return list(episodes(rows, vectors, vectors, blocked, excluded))

        self.assertEqual(len(items()), 4)
        self.assertFalse(items({"amo"}))
        self.assertEqual(len(items(excluded={"one"})), 2)
        rows[0]["group"] = "two"
        self.assertEqual(len(items()), 2)
        rival = next(
            w
            for w in ["lego", "creo", "uolo", "audio"]
            if partition(w) != partition("amo")
        )
        rows.extend(rows_for(rival))
        self.assertFalse(items())

    def test_keep_gold_and_competitor(self):
        rows = rows_for("amo")
        v = np.eye(4)

        def case(ids):
            return features(rows, ids, rows[0]["ctx"], "A", v, v, v[0], v[0])

        self.assertIsNone(case([1]))
        self.assertIsNone(case([2, 3]))
        x, y = case([2, 3, 1])
        self.assertEqual(y, 1)
        self.assertAlmostEqual(x[0, 0], np.log(2))
        self.assertEqual(x[y, 5], 1)

    def test_pairwise_fit_and_calibration_preserve_ranking(self):
        x = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        train = [(x, 2), (x[::-1], 0)]
        coeff = fit(train)
        self.assertGreater(coeff[0], 0)
        t = calibrate([(x, 0), (x, 2)], coeff)
        self.assertGreater(t, 1)
        self.assertAlmostEqual(probabilities(x, coeff / t).sum(), 1)
        self.assertEqual(metrics(train, coeff / t)["first"], 2)
        self.assertEqual(metrics(train, coeff / t)["accepted"], 0)
        self.assertEqual(metrics([(x, 0)], np.array([10.0, 0.0]))["errors"], 1)
