"""Small deterministic tests without BERT downloads."""

import unittest
from unittest.mock import patch

import numpy as np
from latin_wsd import fold, index, predictor, score, target


class LatinSenseTest(unittest.TestCase):
    def test_exact_bytes(self):
        token = dict(text="in", start=6, end=8)
        self.assertEqual(target("«in, in.", token), ("«in, ", "in", "."))
        for text in ["«in, inde", "«in, ab", "«in, i"]:
            with self.assertRaises(ValueError):
                target(text, token)

    def test_grouped_split(self):
        rows = [
            ["in1", "I", "", "In", " urbe"],
            ["in1", "I", "", "in", " ūrbe."],
            ["in1", "II", "", "in", " urbem"],
        ]
        self.assertEqual(fold(rows[0]), fold(rows[1]))
        self.assertEqual(index(rows)["in1"], [0, 2])
        rows[1][1] = "II"
        self.assertEqual(index(rows)["in1"], [2])

    def test_abstain_and_select(self):
        rows = [
            ["in1", label, "", "in", suffix]
            for label, suffix in zip(["I"] * 3 + ["II"] * 3, "abcdef")
        ]
        vectors = np.array([[1.0, 0.0]] * 3 + [[0.0, 1.0]] * 3)
        query = predictor(None, rows, vectors)
        request = dict(
            text="in urbe", tokens=[dict(lemma="in", start=0, end=2, text="in")]
        )
        with patch("latin_wsd.encode", return_value=np.array([[0.0, 1.0]])):
            self.assertEqual(query(request)["results"][0]["section"], "II")
        with patch("latin_wsd.encode", return_value=np.array([[0.7, 0.7]])):
            self.assertEqual(query(request)["results"], [])
        self.assertEqual(score([], vectors[:1], vectors, []), [("", 0.0)])
        request["tokens"][0]["lemma"] = "unknown"
        self.assertEqual(query(request)["results"], [])


if __name__ == "__main__":
    unittest.main()
