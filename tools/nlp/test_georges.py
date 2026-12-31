"""Small deterministic tests of the Georges-specific pipeline."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from georges import context, evaluate, load_predictor, records, rank
from georges_align import compare, compatible


class GeorgesTest(unittest.TestCase):
    def test_fragment_requires_label_and_conjugation(self):
        entry = dict(lemma="laudo", pos="VERB", grammar="avi, atum, are")
        self.assertIsNone(context(entry, "militem", "candidate"))
        self.assertEqual(
            context(entry, "militem", "fragment"), ("", "laudat", "militem")
        )
        self.assertIsNone(context(entry, "laudat et laudat", "explicit"))
        self.assertIsNone(context(entry, "alci", "fragment"))
        self.assertEqual(
            context(entry, "militem laudavit", "explicit", {"laudauit"})[1], "laudavit"
        )

    def test_checked_only_and_ambiguous_duplicates(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "data.jsonl"
            s = dict(
                id="a",
                citations=["laudat me", "laudat nos"],
                definition="loben",
                reviewed=True,
            )
            a = dict(
                lemma="laudo",
                pos="VERB",
                grammar="avi, atum, are",
                source="https://www.e-rara.ch/i3f/v20/28180910/canvas/28180943",
                senses=[
                    s,
                    dict(s, id="b", citations=["laudat mē"]),
                    dict(s, id="c", citations=["laudat vos"], reviewed=False),
                ],
            )
            p.write_text(json.dumps(a))
            self.assertEqual([r["id"] for r in records(p)], ["a"])
            self.assertEqual([r["id"] for r in records(p, True)], ["a", "c"])

    def test_rank_requires_independent_support(self):
        rows = [
            dict(id=k, group=str(i), lemma="a", pos="NOUN")
            for i, k in enumerate("aaabb")
        ]
        vs = np.array([[1.0, 0.0]] * 3 + [[0.0, 1.0]] * 2)
        self.assertEqual(evaluate(rows, vs)["suggested_correct"], 3)
        self.assertFalse(rank(rows, vs, [0, 3, 4], vs[0])[2])
        self.assertIsNone(rank(rows, vs, [3, 4], vs[0]))

    def test_source_and_byte_identity(self):
        rows = [
            dict(id=k, lemma="lux", pos="NOUN", url="ETH", reviewed=True, definition=k)
            for k in "aabb"
        ]
        vs = np.eye(2)[[0, 0, 1, 1]]
        t = dict(text="lux", lemma="lux", pos="NOUN", start=2, end=5)
        with (
            patch("georges.load", return_value=(rows, vs)),
            patch("georges.encode", return_value=vs[:1]),
        ):
            predict = load_predictor(None, None)

            def run(**changes):
                return predict(dict(text="«lux venit»", tokens=[dict(t, **changes)]))

            self.assertEqual(run()["source"], "georges-1843")
            self.assertEqual(run()["results"][0]["alternatives"][0]["id"], "b")
            self.assertFalse(run(pos="PROPN")["results"])
            with self.assertRaises(ValueError):
                run(start=1)

    def test_alignment_is_not_label_transfer(self):
        a = dict(
            id="g",
            pos="VERB",
            grammar="avi, atum, are",
            definition="de",
            citations=["militem laudat"],
        )
        b = dict(
            id="l",
            pos="VERB",
            parts=["aui", "atum"],
            inflection="1",
            definition="en",
            citations=["mīlitem laudat."],
        )
        self.assertTrue(compatible(a, b))
        self.assertFalse(compatible(a, dict(b, pos="PROPN")))
        self.assertFalse(compatible(a, dict(b, inflection="3")))
        result = compare(
            a, [b], {"de": np.array([1.0, 0.0]), "en": np.array([0.0, 1.0])}
        )[0]
        self.assertEqual((result["shared_count"], result["status"]), (1, "candidate"))


if __name__ == "__main__":
    unittest.main()
