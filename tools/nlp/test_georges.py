"""Small deterministic tests of the Georges-specific pipeline."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from georges import (
    compatible_ids,
    context,
    evaluate,
    load_predictor,
    model_examples,
    rank,
    records,
    supported_frame,
)
from georges_align import compare, compatible
from georges_eval import cases, compare as compare_authored
from georges_review import queue


class GeorgesTest(unittest.TestCase):
    def test_authored_frames_preserve_clause_boundaries(self):
        row = dict(id="x.tl1", lemma="saluto", pos="VERB", group="other")
        with TemporaryDirectory() as d:
            path = Path(d) / "sample.tsv"
            path.write_text("saluto\tVERB\t1\tsalutat\tMe salutat, forte.\n")
            data = list(cases(path, [row]))
        with (
            patch("georges_eval.rank", return_value=([row], 1, True)),
            patch("georges_eval.supported_frame", return_value=False) as frame,
        ):
            results = compare_authored([row], None, data, [None])
        frame.assert_called_once_with(
            [row],
            [0],
            row,
            ("me", "salutat", "forte"),
            original=("Me ", "salutat", ", forte."),
        )
        self.assertEqual(results["forms"]["total"]["abstained"], 1)

    def test_paradigms_follow_articles_not_surface_spelling(self):
        with TemporaryDirectory() as d:
            data = Path(d) / "data.jsonl"
            forms = Path(d) / "forms"

            def entry(grammar, word):
                return dict(
                    lemma="lego",
                    pos="VERB",
                    grammar=grammar,
                    source="page/1",
                    senses=[
                        dict(
                            id=word,
                            definition="test",
                            citations=[word + " aliquid bonum"],
                            reviewed=True,
                        )
                    ],
                )

            data.write_text(
                "\n".join(
                    json.dumps(a)
                    for a in [
                        entry("avi, atum, are", "legat"),
                        entry("lēgi, lectum, ĕre", "legit"),
                    ]
                )
            )
            forms.write_text(
                "\n".join(
                    json.dumps(["lego", "VERB", word, citation])
                    for word, citation in [
                        ("legō", "legere"),
                        ("legō", "legare"),
                        ("legit", "legere"),
                        ("legāvit", "legare"),
                    ]
                )
            )
            rows = records(data, forms_path=forms)
            self.assertEqual(compatible_ids(rows, [0, 1], "legit"), [1])
            self.assertEqual(compatible_ids(rows, [0, 1], "legavit"), [0])
            self.assertEqual(compatible_ids(rows, [0, 1], "lego"), [0, 1])
            self.assertEqual(compatible_ids(rows, [0, 1], "unknown"), [0, 1])
            self.assertEqual(compatible_ids(records(data), [0, 1], "legit"), [0, 1])

    def test_construction_guard_uses_only_training_rows(self):
        rows = [
            dict(id="sense", pos="VERB", ctx=(w, "amat", ""))
            for w in ["sedere", "ire", "legere", "pacem"]
        ]
        rows[0]["infinitives"] = ["sedere", "ire", "legere"]
        self.assertFalse(supported_frame(rows, [0, 1, 2], rows[0], rows[3]["ctx"]))
        self.assertTrue(supported_frame(rows, [0, 1, 2], rows[0], ("", "amat", "ire")))
        self.assertTrue(supported_frame(rows, [0, 1, 2, 3], rows[0], rows[3]["ctx"]))

    def test_reject_reused_quotation(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "data.tsv"
            p.write_text("lux\tNOUN\t1-2.1\tLux\tLux venit!")
            with self.assertRaisesRegex(ValueError, "Overlapping"):
                list(cases(p, [dict(lemma="lux", pos="NOUN", group="luxuenit")]))

    def test_review_only_for_new_independently_supported_pairs(self):
        def row(sense, word):
            return dict(
                id=sense,
                lemma="demo",
                pos="VERB",
                group=word,
                reviewed=False,
                definition="test",
                ctx=[word, "demo", ""],
                url="source",
            )

        original = [row("a", "i"), row("a", "ii"), row("b", "iii")]
        self.assertFalse(list(queue(original, original + [row("b", "iii")])))
        expanded = original + [row("b", "iv")]
        (candidate,) = queue(original, expanded)
        self.assertEqual(candidate["status"], "needs_scan_review")
        self.assertEqual(len(candidate["senses"]), 2)
        self.assertFalse(list(queue(expanded, expanded)))
        self.assertFalse(list(queue([], [dict(r, reviewed=True) for r in expanded])))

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

    def test_singleton_can_veto_but_cannot_hide_a_stronger_pair(self):
        rows = [dict(id=k) for k in "saabbba"]

        def score(values, **kw):
            vectors = np.array(values)[:, None]
            return rank(rows, vectors, list(range(len(rows))), np.ones(1), **kw)

        # One weak outlier reduces A's mean below the singleton S.
        values = [0.80, 0.95, 0.90, 0.70, 0.65, 0.60, 0.25]
        prior, _, ok = score(values, citation_mean=True)
        self.assertEqual(prior[0]["id"], "s")
        self.assertFalse(ok)
        order, gap, ok = score(values)
        self.assertEqual([x["id"] for x in order], ["a", "s", "b"])
        self.assertTrue(ok)
        self.assertAlmostEqual(gap, 0.90 - (0.70 + 0.65) / 2)
        # A tie with the second citation also vetoes the suggestion.
        self.assertFalse(score([0.90, *values[1:]])[2])
        # The strongest pair and the supported mean disagree.
        self.assertFalse(score([0.80, 0.95, 0.90, 0.72, 0.72, 0.72, 0.05])[2])
        # One unusually strong example cannot supply the entire margin.
        self.assertLess(score([0.80, 0.99, 0.81, 0.795, 0.795, 0.45, 0.30])[1], 0.035)

    def test_supported_leader_and_insufficient_comparison_pool_keep_old_result(self):
        for labels in ("aabbs", "saa", "sab"):
            rows = [dict(id=k) for k in labels]
            args = (
                rows,
                np.linspace(0.9, 0.2, len(rows))[:, None],
                list(range(len(rows))),
                np.ones(1),
            )
            self.assertEqual(rank(*args), rank(*args, citation_mean=True))

    def test_support_uses_only_distinct_compatible_reviewed_inputs(self):
        rows = [
            dict(id="a", reviewed=True, ctx=[x, "lux", ""])
            for x in ("nova", "noua", "clara", "alba", "magna", "vera")
        ]
        rows[3]["reviewed"] = False
        rows[4]["id"] = "b"
        vectors = np.array([[0.4], [0.7], [0.6], [0.9], [0.95], [1.0]])

        def examples(ids):
            return model_examples(rows, vectors, ids, np.ones(1), rows[0])

        self.assertEqual(
            examples([0, 1, 2, 3, 4]),
            [
                dict(id="a", text="noua lux", cosine=0.7),
                dict(id="a", text="clara lux", cosine=0.6),
            ],
        )
        self.assertEqual(examples([0, 1, 3, 4]), [])
        rows[0]["reviewed"] = False
        self.assertEqual(examples([0, 1, 2]), [])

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
            self.assertNotIn("rankings", run())
            report = load_predictor(None, None, diagnostics=True)(
                dict(text="«lux venit»", tokens=[t])
            )
            self.assertEqual(report["results"], run()["results"])
            self.assertEqual(report["rankings"][0]["ids"], ["a", "b"])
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
