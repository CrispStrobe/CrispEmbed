import unittest
from unittest.mock import patch

from georges_dependencies import annotated, contexts, held_out, most_cited


def sentence():
    return {
        str(i): [str(i), word, "_", pos, "_", "_", str(head)]
        for i, (word, pos, head) in enumerate(
            [
                ("Filium", "NOUN", 5),
                ("quem", "PRON", 3),
                ("video", "VERB", 5),
                (",", "PUNCT", 5),
                ("amat", "VERB", 7),
                ("pater", "NOUN", 5),
                ("dixit", "VERB", 0),
            ],
            1,
        )
    }


class DependencyTests(unittest.TestCase):
    def test_context_free_baseline_uses_only_selected_entries(self):
        rows = [{"id": x} for x in ("a", "b", "b", "a")]
        self.assertEqual(most_cited(rows, [0, 1, 2], "amat"), "b")
        self.assertEqual(most_cited(rows, [0, 1], "amat"), "a")
        self.assertIsNone(most_cited(rows, [], "amat"))

    def test_subtree_and_length_control(self):
        tokens = sentence()
        tokens["3"][6] = "7"
        self.assertEqual(
            contexts(tokens, "5"),
            (
                ("Filium quem video", "amat", "pater dixit"),
                ("video", "amat", "pater"),
                ("Filium", "amat", "pater"),
            ),
        )
        self.assertIsNone(contexts(tokens, "7"))
        self.assertIsNone(contexts(tokens, "3"))

    def test_prior_reference_filter_uses_corpus_and_whole_id(self):
        cases = [("proiel:12:8",), ("proiel:123:9",), ("ittb:12:8",)]
        self.assertEqual(held_out(cases, ["12\tamabis"]), cases[1:])

    @patch("georges_dependencies.sample")
    def test_manifest_binds_reference_occurrence_and_sense(self, sample):
        sample.return_value = [("ittb:test-s1:2", "amo", [("a", "amat", "b")])]
        rows = [dict(lemma="amo", pos="VERB", id="entry.tl1")]
        label = "ittb:test-s1:2\tamo\tamat\t"
        self.assertEqual(list(annotated(None, rows, [label + "ambiguous"])), [])
        self.assertEqual(list(annotated(None, rows, [label + "1"]))[0][3], "entry.tl1")
        for labels in (
            [],
            [label + "2"],
            [label.replace("amat", "amas") + "1"],
            [label.replace(":2", ":3") + "1"],
        ):
            with self.assertRaises(ValueError):
                list(annotated(None, rows, labels))
