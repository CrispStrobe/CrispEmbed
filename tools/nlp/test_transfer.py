"""Small regression cases for the additional test sets and Greek controls."""
from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from audit_transfer import score, with_entity_hint
from component_boundaries import measurements, score as spans
from eval_spans import Sentence
from greek_budget import edition_batches, project, remove_punctuation
from prepare_ud import MANIFEST, prepare
from report_refinement import read
from train_pos import batch_stream
from transfer_pos import SOURCES, inputs, normalize, overlaps, summarize


class TestTransfer(unittest.TestCase):
    def test_isolate_transfer_inventory(self):
        extra = read(SOURCES)
        self.assertEqual(len(extra), 8)
        self.assertFalse(extra.keys() & read(MANIFEST).keys())
        for name, row in extra.items():
            self.assertEqual(set(row["splits"]), {"test"})
            self.assertRegex(row["revision"], r"^[0-9a-f]{40}$")
            self.assertEqual(list(row["splits"]["test"]), [name + "-ud-test.conllu"])
            with self.assertRaisesRegex(ValueError, "unknown source"):
                prepare("train", name, Path("."))
        with self.assertRaisesRegex(ValueError, "only pinned tests"):
            inputs({"splits": {"train": {}}}, Path("."))

    def test_screen_only_training_rows(self):
        self.assertEqual(normalize("λΌΓΟΣ"), normalize("λογος"))
        self.assertEqual(normalize("الْكِتَابُ"), normalize("الكتاب"))
        examples = ["one two three four five", "zero one two three four five .",
                    "two three four five", "short row", "held out"]
        rows = [json.dumps([split, "test-source", text.split()]) for split, text in
                [("train", examples[0]), ("train", examples[3]), ("dev", examples[4])]]
        result = overlaps([s.split() for s in examples], rows)
        self.assertEqual(result["sentence"], {0, 3})
        self.assertEqual(result["phrase"], {0, 1})

    def test_original_inventory_excludes_interjections(self):
        s = Sentence(["a", "!", "b", "c"], ["NOUN", "PUNCT", "INTJ", None], None, None, None)
        result = summarize([s], [["VERB", "PUNCT", "INTJ", "X"]], set())
        self.assertEqual((result["tokens"], result["correct"]), (2, 1))
        self.assertEqual(result["nonpunct_pos"], 0)
        self.assertIsNone(summarize([s], [[]], {0})["pos"])

    def test_name_hint_is_prediction_only(self):
        a, b = with_entity_hint(["X/obj/PER/0 NOUN/obj/O/0 VERB/root/ORG/0 NOUN/obj/LOC/0"])
        self.assertEqual(a[0], ["X", "NOUN", "VERB", "NOUN"])
        self.assertEqual(b[0], ["PROPN", "NOUN", "VERB", "PROPN"])
        with self.assertRaises(ValueError):
            with_entity_hint(["NOUN/obj/BAD/0"])

    def test_lexical_coverage(self):
        rows = [(["F", "x", "y", "."], [("X", False), ("NOUN", False),
                 ("NOUN", True), ("PUNCT", False)], [])]
        result = score(rows, [["NOUN", "NOUN", "VERB", "PUNCT"]], {"NOUN", "PUNCT"}, {"f"})
        self.assertEqual(result["missing"], {"X": 1})
        for key in ("known", "unknown", "multi"):
            self.assertEqual(result["counts"][key], 1)
        self.assertEqual(result["counts"]["unknown_correct"], 1)

    def test_masked_span_and_wrong_label(self):
        result = measurements(spans({(0, 2, "X")}, [(2, 6)],
                                    {(0, 2, "NOUN"), (2, 4, "ADP"), (4, 6, "X")}))
        self.assertEqual(result["ignored"], 2)
        self.assertEqual(result["boundary_f1"], 1)
        self.assertEqual(result["joint_f1"], 0)


class TestBudget(unittest.TestCase):
    def test_do_not_discard_tail(self):
        with patch("train_pos.random.shuffle") as shuffle:
            stream = batch_stream([0, 1, 2])
            self.assertEqual(list(islice(stream, 4)), [0, 1, 2, 0])
            self.assertEqual(list(islice(stream, 2)), [1, 2])
            self.assertEqual(shuffle.call_count, 2)
        with self.assertRaises(ValueError):
            next(batch_stream([]))

    def test_remove_punctuation_keeps_alignment(self):
        row = ([".", "a", "b"], ["PUNCT", "ADJ", "NOUN"])
        self.assertEqual(remove_punctuation(row), (["a", "b"], ["ADJ", "NOUN"]))
        punct = (["."], ["PUNCT"])
        self.assertEqual(remove_punctuation(punct), punct)
        with patch("greek_budget.batches", return_value=["alternative"]) as factory:
            options = edition_batches([("original", [1, 2])], [punct, row], {}, 0)
            self.assertEqual(factory.call_args.args[0], [remove_punctuation(row), punct])
            self.assertEqual(options[0](), ("original", [1, 2]))

    def test_heldout_cannot_disappear(self):
        with TemporaryDirectory() as d:
            raw, full, out = [Path(d, key) for key in ("raw", "full", "out")]
            raw.write_text('["train","a",["x"],null]\n')
            full.write_text(raw.read_text() + '["dev","a",["y"],null]\n')
            with self.assertRaisesRegex(ValueError, "holdout"):
                project(raw, full, out)


class CheckComponents(unittest.TestCase):
    def test_require_exact_cover_and_unchanged_decisions(self):
        from check_component_spans import compare
        surface = {(2, 8, "NOUN")}
        self.assertEqual(compare(surface, surface), (1, 0))
        self.assertEqual(compare(surface, {(2, 4, "ADP"), (4, 8, "NOUN")}), (0, 1))
        for bad in ({(2, 8, "VERB")}, {(2, 4, "ADP")}, {(2, 9, "NOUN")}, {(0, 8, "NOUN")}):
            with self.assertRaises(ValueError):
                compare(surface, bad)
