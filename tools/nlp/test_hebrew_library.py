"""Regression cases for held-out words, book separation and vocabulary growth."""

import unittest

import torch

from hebrew_library_fit import extend, surfaces
from hebrew_library_source import BOOKS, UNUSED, screen
from train_pos import Model, SPECIAL


class LibraryTest(unittest.TestCase):
    def test_phrase_and_complete_overlap(self):
        def row(text):
            return ("verse", text.split(), [], [])

        parts = {book: [] for book in BOOKS.values()}
        parts["amos"] = [row("א ב ג ד ה ו")]
        parts["train"] = [row("א ב ג ד ה ז"), row("ז ח ט"), row("י כ ל"),
                          row("י כ ל"), row("וַ ז ח ט")]
        self.assertEqual(list(screen(parts, [["ז", "ח", "ט"]])),
                         [row("י כ ל"), row("וַ ז ח ט")])
        self.assertTrue(UNUSED.isdisjoint(BOOKS))

    def test_projection_follows_splitter(self):
        data = [(["והמלך", "בא"], ["NOUN", "VERB"])]
        rows = surfaces(data, lambda _: (["ו", "ה", "מלך", "בא"], [2, 3]))
        self.assertEqual(rows[0][1], [None, None, "NOUN", "VERB"])

    def test_new_words_start_from_bare_word_and_parent_is_unchanged(self):
        vocab = dict(word=SPECIAL + ["מלך"], char=SPECIAL + list("מלך"),
                     upos=SPECIAL + ["NOUN"])
        parent = Model(vocab)
        rows = [(["מֶלֶךְ"] * 3 + ["מַלְכָּה"], ["NOUN"] * 4)]
        new, student = extend(vocab, parent, rows)
        self.assertEqual(new["word"], vocab["word"] + ["מֶלֶךְ"])
        self.assertIn("ֶ", new["char"])
        self.assertNotIn("ֶ", vocab["char"])
        self.assertTrue(torch.equal(student.word.weight[-1], parent.word.weight[-1]))
        self.assertTrue(torch.equal(student.char.weight[:len(vocab["char"])], parent.char.weight))


if __name__ == "__main__":
    unittest.main()
