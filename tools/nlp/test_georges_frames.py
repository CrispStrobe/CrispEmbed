"""Morphological safeguards are independent of dictionary IDs and lemmas."""

import unittest
from georges import agreement_map, nearby_objects, supported_frame


class ObjectEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.forms = {
            "salutat": "thirdsingular",
            "salutamus": "firstplural",
            "salutant": "thirdplural",
        }
        self.metadata = dict(
            personal_acc={
                "nos": "firstplural",
                "te": "secondsingular",
                "me": "firstsingular",
            },
            prepositions=["de"],
            intervening=["enim"],
            personal_nouns=["puellam"],
            finite_active={"saluto": self.forms},
        )
        self.rows = []
        self.examples("a", ["pacem", "terram", "mare"])
        self.examples("b", ["nos", "te"])
        self.rows[0].update(self.metadata)

    def examples(self, key, words):
        for word in words:
            self.rows.append(
                dict(
                    id=key,
                    lemma="saluto",
                    pos="VERB",
                    reviewed=True,
                    ctx=("", "salutat", word),
                )
            )

    def allowed(self, right, ids=None):
        return supported_frame(
            self.rows,
            range(len(self.rows)) if ids is None else ids,
            self.rows[0],
            ("", "salutat", right),
        )

    def test_avoid_subjects_prepositions_and_other_clauses(self):
        def objects(left, word, right):
            return nearby_objects((left, word, right), self.metadata, self.forms)

        self.assertEqual(objects("nos", "salutamus", ""), set())
        self.assertEqual(objects("de me", "salutat", ""), set())
        self.assertEqual(objects("me,", "salutat", ", te"), set())
        self.assertEqual(objects("te", "salutare", ""), set())
        self.assertEqual(objects("", "salutant", "nos."), {"nos"})
        self.assertEqual(objects("", "salutat", "enim puellam."), {"puellam"})
        self.assertEqual(agreement_map({"one": {"a", "b"}, "two": {"a"}}), {"b": "one"})

    def test_require_contrast_with_checked_senses(self):
        self.assertFalse(self.allowed("nos"))
        self.assertTrue(self.allowed("me"))
        self.assertTrue(self.allowed("nos", range(4)))
        self.assertTrue(self.allowed("nos", [0, 1, 3, 4]))
        self.assertTrue(self.allowed("puellam"))
        self.examples("c", ["te"])
        self.assertFalse(self.allowed("puellam"))
        self.rows[4]["reviewed"] = False
        self.assertTrue(self.allowed("nos"))
        del self.rows[0]["personal_acc"]
        self.assertTrue(self.allowed("puellam"))

    def test_shared_pronoun_needs_another_anchor(self):
        self.rows[1]["ctx"] = ("forte", "salutant", "te")
        self.examples("c", ["te"])
        self.assertFalse(self.allowed("te"))
        self.assertTrue(self.allowed("te forte"))
        self.assertFalse(self.allowed("te. Forte"))
        self.rows[1]["ctx"] = ("forte", "salutat", "te")
        self.assertTrue(self.allowed("te"))

    def test_unseen_pronoun_needs_contrast_across_senses(self):
        self.rows[1]["ctx"] = ("forte", "salutant", "te")
        self.assertTrue(self.allowed("me"))
        self.examples("c", ["nos"])
        self.assertFalse(self.allowed("me"))
        self.assertTrue(self.allowed("me forte"))
        self.assertTrue(self.allowed("te"))
        self.rows[-1]["reviewed"] = False
        self.assertTrue(self.allowed("me"))
