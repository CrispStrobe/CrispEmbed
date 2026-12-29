import unittest

from hebrew_expanded_source import expanded_tag


class ExpandedTagTest(unittest.TestCase):
    def test_existing_labels_and_ambiguous_stems(self):
        for morphs, text, label in [
            (["C", "Tn", "Vqp3ms"], "ולאידע", "VERB"),
            (["C", "R", "Np"], "ולמשה", "PROPN"),
            (["R", "Td", "Ncmpa"], "בשמים", "NOUN"),
            (["Ncmsa", "Vqp3ms"], "אישאמר", None),
        ]:
            with self.subTest(morphs=morphs):
                self.assertEqual(expanded_tag(morphs, text), label)

    def test_additional_supported_morphology(self):
        cases = [
            (["Vqrmsa"], "שמר", "VERB"),
            (["C", "To"], "ואת", "PART"),
            (["Tn"], "לא", "PART"),
            (["Tr"], "אשר", "SCONJ"),
            (["C", "Td"], "וה", "DET"),
            (["C"], "או", "CCONJ"),
            (["C"], "אשר", None),
            (["C", "R", "Sp3ms"], "ולו", "ADP"),
            (["Tj"], "אהה", None),
            (["Tm"], "הנה", None),
            (["C", "S"], "וה", None),
            (["Agmpa"], "מצרים", "ADJ"),
            (["Ngmsa"], "עברי", "NOUN"),
        ]
        for morphs, text, label in cases:
            with self.subTest(morphs=morphs):
                self.assertEqual(expanded_tag(morphs, text), label)


if __name__ == "__main__":
    unittest.main()
