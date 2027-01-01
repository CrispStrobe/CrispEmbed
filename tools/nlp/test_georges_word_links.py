import unittest
from georges_word_links import extract


class WordLinkTest(unittest.TestCase):
    def setUp(self):
        self.item = {
            "ref": "GEN.1.1",
            "span": dict(
                source=2,
                word="creavit",
                start=2,
                end=3,
                tokens=["Am", "Anfang", "schuf", "Gott"],
                scores=[0.8],
            ),
        }

    def test_phrase_window_and_abstention(self):
        self.assertEqual(
            extract(self.item, "creavit", "GEN.1.1"),
            (["schuf"], ["Anfang", "schuf", "Gott"]),
        )
        self.assertIsNone(extract(None, "creavit"))
        self.assertIsNone(extract(dict(ref="GEN.1.1", span=None), "creavit"))

    def test_refuse_shifted_occurrences_and_bad_scores(self):
        for field, value in [
            ("word", "fecit"),
            ("start", -1),
            ("end", 5),
            ("scores", [float("nan")]),
            ("scores", []),
            ("scores", [0.1]),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                extract(
                    dict(self.item, span={**self.item["span"], field: value}), "creavit"
                )
        with self.assertRaises(ValueError):
            extract(self.item, "creavit", "GEN.1.2")
