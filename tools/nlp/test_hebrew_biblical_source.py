"""Check the restricted Hebrew stem projection and spelling variants."""

import unittest
import xml.etree.ElementTree as ET

from hebrew_biblical_source import verses, word_tag


class BiblicalStemTest(unittest.TestCase):
    def test_mask_ambiguous_stems_and_participles(self):
        self.assertEqual(word_tag(["C", "Td", "Ncmsa", "Sp3ms"]), "NOUN")
        self.assertEqual(word_tag(["R"]), "ADP")
        self.assertEqual(word_tag(["R", "Npm"]), "PROPN")
        self.assertIsNone(word_tag(["Vqrmsa"]))
        self.assertIsNone(word_tag(["Ncmsa", "Ncmsa"]))

    def test_verse_forms_keep_orthographic_clitics(self):
        root = ET.fromstring("""
        <chapter>
          <w xml:id="o00001" unicode="וְ" ref="GEN 1:9!1" morph="C" lang="H"/>
          <w xml:id="o00002" unicode="הָ֔ם" ref="GEN 1:9!1" morph="Ncmsa" lang="H"/>
          <w xml:id="o00003" unicode="בֹא" ref="GEN 1:9!2" morph="Vqp3ms" lang="H"/>
          <w xml:id="o00004" unicode="אֶל־" ref="GEN 1:9!3" morph="R" lang="H"/>
        </chapter>
        """)
        (ref, bare, pointed, tags), = verses(root)
        self.assertEqual(ref, "GEN 1:9")
        self.assertEqual(bare, ["והם", "בא", "אל"])
        self.assertEqual(pointed, ["וְהָם", "בֹא", "אֶל"])
        self.assertEqual(tags, ["NOUN", "VERB", "ADP"])
