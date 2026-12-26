"""Recompute the nine native Fraktur comparisons without model downloads."""
import hashlib
import json
from pathlib import Path
import sys
import unicodedata
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from compare_tesseract_fraktur import distance
from historical_ocr import reading

DATA = ROOT / 'tests/results/lector/lector-4b-v2'
TARGETS = {
    "1820_84_0220": "17b0b466b0afe62db633f1207afc3f859bfe3cae37d2ffc1ea158695395819ca",
    "1829_73_0295": "b52d1af108cd7861620e28dbfed7657bc5520d900405c4e9110b0c9890078308",
    "1841_81_0181": "1d67273dff0b19d4ba8b99d406c746480e4adab8ccca9cb47c7da9e9ea30a618"
}


class Fraktur(unittest.TestCase):
    def test_review(self):
        text = "Die Weiſheit.\r\n\nIn ſæcula.\n"
        self.assertFalse(reading("lector-4b-v2", text, "eos", None, 2)["review"])
        self.assertTrue(reading("lector-4b-v2", text, "eos", None, 1)["review"])
        self.assertTrue(reading("lector-4b-v2", text, "token_limit", None, 2)["review"])
        repeat = "a b c d e f\na b c d e f"
        self.assertTrue(reading("lector-2b-v1", repeat, "eos", None)["review"])
        self.assertFalse(reading("tess", repeat, "line", None)["review"])

    def test_native_results(self):
        report = json.loads((DATA / 'fraktur.json').read_text())
        audit = json.loads((DATA / 'portable.json').read_text())
        self.assertEqual(report['revision'], audit['hub_revision'])
        self.assertEqual(report['source'], '4481981456350ae9ae93bc3eb3740ce9024a4178')
        self.assertEqual(report['commit'], 'b43360346071927c0bf3024ea1edc9651dc7924c')
        expected = {(name, label) for name in TARGETS for label in ('q8_0', 'q4_k', 'attention-q8')}
        self.assertCountEqual([(r['name'], r['label']) for r in report['rows']], expected)
        for row in report['rows']:
            with self.subTest(scan=row['name'], recipe=row['label']):
                self.assertEqual(row['sha256'], audit['recipes'][row['label']]['sha256'])
                self.assertEqual(row['stop'], 'eos')
                self.assertTrue(row['raw'].strip())
                checked = reading("lector-4b-v2", row["raw"], row["stop"], None, 5)
                self.assertTrue(checked["review"])
                self.assertEqual(checked["observed_lines"], 1)
                self.assertEqual(checked["raw"], row["raw"])
                self.assertEqual(checked["repeated_passage"], row["name"].startswith("1829"))
                self.assertEqual(hashlib.sha256(row['target'].encode()).hexdigest(), TARGETS[row['name']])
                a, b = [unicodedata.normalize('NFC', row[k]) for k in ('target', 'raw')]
                self.assertEqual(row['chars'], len(a))
                self.assertEqual(row['edits'], distance(a, b))
                self.assertAlmostEqual(row['cer'], row['edits']/len(a))
                self.assertEqual(row['flat_edits'], distance(' '.join(a.split()), ' '.join(b.split())))
                self.assertEqual(row['long_s'], [s.count('ſ') for s in (a, b)])
                self.assertEqual(row['breaks'], [s.count('\n') for s in (a, b)])


if __name__ == '__main__':
    unittest.main()
