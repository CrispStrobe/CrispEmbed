"""Pure source, split, and score controls for the opt-in Arabic candidate."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import arabic_candidate as candidate


class TestArabicCandidate(unittest.TestCase):
    def test_partial_shadda_needs_a_vowel(self):
        data = dict(ref="1", text="رَدّ رَدَّ هٰ", grammatical_endings=[])
        partial = candidate.passage(data, True)
        self.assertEqual(partial.words[0][1], [1, -100])
        self.assertEqual(partial.words[1][1], [1, candidate.LABELS.index("َّ")])
        self.assertEqual(partial.words[2][1], [-100])
        self.assertEqual(candidate.passage(data, False).words[0][1], [1, candidate.LABELS.index("ّ")])
        with self.assertRaisesRegex(ValueError, "no supported reference mark"):
            candidate.passage(dict(data, grammatical_endings=[[0, 1]]), True)
        with self.assertRaisesRegex(ValueError, "no supported Arabic labels"):
            candidate.passage(dict(data, text="ردّ"), True)

    def test_partial_marks_and_punctuation_are_distinct(self):
        data = dict(ref="1", text="قَلَمٌ، كِتاب؟", grammatical_endings=[[0, 2]])
        partial = candidate.passage(data, True)
        full = candidate.passage(data, False)
        ids, labels, endings = next(candidate.encode([partial]))
        self.assertEqual(partial.text, "قلم، كتاب؟")
        self.assertEqual(ids[3], candidate.CANDIDATE_IDS["،"])
        self.assertEqual(ids[-1], candidate.CANDIDATE_IDS["؟"])
        self.assertEqual(labels[3:], [-100, -100, 3, -100, -100, -100, -100])
        self.assertEqual(next(candidate.encode([full]))[1][6], 0)
        self.assertEqual([i for i, ending in enumerate(endings) if ending], [2])
        with self.assertRaisesRegex(ValueError, "no supported reference mark"):
            candidate.passage(dict(data, grammatical_endings=[[1, 3]]), True)

    def test_annotated_ending_before_alif(self):
        data = dict(ref="1", text="كِتَابًا.", grammatical_endings=[[0, 3]])
        counts = Counter()
        candidate.tally(candidate.passage(data, False), "كِتَابٌا.", counts)
        self.assertEqual(counts["internal_total"], 3)
        self.assertEqual(counts["internal_hits"], 3)
        self.assertEqual(counts["grammatical_total"], 1)
        self.assertEqual(counts["grammatical_hits"], 0)
        self.assertEqual(counts["other_final_hits"], 1)
        self.assertEqual(counts["complete_words"], 1)
        self.assertEqual(counts["exact_words"], 0)
        with self.assertRaisesRegex(ValueError, "punctuation"):
            candidate.tally(candidate.passage(data, False), "كِتَابًا", counts)
        counts.clear()
        candidate.tally(candidate.passage(data, True), "كِتَابًا.", counts)
        self.assertEqual(counts["other_final_total"], 0)
        self.assertEqual(counts["complete_words"], 0)

    def test_devotional_controls(self):
        items = json.loads(candidate.DEVOTIONAL.read_text())
        self.assertEqual(len(items), 4)
        expected = {item["id"].split("/")[1]+".csv": item["sha256"] for item in items}
        self.assertEqual(len(expected), 4)

        def read(folder, file, checksum):
            if file == candidate.NAHW_FILE:
                return json.dumps({"sentence": "أمانة"})
            if file in expected:
                self.assertEqual(checksum, expected[file])
                return "1,قَلَمٌ عَلَى الوَرَقِ"
            return "1,نَهْرٌ"

        with patch.object(candidate, "local_file", side_effect=read):
            reserved, hashes = candidate.held_out(None)
        self.assertTrue(expected.items() <= hashes.items())
        self.assertIn("قلم علي الورق", reserved)
        self.assertIn("نهر", reserved)
        self.assertIn("امانة", reserved)

    def test_audit_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            sources, manifest = [], folder / "manifest.json"
            for i, (domain, role, text) in enumerate(zip(
                ["classical", "modern-msa"] * 3,
                ["train", "train", "dev", "dev", "test", "test"],
                ["فَلَكٌ", "نَهْرٌ", "رَمْلٌ", "حَجَرٌ", "بَرْقٌ", "سَحَابٌ"], strict=True,
            )):
                sample = dict(ref=str(i), text=text, grammatical_endings=[[0, len(text.translate(candidate.STRIP_MARKS)) - 1]])
                data = (json.dumps(sample) + "\n").encode()
                path = folder / f"work-{i}.jsonl"
                path.write_bytes(data)
                sources.append(dict(file=path.name, edition="1", attribution="fixture", source_url="https://example.com/source",
                                    review_url="https://example.com/review", licence_url="https://example.com/licence",
                                    review_method="human-vocalized", marks="partial", licence="CC0-1.0",
                                    domain=domain, role=role, authors=[f"author-{i}"], work=f"work-{i}",
                                    translators=[], editors=[], reviewers=[], sha256=candidate.digest(data)))

            def audit(reserved=(), version=2):
                manifest.write_text(json.dumps(dict(version=version, sources=sources)))
                with patch.object(candidate, "held_out", return_value=(set(reserved), {})):
                    return candidate.prepare(manifest, folder, folder)

            groups, report = audit()
            self.assertEqual(len(groups), 6)
            with self.assertRaisesRegex(ValueError, "version-2"):
                audit(version=1)
            for field in ("translators", "reviewers", "editors"):
                with self.subTest(field=field), patch.dict(sources[0]):
                    del sources[0][field]
                    with self.assertRaisesRegex(ValueError, field):
                        audit()
                    sources[0][field] = ["shared"]
                    with patch.dict(sources[1], reviewers=["shared"]):
                        audit()  # Same split, even across roles.
                    with patch.dict(sources[-1], authors=["shared"]):
                        with self.assertRaisesRegex(ValueError, "person shared crosses splits"):
                            audit()
            with patch.dict(sources[1], translators=["nahw-ai"]):
                with self.assertRaisesRegex(ValueError, "reserved control"):
                    audit()
            self.assertEqual(report["sources"]["work-1.jsonl"]["grammatical_endings"], 1)
            with self.assertRaisesRegex(ValueError, "held-out controls"):
                audit(["نهر"])
            with patch.dict(sources[0], authors=sources[-1]["authors"]):
                with self.assertRaisesRegex(ValueError, "crosses splits"):
                    audit()
            with patch.dict(sources[0], authors=["nahw-ai"]):
                with self.assertRaisesRegex(ValueError, "reserved control source"):
                    audit()
            with patch.dict(sources[0], review_method="automatic"):
                with self.assertRaisesRegex(ValueError, "human vocalization"):
                    audit()
            with patch.dict(sources[0], sha256="0" * 64):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    audit()


if __name__ == "__main__":
    unittest.main()
