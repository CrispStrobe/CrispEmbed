"""Synthetic checks for the training-only Project Ben-Yehuda adapter."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hebrew_classics import (
    BOM,
    Exclusions,
    eligible_works,
    load_exclusion,
    normalized_words,
    select_works,
    sha256,
    work_texts,
    write_rows,
)


def manifest_entry(name, paths, data=b"", **changes):
    return {
        "id": name, "title": "דוגמה", "paths": paths, "authors": ["Example"],
        "translators": [], "deaths": [1900], "editions": ["Historical edition"],
        "bytes": len(data) or 100, "sha256": sha256(data), **changes,
    }


class HebrewClassicsTests(unittest.TestCase):
    def test_explicit_selection_cannot_restore_an_excluded_work(self):
        entries = [{"id": name} for name in ("b", "c", "a")]
        self.assertEqual(select_works(entries, ["a", "b"]), [entries[0], entries[2]])
        for invalid in (["b", "b"], ["b", "reserved"]):
            with self.assertRaises(ValueError):
                select_works(entries, invalid)

    def test_reserved_author_translator_work_and_prior_id(self):
        alone = manifest_entry("alone", ["p1/m1"])
        candidates = [
            alone,
            manifest_entry("lilienblum", ["p58/m70"]),
            manifest_entry("review", ["p8/m661"]),
            manifest_entry("maimonides-translation", ["p3/m9"], translators=["Moshe ben Maimon"]),
            manifest_entry("former-selection", ["p3/m13", "p3/m14"]),
            manifest_entry("alternate-edition", ["p4/m93"], title="פירוש על ספר יְצִירָה"),
        ]
        works, excluded = eligible_works(candidates, {14})
        self.assertEqual(works, [alone])
        self.assertEqual(set(excluded), {item["id"] for item in candidates[1:]})
        with self.assertRaisesRegex(ValueError, "repeated"):
            eligible_works([alone, manifest_entry("same-id", ["p4/m1"])], set())

    def test_exclusion_ignores_marks_and_catches_shared_windows(self):
        blocked = Exclusions()
        blocked.add("המספר ראה אדם צעיר קורא ספר גדול בשבת")
        blocked.add("מִלָּה אַחַת כָּאן.")
        self.assertTrue(blocked.contains(normalized_words("פתאום ראה אָדָם צעיר, קורא ספר גדול מאוד")))
        self.assertTrue(blocked.contains(normalized_words("מלה אחת כאן!")))
        self.assertFalse(blocked.contains(normalized_words("האיש כתב מלה אחת כאן")))

    def test_verify_every_part_and_keep_training_provenance(self):
        first = 'האיש אמר שהוא קורא ספר."\n![^1]\n'.encode()
        second = "האשה כתבה היום מכתב לחבר.\nהאיש אמר שהוא קורא ספר.\n".encode()
        work = manifest_entry("two", ["p2/m1", "p2/m2"], first + second)
        with TemporaryDirectory() as temp:
            dump = Path(temp)
            folder = dump / "txt" / "p2"
            folder.mkdir(parents=True)
            (folder / "m1.txt").write_bytes(BOM + first)
            (folder / "m2.txt").write_bytes(second)
            blocked = Exclusions()
            blocked.add("האשה כתבה היום מכתב לחבר")
            output = dump / "he.raw"
            digest, counts, credits = write_rows(output, [work], blocked, dump, 2)
            self.assertEqual(digest, sha256(output.read_bytes()))
            self.assertEqual(counts["rows"], 1)
            self.assertEqual(counts["excluded_overlap"], 1)
            self.assertEqual(counts["duplicates"], 1)
            row = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(row, ["train", "pby-classics/1", ["האיש", "אמר", "שהוא", "קורא", "ספר", ".", '"'], None])
            self.assertEqual([part["rows"] for part in credits["two"]["parts"]], [1, 0])
            self.assertEqual(credits["two"]["parts"][0]["raw_sha256"], sha256(BOM + first))
            (folder / "m2.txt").write_bytes(second[:-2] + b"!\n")
            with self.assertRaisesRegex(ValueError, "combined work bytes"):
                work_texts(work, dump)

    def test_external_exclusion_requires_matching_pin_and_token_rows(self):
        row = json.dumps(["test", "iahlt-knesset", ["מלה", "אחת", "כאן"], None]).encode()
        with TemporaryDirectory() as temp:
            path = Path(temp) / "test.jsonl"
            path.write_bytes(row)
            blocked = Exclusions()
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_exclusion(path, sha256(b"wrong"), blocked)
            self.assertFalse(blocked.sentences)
            self.assertEqual(load_exclusion(path, sha256(row), blocked)["rows"], {"test": 1})
            path.write_bytes(b'["unknown", "external", ["word"]]')
            with self.assertRaisesRegex(ValueError, "invalid exclusion row"):
                load_exclusion(path, sha256(path.read_bytes()), blocked)


if __name__ == "__main__":
    unittest.main()
