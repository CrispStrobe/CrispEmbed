from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import prepare_ud as adapter


def ud_row(token, form, pos="_", head="_", rel="_"):
    return "\t".join((token, form, "_", pos, "_", "_", head, rel, "_", "_")) + "\n"


class ProjectionTest(unittest.TestCase):
    def test_surface_and_nested_biose(self):
        conllu = (
            ud_row("0.1", "empty")
            + ud_row("1-2", "בירושלים")
            + ud_row("1", "ב", "ADP", "2", "case")
            + ud_row("2", "ירושלים", "PROPN", "3", "obl:arg")
            + ud_row("3", "פגש", "VERB", "0", "root")
            + ud_row("4", "דנה", "PROPN", "3", "obj")
            + ud_row("5", "ועדה", "NOUN", "3", "nsubj")
        )
        biose = "ב\tO\nירושלים\tS-GPE\nפגש\tO\nדנה\tS-PER\nועדה\tB-ORG|I-TTL\n"
        counts = Counter()
        [(words, labels)] = adapter.project(
            {".conllu": conllu, ".biose": biose}, counts
        )
        self.assertEqual(words, ["בירושלים", "פגש", "דנה", "ועדה"])
        self.assertEqual(
            labels, [[4, 4, -100, 1], [1, 0, 0, -100], [4, 2, 1, 1], [0, 1, 3, 1]]
        )
        self.assertEqual(counts["ner_aligned"], 1)
        self.assertEqual(counts["ner_entity_tokens"], 2)

    def test_masks_multiple_governors_and_unaligned_entities(self):
        conllu = (
            ud_row("1-2", "abc")
            + ud_row("1", "a", "NOUN", "0", "root")
            + ud_row("2", "bc", "NOUN", "3", "obj")
            + ud_row("3", "β", "VERB", "1", "advcl")
        )
        counts = Counter()
        [(words, labels)] = adapter.project(
            {".conllu": conllu, ".biose": "a\tS-PER\nbc\tO\nz\tS-LOC\n"}, counts
        )
        self.assertEqual(words, ["abc", "β"])
        self.assertEqual(labels, [[-100] * 4, [1, 11, -100, 0]])
        self.assertEqual(counts["ner_unaligned"], 1)

    def test_unsupported_and_conflicting_entity_classes(self):
        self.assertEqual(adapter.ner_label("B-TTL"), -100)
        self.assertEqual(adapter.ner_label("B-PER|I-ORG"), -100)
        self.assertEqual(adapter.ner_label("S-GPE"), 2)


class SourceGuardTest(unittest.TestCase):
    def test_rejects_restricted_unknown_and_unlisted_splits(self):
        sources = json.loads(adapter.MANIFEST.read_text(encoding="utf-8"))
        for name in ("padt", "ittb", "perseus", "perdt"):
            with self.subTest(name=name):
                self.assertEqual(set(sources[name]["splits"]), {"test"})
                with self.assertRaisesRegex(ValueError, "evaluation-only"):
                    adapter.prepare("train", name, Path("."))
        with self.assertRaisesRegex(ValueError, "unknown source"):
            adapter.prepare("train", "ud-hebrew-repack", Path("."))

    def test_git_pin_is_checked_over_the_full_blob(self):
        pin = "git-blob:e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
        adapter.verify_pin("empty", b"", pin)
        with self.assertRaisesRegex(ValueError, "Git blob"):
            adapter.verify_pin("empty", b"\n", pin)

    def test_reads_only_pinned_bytes_for_the_requested_mode(self):
        with TemporaryDirectory() as name:
            directory = Path(name)
            manifest = {
                "fixture": {
                    "license": "CC-BY-4.0",
                    "splits": {},
                }
            }
            for split, word in (
                ("train", "δοκιμή"),
                ("dev", "عین"),
                ("test", "verbum"),
            ):
                filename = f"{split}.conllu"
                data = ud_row("1", word, "NOUN", "0", "root").encode("utf-8")
                (directory / filename).write_bytes(data)
                manifest["fixture"]["splits"][split] = {
                    filename: hashlib.sha256(data).hexdigest(),
                }
            manifest_path = directory / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with patch.object(adapter, "MANIFEST", manifest_path):
                payload, receipt = adapter.prepare("train", "fixture", directory)
                rows = [json.loads(line) for line in payload.splitlines()]
                self.assertEqual([row[0] for row in rows], ["train", "dev"])
                self.assertEqual(rows[1][2], ["عین"])
                self.assertEqual(rows[0][3][0][2], -100)
                self.assertEqual(
                    receipt["output_sha256"], hashlib.sha256(payload).hexdigest()
                )
                heldout, _ = adapter.prepare("eval", "fixture", directory)
                self.assertEqual(json.loads(heldout)[0], "test")
                test_bytes = (directory / "test.conllu").read_bytes()
                (directory / "train.conllu").write_bytes(test_bytes)
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    adapter.prepare("train", "fixture", directory)


if __name__ == "__main__":
    unittest.main()
