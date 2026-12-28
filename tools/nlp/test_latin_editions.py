"""Small fixtures for source isolation, weak supervision and Latin evaluation."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

from latin_continue import evidence, relabel
from latin_editions import Blocked, dedup_key, edition, fetch, latin_blocks, select
from report_latin_editions import score


class TestLatinEditions(unittest.TestCase):
    def test_tenor_only(self):
        tree = ET.fromstring(
            '<TEI><body><ab>Summary</ab><div type="tenor"><ab>ad ci-\n'
            'vitatem <hi>venit</hi>.</ab></div></body></TEI>'
        )
        self.assertEqual(list(latin_blocks(tree, "charter")), ["ad civitatem venit."])

    def test_reject_unapproved_source_before_download(self):
        with self.assertRaisesRegex(ValueError, "unlisted"):
            edition({"id": "PDL"}, Path("."))
        with self.assertRaisesRegex(ValueError, "licence"):
            edition({"id": "bsb00000463", "variants": [{}], "licence": "CC-BY-NC"}, Path("."))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "edition.xml"
            path.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "digest"):
                fetch(path, "", "0" * 64, 5)

    def test_folded_exclusions(self):
        blocked = Blocked()
        blocked.add("Jūlius in urbe vidit cæsarem".split())
        self.assertTrue(blocked.contains(dedup_key("Et iulius in urbe uidit Caesarem .".split())))
        self.assertFalse(blocked.contains(dedup_key("Iulius in urbe uidit eum .".split())))
        blocked.add(["Rōma", "est"])
        self.assertTrue(blocked.contains(dedup_key(["Roma", "est", "."])))

    def test_shared_duplicate_filter_and_budget(self):
        tree = ET.fromstring("<TEI><body><ab>Et ille in urbe fratrem vidit.</ab></body></TEI>")
        seen = set()
        self.assertFalse(select(tree, "history", Blocked(), set(), budget=6)[0])
        selected, counts = select(tree, "history", Blocked(), seen, budget=7)
        self.assertEqual((len(selected), counts["tokens"]), (1, 7))
        self.assertEqual(select(tree, "history", Blocked(), seen)[1]["duplicate"], 1)

    def test_evidence_requires_consistent_noninitial_use(self):
        rows = [(["(", "Luna", verb, "Roma", "Roma", "Rex", "Xii", "Mare"], [])
                for verb in ("amat", "venit", "videt")]
        self.assertEqual(evidence(rows[:2]), set())
        self.assertEqual(evidence(rows + [(["ad", "mare"], [])]), {"roma"})

    def test_relabel_only_eligible_nouns_and_unknowns(self):
        tags = ["X", "VERB", "NOUN", "NOUN", "X"]
        rows = [(["Roma", "Roma", "Roma", "roma", "Luna"], tags)]
        changed, counts = relabel(rows, {"roma"})
        self.assertEqual(counts, {"NOUN": 1, "X": 1})
        self.assertEqual(changed[0][1], ["PROPN", "VERB", "PROPN", "NOUN", "X"])
        self.assertEqual(tags[0], "X")

    def test_mask_and_false_positives(self):
        row = score([[None, "PROPN", "PROPN", "NOUN", "PUNCT"]],
                    [["PROPN", "PROPN", "NOUN", "PROPN", "PUNCT"]])
        self.assertEqual((row["tokens"], row["correct"], row["nonpunct"]), (4, 2, 3))
        self.assertEqual((row["proper"], row["called_proper"], row["proper_f1"]), (2, 2, .5))
        self.assertIsNone(score([["VERB"]], [["VERB"]])["proper_f1"])
        with self.assertRaises(ValueError):
            score([["VERB"]], [[]])


class TestLatinReceipts(unittest.TestCase):
    def test_matched_seeds_and_budget(self):
        from latin_continue import ANNOTATED, RAW
        from latin_editions import WORKS
        from report_refinement import V3, read

        root = V3.parent / "latin-editions"
        receipt = read(root / "la.expand.jsonl.receipt.json")
        self.assertEqual(receipt["input_sha256"], RAW)
        self.assertEqual(receipt["output_sha256"], ANNOTATED)
        works = receipt["raw_source"]["attribution"]["works"]
        self.assertEqual(set(works), set(WORKS))
        self.assertTrue(all(w["source"]["licence"] == "CC-BY-4.0" for w in works.values()))
        self.assertEqual(sum(w["counts"]["tokens"] for w in works.values()), 237846)
        self.assertEqual(receipt["counts"]["train"]["gold_tokens"], 0)

        for seed in range(271232, 271235):
            report = read(root / ("result.json" if seed == 271232 else f"{seed}.json"))
            runs = report["training"]
            self.assertEqual(set(runs), {"control", "editions", "names"})
            self.assertEqual({r["seed"] for r in runs.values()}, {seed})
            self.assertEqual({r["updates"] for r in runs.values()}, {1656})
            self.assertEqual(len({r["parent"] for r in runs.values()}), 1)
            self.assertIsNone(runs["control"]["supplement"])
            self.assertEqual(runs["editions"]["supplement"], ANNOTATED)
            self.assertEqual(runs["names"]["supplement"], ANNOTATED)
            self.assertEqual(runs["names"]["surface_exposures"], runs["editions"]["surface_exposures"])
            self.assertEqual(runs["names"]["changed"], {"NOUN": 5102, "X": 102})
            self.assertEqual(set(report["tests"]),
                             {"ittb", "la_llct", "la_udante", "la_perseus", "la_proiel"})
            for test in report["tests"].values():
                pair = test["paired"]["released_to_names"]
                self.assertEqual(pair["candidate_correct"] - pair["baseline_correct"],
                                 pair["fixed"] - pair["broken"])

    def test_published_weights(self):
        from check_release import latin_editions
        from report_refinement import V3, read

        root = V3.parent / "latin-editions"
        models = list(latin_editions())
        self.assertEqual([m[1] for m in models], ["nlp-la-v3-editions", "nlp-la-v3-editions-mixed"])
        self.assertEqual(read(root / "raw-transfer.json")["names"], models[0][-1])
        mixed = read(root / "mixed.json")
        self.assertEqual([mixed["q8"], mixed["mixed"]], [m[-1] for m in models])
        self.assertEqual(mixed["panel"]["exact_tokens"], 136)
        original = read(root / "result.json")
        self.assertEqual(set(mixed["tests"]), set(original["tests"]))
        for key, row in mixed["tests"].items():
            baseline = original["tests"][key]
            self.assertEqual(row["test"], baseline["test"])
            self.assertEqual(row["q8_to_mixed"]["baseline_correct"], baseline["scores"]["names"]["correct"])
