"""Audit the historical scan evidence without downloading images or weights."""
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from tesseract_languages_native_order import STAGES
from tesseract_languages_order import PANEL, logical_candidate, native_candidate
from tesseract_languages_scans import BOOKS, edits, fetch, prose
from tesseract_languages_scores import expected_scores


class ScanTest(unittest.TestCase):
    def test_literal_distance(self):
        for a, b, distance in [("", "אב", 2), ("abc", "", 3), ("שלום.", "שלום", 1),
                               ("בית", "בת", 1), ("א  ב", "א ב", 1), ("ב", "בּ", 1)]:
            self.assertEqual(edits(a, b), distance)
            self.assertEqual(edits(b, a), distance)

    def test_prose_is_diagnostic(self):
        self.assertEqual(prose(".םלוע ,םולש"), "שלום, עולם.")
        self.assertIsNone(logical_candidate(".םלוע ,םולש", "heb"))
        self.assertEqual(prose("12.50 ריחמ"), "מחיר 12.50")
        for raw in ("", "ABC םש", ".12 םש", "הָ", ".,", "םש\u200f", "مالس"):
            self.assertEqual(prose(raw), raw)

    def test_check_cached_digest(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            (folder / "test.png").write_bytes(b"mismatch")
            for name in ("test.png", "../outside"):
                with self.assertRaises(ValueError):
                    fetch(folder, name, "0" * 64)

    def test_prose_stays_separate_from_numbers_and_other_scripts(self):
        for text in (".םש", "םש  םש", "םש? בא", ".םלוע ,םולש", "!בא :דג; הו"):
            self.assertEqual(native_candidate(text, "heb"), text[::-1])
        for text in ("םש  1", "1 םש.", "םש, 2", "??", " םש", "םש  ", "םש, ۱", "א?A", "1 םש!", "םש: 12", "םש 12:34!", "םש (בא)"):
            self.assertIsNone(native_candidate(text, "heb"))
        self.assertIsNone(native_candidate(".مالس", "fas"))
        self.assertEqual(native_candidate("10:25 העש", "heb"), "שעה 10:25")

    def test_scan_receipts(self):
        before = self.check_panel("dolitzky", "scans", 839, historical=True)
        after = self.check_panel("dolitzky", "prose", 839)
        independent = self.check_panel("ahad", "ahad", 3000)
        first = json.loads((PANEL / "first-prose.json").read_text())
        self.assertEqual(len(first), len(after) + len(independent))
        for row in after + independent:
            for precision, m in row["native"].items():
                prediction = first[row["sha256"]][precision]
                raw = m["raw"]
                self.assertEqual(prediction, native_candidate(raw, "heb", initial_prose=True) or raw)
        self.assertTrue({r["sha256"] for r in before}.isdisjoint(r["sha256"] for r in independent))
        for rows, exact, errors, initial, score_count in (
                (after, 6, 18, 18, 846), (independent, 30, 120, 281, 3008)):
            self.assertEqual(sum(r["official_edits"] for r in rows), 16)
            for precision in ("f32", "f16"):
                readings = [r["native"][precision] for r in rows]
                self.assertEqual(sum(m["edits"]["enabled"] == 0 for m in readings), exact)
                self.assertEqual(sum(m["edits"]["enabled"] for m in readings), errors)
                self.assertEqual(sum(len(m["scores"]["enabled_scores"]) for m in readings), score_count)
                self.assertEqual(sum(edits(r["truth"], first[r["sha256"]][precision]) for r in rows), initial)
                self.assertTrue(all(r["numpy"] == m["raw"] for r, m in zip(rows, readings)))
        for old, new in zip(before, after):
            self.assertEqual(dict(old, native=new["native"]), new)
            for precision in ("f32", "f16"):
                for key in ("raw", "raw_exit", "stages"):
                    self.assertEqual(old["native"][precision][key], new["native"][precision][key])

    def check_panel(self, book, name, length, historical=False):
        _, revision, digest, count = BOOKS[book]
        result = json.loads((PANEL / f"{name}.json").read_text())
        self.assertEqual((result["revision"], result["manifest_sha256"]), (revision, digest))
        rows = result["rows"]
        self.assertEqual(len(rows), count)
        self.assertEqual(len({r["id"] for r in rows}), count)
        self.assertEqual(len({r["sha256"] for r in rows}), count)
        self.assertEqual(sum(len(r["truth"]) for r in rows), length)
        for row in rows:
            truth = row["truth"]
            self.assertEqual(hashlib.sha256(truth.encode()).hexdigest(), row["label_sha256"])
            self.assertEqual(row["official_edits"], edits(truth, row["official"]))
            self.assertEqual(set(row["native"]), {"f16", "f32"})
            for native in row["native"].values():
                raw = native["raw"]
                rule = logical_candidate if historical else native_candidate
                self.assertEqual(native["enabled"], rule(raw, "heb") or raw)
                if not historical:
                    scores = native["scores"]
                    self.assertTrue(scores["explicit_off_equal"])
                    self.assertEqual(scores["visual"], raw)
                    self.assertEqual(scores["enabled"], native["enabled"])
                    self.assertEqual((scores["enabled"], scores["enabled_scores"]),
                                     expected_scores(raw, scores["visual_scores"], "heb"))
                    beam = scores["beam_visual"]
                    self.assertEqual(scores["beam_enabled"], rule(beam, "heb") or beam)
                self.assertEqual(native["diagnostic"], prose(raw))
                for mode in ("raw", "enabled"):
                    mismatch = bool(row["numpy"]) and row["numpy"] != native[mode]
                    self.assertEqual(native[mode + "_exit"], int(mismatch))
                for mode in ("raw", "enabled", "diagnostic"):
                    self.assertEqual(native["edits"][mode], edits(truth, native[mode]))
                self.assertEqual(tuple(native["stages"]), STAGES)
                for metrics in native["stages"].values():
                    self.assertTrue(all(math.isfinite(x) for x in metrics.values()))
                    self.assertTrue(0.99 <= metrics["cos_min"] <= 1.00001)
        return rows
