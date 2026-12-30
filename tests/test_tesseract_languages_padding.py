"""Small crop invariants, independent of the model binaries."""
import sys
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from tesseract_languages_padding import BORDERS, field, reframe


class PaddingTest(unittest.TestCase):
    def test_change_only_white_border(self):
        image = Image.new("L", (40, 22), 255)
        image.putpixel((16, 8), 0)
        image.putpixel((23, 13), 127)
        for x, y in BORDERS:
            trial = reframe(image, x, y)
            self.assertEqual(trial.size, (8 + 2*x, 6 + 2*y))
            self.assertEqual(trial.crop((x, y, x + 8, y + 6)).tobytes(), image.crop((16, 8, 24, 14)).tobytes())
        image.putpixel((15, 8), 254)
        with self.assertRaises(ValueError):
            reframe(image, 4, 4)

    def test_empty_and_missing_transcripts_are_distinct(self):
        self.assertEqual(field("C++ result: ''", "C++ result"), "")
        self.assertEqual(field("Tesseract decode: '42.'", "Tesseract decode"), "42.")
        with self.assertRaises(ValueError):
            field("missing", "C++ result")

    def test_native_transcript_discovery_keeps_raw_mismatches_visible(self):
        import subprocess
        from unittest.mock import patch
        from tesseract_languages_native_order import STAGES, diff

        lines = [f"  {stage:<20}  cos_min=1.0  max_abs=0  mean_abs=0" for stage in STAGES]
        lines.extend(["C++ result: '.םש'", "Py  result: 'םש'", "9 PASS, 0 FAIL, 0 SKIP"])
        args = (Path("binary"), Path("model"), Path("ref"), Path("image"), None, None, "םש")
        with patch("tesseract_languages_native_order.subprocess.run") as run:
            proc = subprocess.CompletedProcess([], 1, "\n".join(lines), "decoded output mismatch:")
            run.return_value = proc
            result = diff(*args)
            self.assertEqual(result["text"], ".םש")
            self.assertFalse(result["matches_visual_reference"])
            self.assertEqual(result["exit_code"], 1)
            proc.returncode = 0
            with self.assertRaises(RuntimeError):
                diff(*args)
            proc.stdout += "\nC++ result: 'םש'"
            with self.assertRaisesRegex(RuntimeError, "ambiguous"):
                diff(*args)

    def test_padding_receipt(self):
        import json
        import math
        from tesseract_languages_native_order import STAGES
        from tesseract_languages_order import PANEL, logical_candidate
        from tesseract_languages_padding import cases

        initial = {(r["image"], r["precision"]): r
                   for r in json.loads((PANEL / "scores.json").read_text())}
        for filename, holdout, count in (("padding.json", False, 88), ("holdout.json", True, 84)):
            rows = json.loads((PANEL / filename).read_text())["rows"]
            seen = {(r["image"], tuple(r["border"])): r for r in rows}
            self.assertEqual(len(rows), count)
            self.assertEqual(len(seen), len(rows))
            self.assertEqual(len({r["sha256"] for r in rows}), len(rows))
            for lang in ("heb", "fas"):
                for name, truth, group, _, borders in cases(lang, holdout):
                    for border in borders:
                        r = seen[name, border]
                        self.assertEqual(r["truth"], truth)
                        self.assertEqual(r["group"], group)
                        self.assertIsInstance(r["official"], str)
                        self.assertIsInstance(r["numpy"], str)
                        self.assertEqual(set(r["native"]), {"f32", "f16"})
                        for precision, m in r["native"].items():
                            if not holdout and group != "new" and border == (16, 8):
                                old = initial[name, precision]
                                self.assertEqual(r["sha256"], old["sha256"])
                                self.assertEqual(m["raw"], old["visual"])
                            self.assertIn(m["worst_stage"], STAGES)
                            self.assertTrue(0.99 <= m["cos_min"] <= 1.00001)
                            self.assertTrue(math.isfinite(m["max_abs"]) and m["max_abs"] >= 0)
                            expected = logical_candidate(m["raw"], lang, integers_only=True) or m["raw"]
                            self.assertEqual(m["enabled"], expected)
                            for mode in ("raw", "enabled"):
                                mismatch = bool(r["numpy"]) and r["numpy"] != m[mode]
                                self.assertEqual(m[mode + "_exit"], int(mismatch))

    def test_followup_cases_are_disjoint_and_paired(self):
        import json
        from tesseract_languages_order import PANEL
        from tesseract_languages_padding import cases

        old = {r["truth"] for r in json.loads((PANEL / "scores.json").read_text())}
        for lang in ("heb", "fas"):
            old.update(r[1] for r in cases(lang, False))
            rows = list(cases(lang, True))
            self.assertEqual(len({r[0] for r in rows}), 21)
            self.assertEqual(len({r[1] for r in rows}), 7)
            self.assertTrue(old.isdisjoint(r[1] for r in rows))
            for _, _, _, size, borders in rows:
                self.assertIn(size, (28, 44, 64))
                self.assertEqual(borders, ((16, 8), (4, 8)))

    def test_numeric_replay_rejects_recognition_drift(self):
        import copy
        import json
        from tesseract_languages_numbers import compare
        from tesseract_languages_order import PANEL

        old = json.loads((PANEL / "padding.json").read_text())["rows"][:1]
        new = copy.deepcopy(old)
        self.assertEqual(list(compare(old, new)), [])
        with self.assertRaises(ValueError):
            list(compare(old, []))
        new[0]["native"]["f16"]["raw"] += "!"
        with self.assertRaises(ValueError):
            list(compare(old, new))

    def test_number_score_evidence(self):
        import json
        from tesseract_languages_order import PANEL, logical_candidate
        from tesseract_languages_scores import expected_scores

        changes = json.loads((PANEL / "numbers.json").read_text())
        by_key = {(r["panel"], r["sha256"], r["precision"]): r for r in changes}
        self.assertEqual(len(changes), len(by_key))
        corrected = 0
        for panel in ("padding", "holdout"):
            for row in json.loads((PANEL / (panel + ".json")).read_text())["rows"]:
                lang = row["image"][:3]
                for prec, original in row["native"].items():
                    raw = original["raw"]
                    expected = logical_candidate(raw, lang) or raw
                    if expected == original["enabled"]:
                        continue
                    result = by_key.pop((panel, row["sha256"], prec))
                    self.assertTrue(result["explicit_off_equal"])
                    self.assertEqual(result["visual"], raw)
                    self.assertEqual(result["enabled"], expected)
                    self.assertEqual(result["enabled_exit"], int(expected != row["numpy"]))
                    self.assertEqual((expected, result["enabled_scores"]),
                                     expected_scores(raw, result["visual_scores"], lang))
                    beam = result["beam_visual"]
                    self.assertEqual(result["beam_enabled"], logical_candidate(beam, lang) or beam)
                    corrected += expected == row["truth"]
        self.assertFalse(by_key)
        self.assertEqual((len(changes), corrected), (30, 28))
