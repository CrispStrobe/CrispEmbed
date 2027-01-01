"""Replay saved raw predictions without rerunning or retuning a recognizer."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from tesseract_languages_order import PANEL, compare, logical_candidate


class OrderTest(unittest.TestCase):
    def test_numeric_run_stays_intact(self):
        for number in ("0123", "۰۱۲۳", "٠١٢٣"):
            self.assertEqual(logical_candidate(number + " هرامش", "fas"), "شماره " + number)
        self.assertEqual(logical_candidate("123 רפסמ", "heb"), "מספר 123")
        self.assertEqual(logical_candidate("םלוע םולש", "heb"), "שלום עולם")

    def test_numeric_separator_and_alignment(self):
        from tesseract_languages_scores import expected_scores
        scores = [i / 10 for i in range(8)]
        for token in ("12/03", "10:25", "12.50", "۱۲.۵۰", "١٢/٠٣"):
            self.assertEqual(expected_scores(token + " םש", scores, "heb"),
                             ("שם " + token, scores[:4:-1] + scores[:5]))
        for bad in ("12.", ".12", "1..2", "1/2:3", "1.۲", "12: 3", "1:2 3"):
            self.assertIsNone(logical_candidate(bad + " םש", "heb"))
            self.assertIsNone(logical_candidate("םש " + bad, "heb"))

    def test_do_not_guess(self):
        for text in ("", " ", "123", "123 456 םש", "1۲ רפסמ", "a םש", "םש  םש", "םש ",
                     "123םש", "םֵש", ".םש", "םש:", "םש\n", "םש\u200f", "םש\u200c", "<class>"):
            self.assertIsNone(logical_candidate(text, "heb"), text)
        self.assertIsNone(logical_candidate("םש", "fas"))
        self.assertIsNone(logical_candidate("مالس", "heb"))

    def test_frozen_predictions(self):
        result = compare(json.loads((PANEL / "report.json").read_text()))
        for language, count in (("heb", 2), ("fas", 4)):
            for readings in result[language].values():
                self.assertEqual(len(readings), 4)
                self.assertEqual(sum(r["exact_before"] for r in readings), 0)
                self.assertEqual(sum(r["exact_after"] for r in readings), count)
                self.assertEqual(sum(r["candidate"] is None for r in readings), 4 - count)


class NativeStageTest(unittest.TestCase):
    def test_check_full_native_metrics(self):
        from tesseract_languages_native_order import STAGES, parse_stages
        rows = [f"  {name:<20}  cos_min=0.999999  global=1.000000  max_abs=1.00e-04  mean_abs=2.00e-06"
                for name in STAGES]
        log = "\n".join(rows)
        self.assertEqual(parse_stages(log)["logits"]["max_abs"], 1e-4)
        for bad in (log.replace("logits", "extra"), log + "\n" + rows[0], log.replace("0.999999", "0.98"),
                    log.replace("1.00e-04", "nan"), log.replace("mean_abs=", "other=")):
            with self.assertRaises(ValueError):
                parse_stages(bad)


class ScoreTest(unittest.TestCase):
    def test_numeric_scores_and_rejection(self):
        from tesseract_languages_scores import expected_scores
        scores = [i / 10 for i in range(8)]
        self.assertEqual(expected_scores("123 רפסמ", scores, "heb"),
                         ("מספר 123", scores[:2:-1] + scores[:3]))
        self.assertEqual(expected_scores("123.רפסמ", scores, "heb"), ("123.רפסמ", scores))
        for bad in (scores[:-1], [float("nan")] * 8, [-1] * 8):
            with self.assertRaises(ValueError):
                expected_scores("123 רפסמ", bad, "heb")


    def test_native_score_evidence(self):
        from tesseract_languages_scores import check_scores
        scores = [i / 10 for i in range(8)]
        raw = ("123 רפסמ", scores, (0.75, 0.6))
        on = ("מספר 123", scores[:2:-1] + scores[:3], raw[2])
        beam = (raw[0], [], (0.8, 0.0))
        ordered = (on[0], [], beam[2])
        row = check_scores("heb", raw, raw, on, beam, ordered, frozen_text=raw[0])
        self.assertEqual(row["enabled_scores"], on[1])
        self.assertEqual(row["visual_scores"], scores)
        self.assertEqual(row["beam_sequence"], 0.8)
        with self.assertRaisesRegex(ValueError, "frozen"):
            check_scores("heb", raw, raw, on, beam, ordered, frozen_text="other")
        for off, enabled, result in (
                (on, on, ordered),
                (raw, (on[0], scores[::-1], raw[2]), ordered),
                (raw, (on[0], on[1], (0.75, 0.5)), ordered),
                (raw, on, (on[0], scores, beam[2])),
                (raw, on, beam)):
            with self.assertRaises(ValueError):
                check_scores("heb", raw, off, enabled, beam, result)


class NativeReceiptTest(unittest.TestCase):
    def test_complete_native_receipt(self):
        from tesseract_languages_native_order import STAGES
        import math
        rows = json.loads((PANEL / "native-order.json").read_text())
        frozen = json.loads((PANEL / "report.json").read_text())["models"]
        expected = {(f"{lang}-{i}.png", p): (lang, line)
                    for lang, model in frozen.items() for i, line in enumerate(model["lines"])
                    for p in ("f32", "f16")}
        self.assertEqual(len(rows), len(expected))
        for row in rows:
            precision = row["precision"]
            lang, line = expected.pop((row["image"], precision))
            self.assertEqual(row["truth"], line["truth"])
            self.assertIs(row["explicit_off_equal"], True)
            raw = line["native"][precision]["text"]
            logical = (logical_candidate(raw, lang) or raw) if lang in ("heb", "fas") else raw
            for key, text in (("default", raw), ("enabled", logical)):
                result = row[key]
                self.assertEqual(result["text"], text)
                self.assertEqual(result["matches_visual_reference"], text == line["numpy"])
                self.assertEqual(result["exit_code"], int(text != line["numpy"]))
                self.assertEqual(tuple(result["stages"]), STAGES)
                for metrics in result["stages"].values():
                    self.assertTrue(all(math.isfinite(x) for x in metrics.values()))
                    self.assertTrue(0.99 <= metrics["cos_min"] <= 1.000001)
                    self.assertTrue(0 <= metrics["mean_abs"] <= metrics["max_abs"])
            self.assertEqual(row["default"]["stages"], row["enabled"]["stages"])
        self.assertFalse(expected)

    def test_native_confidence_vectors_and_new_lines(self):
        from tesseract_languages_scores import CONTROLS, expected_scores
        rows = json.loads((PANEL / "scores.json").read_text())
        frozen = json.loads((PANEL / "report.json").read_text())["models"]
        images = {f"{lang}-{i}.png": ("frozen", line["truth"], line)
                  for lang, model in frozen.items() for i, line in enumerate(model["lines"])}
        images.update({f"{lang}-control-{i}.png": ("simple" if i < 4 else "mixed_or_marked", truth, None)
                       for lang, texts in CONTROLS.items() for i, truth in enumerate(texts)})
        expected = {(name, precision) for name in images for precision in ("f32", "f16")}
        hashes = {}
        for row in rows:
            image, precision = row["image"], row["precision"]
            expected.remove((image, precision))
            lang = image.split("-")[0]
            group, truth, line = images[image]
            self.assertEqual((row["group"], row["truth"]), (group, truth))
            self.assertEqual(hashes.setdefault(image, row["sha256"]), row["sha256"])
            if line:
                self.assertEqual(line["image_sha256"], row["sha256"])
                self.assertEqual(line["native"][precision]["text"], row["visual"])
            self.assertIs(row["explicit_off_equal"], True)
            self.assertEqual(expected_scores(row["visual"], row["visual_scores"], lang, candidate=logical_candidate),
                             (row["enabled"], row["enabled_scores"]))
            beam = row["beam_visual"]
            self.assertEqual(row["beam_enabled"], (logical_candidate(beam, lang) or beam)
                             if lang in CONTROLS else beam)
            for key in ("sequence", "word", "beam_sequence", "beam_word"):
                self.assertTrue(0 <= row[key] <= 1)
        self.assertFalse(expected)
        self.assertEqual(sum(len(row["enabled_scores"]) for row in rows), 493)
