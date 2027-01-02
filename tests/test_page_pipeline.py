"""Offline wiring and receipt checks for the page-level OCR evaluation lane.

No network, no model forward: the frozen page manifest, the Colab receipts and
the scorer/builder contracts only.
"""
from pathlib import Path
import importlib.util
import json
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
RES = "tests/results/page-pipeline/20270102"
MANIFEST = f"{RES}/manifest.json"
RECEIPTS = {
    "ar-waraqa-f16": ("page-cer-ar-waraqa-f16.json", "predictions-ar-waraqa-f16.json", 12, "ar"),
    "he-heocr-crnn-print-f16": ("page-cer-he-heocr-crnn-print-f16.json",
                                "predictions-he-heocr-crnn-print-f16.json", 12, "he"),
    "he-heocr-handwriting-v14-f16": ("page-cer-he-heocr-handwriting-v14-f16.json",
                                     "predictions-he-heocr-handwriting-v14-f16.json", 3, "he"),
}


def text(path):
    return (ROOT / path).read_text()


def load(path):
    return json.loads(text(path))


class PagePipelineManifest(unittest.TestCase):
    def test_manifest_shape_and_provenance(self):
        m = load(MANIFEST)
        self.assertEqual(m["label"], "page-pipeline-eval-v1")
        self.assertEqual(m["counts"]["pages"], len(m["pages"]))
        self.assertEqual(m["counts"]["ar_pages"], 12)
        self.assertEqual(m["counts"]["he_pages"], 12)
        self.assertEqual(m["counts"]["excluded"], len(m["excluded_pages"]))
        self.assertEqual(m["render_verification"]["checked"], 24)
        self.assertEqual(m["render_verification"]["failed"], 0)
        ids = [p["id"] for p in m["pages"]]
        self.assertEqual(len(ids), len(set(ids)))
        for p in m["pages"]:
            self.assertTrue(p["render_url"].startswith("https://"), p["id"])
            self.assertRegex(p["render_sha256"], r"^[0-9a-f]{64}$")
            self.assertTrue(p["gt_lines"], p["id"])
            self.assertTrue(p["licence"], p["id"])
            self.assertIn(p["recommended_pipeline"], ("arabic_waraqa", "hebrew_heocr_crnn"))
            self.assertIn("line_panel", p)
        ar = [p for p in m["pages"] if p["lang"] == "ar"]
        he = [p for p in m["pages"] if p["lang"] == "he"]
        self.assertEqual(len(ar), 12)
        self.assertEqual(len(he), 12)
        self.assertEqual(sum(len(p["gt_lines"]) for p in ar), m["counts"]["ar_lines"])
        self.assertEqual(sum(len(p["gt_lines"]) for p in he), m["counts"]["he_lines"])
        # frozen panel pages keep their exact line-crop provenance
        self.assertTrue(all(r["crop_sha256"] and r["crop_box"] for r in ar[0]["gt_lines"]))
        self.assertEqual(sum(1 for p in m["pages"] if p["line_panel"]["crops_available"]), 13)
        self.assertEqual(sum(1 for p in m["pages"] if p["line_panel"]["receipt"]), 15)

    def test_manifest_model_pins_match_registry(self):
        m = load(MANIFEST)
        hashes = re.sub(r'"\s*\n\s*"', "", text("examples/cli/model_hashes.h"))
        mgr = re.sub(r'"\s*\n\s*"', "", text("examples/cli/model_mgr.cpp"))
        ids = {x["id"] for x in m["models"]}
        self.assertEqual(ids, {"dbnet-det", "waraqa-v1-f16", "heocr-handwriting-v1.4-f16",
                               "heocr-print-v1.1-f16", "uvdoc-f16"})
        for x in m["models"]:
            self.assertRegex(x["sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(x["hf_revision"], r"^[0-9a-f]{40}$")
            self.assertTrue(x["licence"])
            self.assertIn(f'{{ "{x["url"]}",', hashes)
            self.assertIn(x["url"], hashes)
            self.assertIn(x["gguf"], mgr)
        for key in ("arabic_waraqa_json", "arabic_waraqa_hocr", "hebrew_heocr_crnn_json",
                    "hebrew_heocr_crnn_hocr", "uvdoc_flatten"):
            self.assertIn(key, m["pipeline_commands"])
        self.assertIn("--ocr-engine waraqa", m["pipeline_commands"]["arabic_waraqa_json"])
        self.assertIn("CRISPEMBED_HEOCR_CRNN_OCR=1", m["pipeline_commands"]["hebrew_heocr_crnn_json"])

    def test_builder_is_bounded(self):
        b = text("tools/build_page_pipeline_manifest.py")
        for key in ("CONNECT_TIMEOUT", "READ_TIMEOUT", "API_TRIES", "RENDER_TRIES",
                    "page-budget", "render-cache", "excluded_pages", "render_verification",
                    "deadline", "retry"):
            self.assertIn(key, b)
        self.assertNotIn("timeout=60", b)

    def test_orchestrator_waraqa_stage(self):
        oc = text("src/ocr_orchestrator.cpp")
        self.assertIn("case engine::waraqa:", oc)
        self.assertIn("waraqa engine requires CRISPEMBED_WARAQA_OCR=1", oc)
        self.assertIn("waraqa_ocr_recognize", oc)
        self.assertIn("heocr stage missing models (model_a=det, model_b=heocr)", oc)


class PagePipelineScoring(unittest.TestCase):
    def _module(self):
        spec = importlib.util.spec_from_file_location("bench_page_pipeline",
                                                      ROOT / "tools/bench_page_pipeline.py")
        if spec is None or spec.loader is None:
            self.fail("cannot load tools/bench_page_pipeline.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_normalizers_match_line_panels(self):
        mod = self._module()
        w = mod._load_module("bench_waraqa_panel_ref", "tools/bench_waraqa_panel.py")
        h = mod._load_module("bench_heocr_crnn_panel_ref", "tools/bench_heocr_crnn_panel.py")
        ar = "رمَضَانَ، وَتَحُجَّ الْبَيْتَ"
        he = "גַּם לֶקֶט הַצְּבִי, אֲשֶׁר"
        for variant in ("raw", "norm"):
            self.assertEqual(mod.norm_ar(ar, variant), w.normalize(ar, "raw" if variant == "raw" else "nfkc_nomarks_nopunct"))
        self.assertEqual(mod.norm_he(he, "raw"), he.strip())
        self.assertEqual(mod.norm_he(he, "norm"), h.normalize(he, strip_marks=True))

    def test_scoring_math(self):
        mod = self._module()
        m, pp = mod.score_pairs([("abc", "abc"), ("abd", "abc")], lambda t, v: t, "raw")
        self.assertEqual(m["exact"], 1)
        self.assertEqual(m["char_edits"], 1)
        self.assertEqual(m["ref_chars"], 6)
        self.assertAlmostEqual(m["cer_micro"], 1 / 6)
        self.assertAlmostEqual(m["cer_macro"], 1 / 6)
        self.assertFalse(pp[1]["exact"])
        m_lines, _ = mod.score_lines([("abcd", "abce")], lambda t, v: t, "raw")
        self.assertAlmostEqual(m_lines["wer_micro"], 1.0)


class PagePipelineReceipts(unittest.TestCase):
    def test_receipts_and_predictions(self):
        manifest = load(MANIFEST)
        by_id = {p["id"]: p for p in manifest["pages"]}
        for key, (receipt_file, pred_file, n_pages, lang) in RECEIPTS.items():
            r = load(f"{RES}/{receipt_file}")
            self.assertEqual(r["pages"], n_pages, receipt_file)
            self.assertRegex(r["binary_sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(r["detector"]["sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(r["recognizer"]["sha256"], r"^[0-9a-f]{64}$")
            self.assertIn("--ocr-pipeline", r["commands"]["json"])
            for variant in ("raw", "norm"):
                for k in ("cer_micro", "cer_macro", "wer_micro", "wer_macro", "exact", "exact_rate"):
                    self.assertIn(k, r[variant])
                self.assertGreaterEqual(r[variant]["cer_micro"], 0.0)
                self.assertLessEqual(r[variant]["cer_micro"], 1.5)
            self.assertEqual(len(r["per_page"]), n_pages)
            self.assertEqual(sum(1 for p in r["per_page"] if p["ok"]), n_pages)
            self.assertEqual(r["line_counts"]["gt_lines"],
                             sum(len(by_id[p["id"]]["gt_lines"]) for p in r["per_page"]))
            for p in r["per_page"]:
                self.assertEqual(p["gt_lines"], len(by_id[p["id"]]["gt_lines"]))
                self.assertIsNotNone(p["detected_regions"])
                self.assertGreaterEqual(p["missing_lines_lower_bound"], 0)
                self.assertEqual(by_id[p["id"]]["lang"], lang)
            if key != "he-heocr-handwriting-v14-f16":
                self.assertIsNotNone(r["line_panel_comparison"]["all_lines"], key)
            pred = load(f"{RES}/{pred_file}")
            self.assertEqual(len(pred["pages"]), n_pages)
            for pp in pred["pages"]:
                self.assertIn(pp["id"], by_id)
                self.assertEqual(len(pp["gt_lines"]), len(by_id[pp["id"]]["gt_lines"]))
                self.assertIsInstance(pp["predicted_lines"], list)
                self.assertIsInstance(pp["boxes"], list)
                self.assertIn("--ocr-pipeline", pp["json_cmd"])
            if key == "he-heocr-handwriting-v14-f16":
                self.assertTrue(all(pp["id"] in ("he-seligman-p005", "he-agadat-p001", "he-agadat-p004")
                                    for pp in r["per_page"]))

    def test_uvdoc_ablation_receipt(self):
        d = load(f"{RES}/uvdoc-flatten-ablation.json")
        self.assertRegex(d["binary_sha256"], r"^[0-9a-f]{64}$")
        self.assertGreaterEqual(len(d["pages"]), 1)
        for p in d["pages"]:
            self.assertEqual(p["flatten_rc"], 0)
            self.assertRegex(p["flat_png_sha256"], r"^[0-9a-f]{64}$")
            self.assertIn("--flatten-page", p["flatten_cmd"])
            self.assertIn("--ocr-engine waraqa", p["json_cmd"])
            self.assertTrue(p["ok"], p.get("error"))
            self.assertIsNotNone(p["n_regions"])

    def test_summary_matches_receipts(self):
        s = load(f"{RES}/summary.json")
        self.assertEqual(s["manifest"], MANIFEST)
        for key, (receipt_file, _, _, _) in RECEIPTS.items():
            r = load(f"{RES}/{receipt_file}")
            row = s["engines"][key]
            self.assertEqual(row["receipt"], f"{RES}/{receipt_file}")
            self.assertEqual(row["pages"], r["pages"])
            for variant in ("raw", "norm"):
                self.assertAlmostEqual(row[variant]["cer_micro"], r[variant]["cer_micro"])
                self.assertAlmostEqual(row[variant]["cer_macro"], r[variant]["cer_macro"])
                self.assertAlmostEqual(row[variant]["wer_micro"], r[variant]["wer_micro"])
                self.assertEqual(row[variant]["exact"], r[variant]["exact"])
        self.assertIn("line_panel", s)

    def test_docs_and_plan(self):
        doc = text("docs/page-pipeline-eval.md")
        for key in (MANIFEST, "page-cer-ar-waraqa-f16.json", "page-cer-he-heocr-crnn-print-f16.json",
                    "uvdoc-flatten-ablation.json", "summary.json", "--ocr-pipeline",
                    "--flatten-page", "Limits"):
            self.assertIn(key, doc)
        self.assertIn("page-pipeline", text("PLAN.md"))
        self.assertIn("Page-level OCR pipeline", text("HISTORY.md"))


if __name__ == "__main__":
    unittest.main()
