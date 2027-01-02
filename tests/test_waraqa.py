"""Offline wiring checks for the Waraqa v1 Arabic line OCR engine."""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]


def text(path):
    return (ROOT / path).read_text()


class WaraqaWiring(unittest.TestCase):
    def test_stage_selector(self):
        for path, snippet in {
            "src/crispembed.h": "#define CRISPEMBED_OCR_ENGINE_WARAQA 28",
            "crispembed-sys/src/lib.rs": "CRISPEMBED_OCR_ENGINE_WARAQA: c_int = 28;",
            "crispembed/src/lib.rs": "OCR_ENGINE_WARAQA: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_WARAQA;",
            "python/crispembed/_binding.py": "OCR_ENGINE_WARAQA = 28",
            "python/crispembed/__init__.py": '"OCR_ENGINE_WARAQA"',
            "flutter/crispembed/lib/src/crispembed.dart": "crispOcrEngineWaraqa = 28;",
            "examples/cli/main.cpp": 'if (n == "waraqa") return 28;',
            "examples/server/server.cpp": 'if (n == "waraqa") return 28;',
        }.items():
            self.assertIn(snippet, text(path), path)

    def test_registry_and_gate(self):
        mgr = text("examples/cli/model_mgr.cpp")
        rev = "4576dd702241ac12a2798625b6d1be7d503b165a"
        pins = {
            "waraqa-v1-f16.gguf": "1b3fe9b757cadb7996ff38247fa87a16c5fac4dcf2d0a72159d4089c755821d2",
            "waraqa-v1-q6_k.gguf": "9ce8cb38b79421045fed2b86b94e04ec5345cf785068613fe1e4eb3df4dd1a8c",
            "waraqa-v1-q8_0.gguf": "a75689af86b134f382f572e6da9294d8fe94cb4fc162a4030cef1024dae22f58",
        }
        aliases = {"waraqa-v1": "waraqa-v1-f16.gguf"}
        for kind in ("f16", "q6_k", "q8_0"):
            aliases["waraqa-v1-" + kind] = "waraqa-v1-" + kind + ".gguf"
        header = text("examples/cli/model_hashes.h")
        base = f"https://huggingface.co/cstr/waraqa-v1-GGUF/resolve/{rev}/"
        for alias, filename in aliases.items():
            self.assertIn(f'{{ "{alias}", "{filename}"', mgr)
            url = base + filename
            self.assertIn(f'"{base}"\n      "{filename}"', mgr)
            self.assertIn(f'{{ "{url}",\n      "{pins[filename]}" }},', header)
        q4_rev = "396c526824f4e2b4c202c8ed1a35a2a766577039"
        q4_sha = "eefaa3a0822f410e04893da11f5b13df117f819597b7cda412611e7096c578ff"
        self.assertIn('{ "waraqa-v1-q4_k", "waraqa-v1-q4_k.gguf"', mgr)
        q4_base = f"https://huggingface.co/cstr/waraqa-v1-GGUF/resolve/{q4_rev}/"
        self.assertIn(f'"{q4_base}"\n      "waraqa-v1-q4_k.gguf"', mgr)
        self.assertIn(f'{{ "{q4_base}waraqa-v1-q4_k.gguf",\n      "{q4_sha}" }},', header)
        self.assertIn("CRISPEMBED_WARAQA_OCR", text("src/crispembed.cpp") + text("examples/cli/main.cpp"))
        arch = text("src/crispembed.cpp")
        self.assertIn('if (arch == "waraqa") return OCR_MODEL_WARAQA;', arch)
        self.assertIn("waraqa_ocr_init(path, n_threads)", arch)

    def test_publish_record(self):
        import json
        record = json.loads(text("tests/results/waraqa/20261231/publish.json"))
        self.assertEqual(record["destination"], "cstr/waraqa-v1-GGUF")
        self.assertRegex(record["hub_revision"], r"^[0-9a-f]{40}$")
        mgr = text("examples/cli/model_mgr.cpp")
        header = text("examples/cli/model_hashes.h")
        for row in record["files"].values():
            url = f'https://huggingface.co/{record["destination"]}/resolve/{record["hub_revision"]}/{row["filename"]}'
            self.assertIn(f'"{row["filename"]}"', mgr)
            self.assertIn(f'{{ "{url}",\n      "{row["sha256"]}" }},', header)

    def test_converter_contract(self):
        converter = text("models/convert-waraqa-to-gguf.py")
        for key in ("waraqa.alphabet", "waraqa.line_height", "waraqa.max_width"):
            self.assertIn(key, converter)
        self.assertIn("--parity-image", converter)
        self.assertIn("class 0 = blank", converter)

    def test_runtime_contract(self):
        runtime = text("src/waraqa_ocr.cpp")
        for key in ("CRISPEMBED_WARAQA_BENCH", "waraqa_ocr_logical_from_visual", "kResizeCoefBits"):
            self.assertIn(key, runtime)
        header = text("src/waraqa_ocr.h")
        for fn in ("waraqa_ocr_init", "waraqa_ocr_free", "waraqa_ocr_recognize",
                   "waraqa_ocr_recognize_gray", "waraqa_ocr_last_confidence",
                   "waraqa_ocr_logical_from_visual"):
            self.assertIn(fn, header)
        self.assertIsNone(re.search(r"waraqa[_-]?debug", runtime, re.I))

    def test_diff_harness(self):
        runtime = text("src/waraqa_ocr.cpp")
        self.assertIn('#include "crispembed_diff.h"', runtime)
        self.assertIn("waraqa_ocr_diff(", runtime)
        self.assertIn('stage(gelu(conv(x, "stem.0.weight", "stem.0.bias", 2, 2)), "waraqa.stem0")', runtime)
        self.assertIn("ln + \"ffn_gelu\"", runtime)
        header = text("src/waraqa_ocr.h")
        self.assertIn("int waraqa_ocr_diff(waraqa_ocr_context * ctx, const char * ref_path);", header)
        cmake = text("CMakeLists.txt")
        self.assertIn("add_executable(test-waraqa-diff tests/test_waraqa_diff.cpp)", cmake)
        dumper = text("tools/dump_waraqa_reference.py")
        for key in ("onnxruntime", "waraqa.decoded", "waraqa.visual", "l{i}_ffn_gelu", "final_norm", "pos_add"):
            self.assertIn(key, dumper)
        doc = text("docs/waraqa-ocr.md")
        for key in ("crispembed-diff", "crispembed-quantize", "quant-sweep.json", "argmax"):
            self.assertIn(key, doc)
        self.assertTrue((ROOT / "tests/results/waraqa/20261231/quant-sweep.json").exists())

    def test_env_docs(self):
        env = text("docs/environment-variables.md")
        for name in ("CRISPEMBED_WARAQA_OCR", "CRISPEMBED_WARAQA_BENCH"):
            self.assertIn(name, env)


class WaraqaPanel(unittest.TestCase):
    RES = "tests/results/waraqa/20270101"
    CROPS = "tests/data/waraqa-panel"
    RECEIPTS = {
        "waraqa-v1-f16": "cer-panel-f16.json",
        "waraqa-v1-q6_k": "cer-panel-q6_k.json",
        "waraqa-v1-q8_0": "cer-panel-q8_0.json",
        "tesseract-lstm-ara": "cer-panel-tesseract-ara.json",
        "qari-ocr-0.2.2.1-vl-2b-instruct": "cer-panel-qari-0.2.2.1.json",
        "qari-ocr-v0.3-vl-2b-instruct": "cer-panel-qari-v0.3.json",
    }
    VARIANTS = ("raw", "nfkc", "nfkc_nopunct", "nfkc_nomarks", "nfkc_nomarks_nopunct",
                "nfkc_nomarks_nopunct_nospace")

    def manifest(self):
        import json
        return json.loads(text(f"{self.RES}/manifest.json"))

    def test_panel_manifest_frozen(self):
        import hashlib
        m = self.manifest()
        self.assertEqual(m["label"], "wikisource-arabic-print-3books-v1")
        self.assertEqual(m["counts"], {"pages": 9, "books": 3, "lines": 185,
                                       "lines_by_book": {"riyad": 152, "araa": 25, "adab": 8}})
        self.assertEqual(len(m["pages"]), 9)
        self.assertEqual(len(m["rows"]), 185)
        ids = [r["id"] for r in m["rows"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual({p["book"] for p in m["pages"]}, {"riyad", "araa", "adab"})
        for src in m["sources"]:
            self.assertIn("Public domain", src["file_licence"])
            self.assertIn("CC-BY-SA-4.0", src["page_text_licence"])
            self.assertRegex(src["file_sha1"], r"^[0-9a-f]{40}$")
        for p in m["pages"]:
            self.assertRegex(p["page_title"], r"^صفحة:.+/\d+$")
            self.assertGreaterEqual(p["quality"], 3)
            self.assertRegex(p["revid"].__str__(), r"^\d+$")
            self.assertRegex(p["render_sha256"], r"^[0-9a-f]{64}$")
            self.assertIn("upload.wikimedia.org", p["render_url"])
            self.assertEqual(p["gt_lines"], p["lines"])
            self.assertEqual(p["gt_lines"], p["detected_bands"])
        for r in m["rows"]:
            self.assertRegex(r["id"], r"^(riyad|araa|adab)-p\d+-l\d+$")
            self.assertGreaterEqual(r["quality"], 3)
            self.assertRegex(r["crop_sha256"], r"^[0-9a-f]{64}$")
            crop = ROOT / self.CROPS / r["file"]
            self.assertTrue(crop.exists(), r["file"])
            self.assertEqual(hashlib.sha256(crop.read_bytes()).hexdigest(), r["crop_sha256"], r["file"])
            self.assertEqual(len(r["crop_box"]), 4)
            self.assertTrue(r["text"].strip())
        self.assertGreaterEqual(len(m["rejected_pages"]), 8)

    def test_panel_marks_and_script_coverage(self):
        m = self.manifest()
        alltext = "\n".join(r["text"] for r in m["rows"])
        self.assertGreater(sum(1 for c in alltext if "\u064b" <= c <= "\u0652"), 3000)
        self.assertGreaterEqual(sum(1 for c in alltext if c in "\ufd3e\ufd3f"), 2)
        self.assertIn("\u0670", alltext)
        self.assertIn("\ufdfa", alltext)
        self.assertGreater(sum(1 for c in alltext if "\u0660" <= c <= "\u0669"), 100)
        self.assertEqual(sum(1 for c in alltext if c.isascii() and c.isalpha()), 0)

    def test_bench_normalization_and_scoring(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("bench_waraqa_panel", ROOT / "tools/bench_waraqa_panel.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        s = "كتابٌ ﴿٢﴾ ١٢٣!"
        self.assertEqual(mod.normalize(s, "raw"), s)
        self.assertEqual(mod.normalize(s, "nfkc"), s)
        self.assertEqual(mod.normalize(s, "nfkc_nopunct"), "كتابٌ ٢ ١٢٣")
        self.assertEqual(mod.normalize(s, "nfkc_nomarks"), "كتاب ٢ ١٢٣!")
        self.assertEqual(mod.normalize(s, "nfkc_nomarks_nopunct"), "كتاب ٢ ١٢٣")
        self.assertEqual(mod.normalize(s, "nfkc_nomarks_nopunct_nospace"), "كتاب٢١٢٣")
        self.assertEqual(mod.normalize("a\u200fb", "raw"), "a\u200fb")
        self.assertEqual(mod.normalize("a\u200fb", "nfkc"), "ab")
        self.assertEqual(mod.lev(list("abc"), list("abd")), 1)
        sc = mod.score([("abc", "abd")], "raw")
        self.assertEqual(sc["char_edits"], 1)
        self.assertEqual(sc["ref_chars"], 3)
        self.assertAlmostEqual(sc["cer_micro"], 1 / 3)
        self.assertEqual(sc["exact"], 0)

    def test_panel_receipts(self):
        import json
        for label, fname in self.RECEIPTS.items():
            d = json.loads(text(f"{self.RES}/{fname}"))
            self.assertEqual(d["label"], label)
            self.assertEqual(d["lines"], 185)
            self.assertEqual(len(d["per_line"]), 185)
            self.assertEqual(d["raw"], d["variants"]["raw"])
            self.assertEqual(d["norm"], d["variants"]["nfkc_nomarks_nopunct"])
            for v in self.VARIANTS:
                self.assertIn(v, d["variants"])
                s = d["variants"][v]
                for k in ("lines", "exact", "exact_rate", "char_edits", "ref_chars", "cer_micro", "cer_macro",
                          "word_edits", "ref_words", "wer_micro", "wer_macro"):
                    self.assertIn(k, s, (label, v, k))
                self.assertEqual(s["lines"], 185)
                self.assertGreaterEqual(s["cer_micro"], 0.0)
                self.assertLessEqual(s["cer_micro"], 1.0)
            exact = sum(1 for r in d["per_line"] if r["hyp"] == r["ref"])
            self.assertEqual(exact, d["variants"]["raw"]["exact"])
            self.assertEqual(sum(1 for r in d["per_line"] if r["book"] == "riyad"), 152)
            self.assertGreater(d["timing"]["mean_ms_per_line"], 0.0)
            self.assertEqual(sorted(d["by_book"]), ["adab", "araa", "riyad"])
            if label.startswith("waraqa"):
                self.assertIn("confidence", d)
                self.assertEqual(d["confidence"]["n"], 185)
                self.assertRegex(d["engine"]["model_sha256"], r"^[0-9a-f]{64}$")
            elif label.startswith("qari"):
                self.assertEqual(d["engine"]["engine"], "qari")
                self.assertTrue(d["engine"]["model"].startswith("NAMAA-Space/Qari-OCR-"))
                self.assertRegex(d["engine"]["repo_revision"], r"^[0-9a-f]{40}$")
                self.assertIn("Do not hallucinate", d["engine"]["prompt"])
                self.assertEqual(d["engine"]["max_new_tokens"], 2000)
                self.assertNotIn("confidence", d)
                for row in d["per_line"]:
                    self.assertGreater(row["wall_ms"], 0.0)
                    self.assertIn("generated_tokens", row)
            else:
                self.assertEqual(d["engine"]["lang"], "ara")
                self.assertEqual(d["engine"]["psm"], 13)
                self.assertNotIn("confidence", d)

    def test_panel_summary(self):
        import json
        s = json.loads(text(f"{self.RES}/panel-summary.json"))
        self.assertEqual(s["label"], "wikisource-arabic-print-3books-v1")
        self.assertEqual(s["lines"], 185)
        self.assertEqual(s["pages"], 9)
        self.assertEqual(s["lines_by_book"], {"riyad": 152, "araa": 25, "adab": 8})
        self.assertGreater(s["coverage"]["tashkeel_064b_0652"], 3000)
        self.assertGreaterEqual(s["coverage"]["ornate_quran_brackets"], 2)
        self.assertEqual([m["id"] for m in s["models"]],
                         ["waraqa-v1-f16", "waraqa-v1-q6_k", "waraqa-v1-q8_0", "tesseract-lstm-ara",
                          "qari-ocr-0.2.2.1-vl-2b-instruct", "qari-ocr-v0.3-vl-2b-instruct",
                          "waraqa-v1-q4_k", "waraqa-v1-q4_0", "waraqa-v1-iq4_nl"])
        for m in s["models"]:
            self.assertTrue((ROOT / m["receipt"]).exists())
            d = json.loads(text(m["receipt"]))
            for v in self.VARIANTS:
                self.assertAlmostEqual(m["variants"][v]["cer_micro"], d["variants"][v]["cer_micro"])
                self.assertAlmostEqual(m["variants"][v]["wer_micro"], d["variants"][v]["wer_micro"])


class WaraqaPanelV2(unittest.TestCase):
    RES = "tests/results/waraqa/20270101-v2"
    CROPS = "tests/data/waraqa-panel-v2"
    RECEIPTS = {
        "waraqa-v1-f16": "cer-panel-f16.json",
        "waraqa-v1-q6_k": "cer-panel-q6_k.json",
        "waraqa-v1-q8_0": "cer-panel-q8_0.json",
        "waraqa-v1-q4_k": "cer-panel-q4_k.json",
        "tesseract-lstm-ara": "cer-panel-tesseract-ara.json",
    }
    VARIANTS = ("raw", "nfkc", "nfkc_nopunct", "nfkc_nomarks", "nfkc_nomarks_nopunct",
                "nfkc_nomarks_nopunct_nospace")
    BOOKS = {"rum": 173, "mudh": 240, "damaa": 90, "tijan": 45}

    def manifest(self):
        import json
        return json.loads(text(f"{self.RES}/manifest.json"))

    def test_extended_manifest_frozen(self):
        import hashlib
        m = self.manifest()
        self.assertEqual(m["label"], "wikisource-arabic-print-extended-v2")
        self.assertEqual(m["counts"], {"pages": 29, "books": 4, "lines": 548,
                                       "lines_by_book": self.BOOKS,
                                       "pages_by_book": {"rum": 8, "mudh": 11, "damaa": 8, "tijan": 2}})
        self.assertEqual(len(m["pages"]), 29)
        self.assertEqual(len(m["rows"]), 548)
        ids = [r["id"] for r in m["rows"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual({p["book"] for p in m["pages"]}, set(self.BOOKS))
        self.assertEqual(m["relation_to_v1"]["label"], "wikisource-arabic-print-3books-v1")
        self.assertEqual(m["relation_to_v1"]["overlap_pages"], 0)
        self.assertTrue((ROOT / "tests/results/waraqa/20270101/manifest.json").exists())
        for src in m["sources"]:
            self.assertIn("Public domain", src["file_licence"])
            self.assertIn("CC-BY-SA-4.0", src["page_text_licence"])
            self.assertRegex(src["file_sha1"], r"^[0-9a-f]{40}$")
            self.assertTrue(src["file_url"].startswith("https://upload.wikimedia.org/"))
            self.assertTrue(src["page_titles"])
        for p in m["pages"]:
            self.assertRegex(p["page_title"], r"^صفحة:.+/\d+$")
            self.assertGreaterEqual(p["quality"], 3)
            self.assertRegex(str(p["revid"]), r"^\d+$")
            self.assertRegex(p["render_sha256"], r"^[0-9a-f]{64}$")
            self.assertIn("wikimedia.org", p["render_url"])
            self.assertIn(f"page{p['page_number']}-1280px", p["render_url"])
            self.assertEqual(p["gt_lines"], p["lines"])
            self.assertEqual(p["gt_lines"], p["detected_bands"])
            self.assertGreaterEqual(p["spot_check"]["paired_better"], 4)
        for r in m["rows"]:
            self.assertRegex(r["id"], r"^(rum|mudh|damaa|tijan)-p\d+-l\d+$")
            self.assertGreaterEqual(r["quality"], 3)
            self.assertRegex(r["crop_sha256"], r"^[0-9a-f]{64}$")
            crop = ROOT / self.CROPS / r["file"]
            self.assertTrue(crop.exists(), r["file"])
            self.assertEqual(hashlib.sha256(crop.read_bytes()).hexdigest(), r["crop_sha256"], r["file"])
            self.assertEqual(len(r["crop_box"]), 4)
            self.assertTrue(r["text"].strip())
        self.assertEqual(len(list((ROOT / self.CROPS).glob("*.png"))), 548)
        self.assertGreaterEqual(len(m["rejected_pages"]), 200)
        reasons = {r["reason"] for r in m["rejected_pages"]}
        self.assertTrue(any("line count mismatch" in x for x in reasons))
        self.assertTrue(any("spot check failed" in x for x in reasons))
        self.assertTrue(any("quality level below 3" in x for x in reasons))

    def test_extended_coverage(self):
        m = self.manifest()
        alltext = "\n".join(r["text"] for r in m["rows"])
        cov = m["coverage"]
        self.assertEqual(cov["chars"], len(alltext))
        self.assertGreater(cov["arabic_letters"], 24000)
        self.assertGreater(cov["arabic_indic_digits"], 100)
        self.assertGreater(cov["tashkeel_064b_0652"], 300)
        self.assertGreater(sum(1 for c in alltext if c in "،؛؟.,:;!?"), 300)
        # U+06D6..U+06ED Quranic marks are a documented open gate: the extended panel
        # records the census and contains none (no quality>=3 page pairs line-for-line).
        self.assertEqual(cov["quranic_marks_06d6_06ed"], 0)
        self.assertEqual(sum(1 for c in alltext if "\u06d6" <= c <= "\u06ed"), 0)
        self.assertEqual(cov["latin_letters"], 0)
        self.assertEqual({r["book_group"] for r in m["rows"]}, {"modern", "classical"})
        self.assertEqual(sum(1 for r in m["rows"] if r["book_group"] == "modern"), 503)

    def test_extended_receipts(self):
        import json
        for label, fname in self.RECEIPTS.items():
            d = json.loads(text(f"{self.RES}/{fname}"))
            self.assertEqual(d["label"], label)
            self.assertEqual(d["lines"], 548)
            self.assertEqual(len(d["per_line"]), 548)
            self.assertEqual(d["raw"], d["variants"]["raw"])
            self.assertEqual(d["norm"], d["variants"]["nfkc_nomarks_nopunct"])
            for v in self.VARIANTS:
                self.assertIn(v, d["variants"])
                s = d["variants"][v]
                for k in ("lines", "exact", "exact_rate", "char_edits", "ref_chars", "cer_micro", "cer_macro",
                          "word_edits", "ref_words", "wer_micro", "wer_macro"):
                    self.assertIn(k, s, (label, v, k))
                self.assertEqual(s["lines"], 548)
                self.assertGreaterEqual(s["cer_micro"], 0.0)
                self.assertLessEqual(s["cer_micro"], 1.0)
            exact = sum(1 for r in d["per_line"] if r["hyp"] == r["ref"])
            self.assertEqual(exact, d["variants"]["raw"]["exact"])
            self.assertEqual(sorted(d["by_book"]), ["damaa", "mudh", "rum", "tijan"])
            for b, n in self.BOOKS.items():
                self.assertEqual(d["by_book"][b]["raw"]["lines"], n)
            self.assertGreater(d["timing"]["mean_ms_per_line"], 0.0)
            if label.startswith("waraqa"):
                self.assertIn("confidence", d)
                self.assertEqual(d["confidence"]["n"], 548)
                self.assertRegex(d["engine"]["model_sha256"], r"^[0-9a-f]{64}$")
                self.assertEqual(d["engine"]["engine"], "waraqa")
            else:
                self.assertEqual(d["engine"]["lang"], "ara")
                self.assertEqual(d["engine"]["psm"], 13)
                self.assertNotIn("confidence", d)

    def test_extended_summary(self):
        import json
        s = json.loads(text(f"{self.RES}/panel-summary.json"))
        self.assertEqual(s["label"], "wikisource-arabic-print-extended-v2")
        self.assertEqual(s["lines"], 548)
        self.assertEqual(s["pages"], 29)
        self.assertEqual(s["books"], 4)
        self.assertEqual(s["lines_by_book"], self.BOOKS)
        self.assertEqual(s["crops"], self.CROPS)
        self.assertEqual(s["coverage"]["quranic_marks_06d6_06ed"], 0)
        self.assertEqual([m["id"] for m in s["models"]],
                         ["waraqa-v1-f16", "waraqa-v1-q6_k", "waraqa-v1-q8_0", "waraqa-v1-q4_k",
                          "tesseract-lstm-ara"])
        for m in s["models"]:
            self.assertTrue((ROOT / m["receipt"]).exists())
            d = json.loads(text(m["receipt"]))
            for v in self.VARIANTS:
                self.assertAlmostEqual(m["variants"][v]["cer_micro"], d["variants"][v]["cer_micro"])
                self.assertAlmostEqual(m["variants"][v]["wer_micro"], d["variants"][v]["wer_micro"])

    def test_extended_doc_section(self):
        doc = text("docs/waraqa-ocr.md")
        for key in ("wikisource-arabic-print-extended-v2", "20270101-v2", "waraqa-panel-v2",
                    "U+06D6..U+06ED", "extended"):
            self.assertIn(key, doc)


class WaraqaMarksPanel(unittest.TestCase):
    RES = "tests/results/waraqa/20270101-marks"
    CROPS = "tests/data/waraqa-panel-marks"
    RECEIPTS = {
        "waraqa-v1-f16": "cer-panel-f16.json",
        "waraqa-v1-q6_k": "cer-panel-q6_k.json",
        "waraqa-v1-q8_0": "cer-panel-q8_0.json",
        "waraqa-v1-q4_k": "cer-panel-q4_k.json",
        "tesseract-lstm-ara": "cer-panel-tesseract-ara.json",
    }
    VARIANTS = ("raw", "nfkc", "nfkc_nopunct", "nfkc_nomarks", "nfkc_nomarks_nopunct",
                "nfkc_nomarks_nopunct_nospace")
    MARKS = [chr(cp) for cp in range(0x06D6, 0x06EE)]

    def manifest(self):
        import json
        return json.loads(text(f"{self.RES}/manifest.json"))

    def test_marks_manifest_frozen(self):
        import hashlib
        import json
        import struct
        m = self.manifest()
        self.assertEqual(m["label"], "synthetic-quranic-marks-minimal-pairs-v1")
        self.assertTrue(m["synthetic"])
        self.assertEqual(m["counts"]["base_lines"], 50)
        self.assertEqual(m["counts"]["lines"], 100)
        self.assertEqual(m["counts"]["variants"], {"clean": 50, "marked": 50})
        self.assertEqual(m["counts"]["marks_inserted_total"], 200)
        self.assertEqual(m["counts"]["marks_distinct_codepoints"], 24)
        self.assertEqual(m["counts"]["lines_by_book"],
                         {"riyad": 5, "araa": 10, "adab": 5, "rum": 8, "mudh": 9,
                          "damaa": 7, "tijan": 6})
        self.assertEqual(m["counts"]["lines_by_source_panel"],
                         {"wikisource-arabic-print-3books-v1": 20,
                          "wikisource-arabic-print-extended-v2": 30})
        self.assertIn("CC-BY-SA-4.0", m["licence"])
        self.assertIn("insertion_rules", m)
        self.assertIn("glyph_verification", m)
        self.assertEqual(len(m["base_rows"]), 50)
        self.assertEqual(len(m["rows"]), 100)
        ids = [r["id"] for r in m["rows"]]
        self.assertEqual(len(ids), len(set(ids)))
        markset = set(self.MARKS)
        base_by_id = {}
        for b in m["base_rows"]:
            base_by_id[b["base_id"]] = b
            self.assertIn(b["source_panel"],
                          ("wikisource-arabic-print-3books-v1", "wikisource-arabic-print-extended-v2"))
            self.assertTrue((ROOT / b["source_manifest"]).exists())
            self.assertGreaterEqual(b["quality"], 3)
            self.assertRegex(str(b["pageid"]), r"^\d+$")
            self.assertRegex(str(b["revid"]), r"^\d+$")
            self.assertRegex(b["page_title"], r"^صفحة:.+/\d+$")
            self.assertEqual(set(b["source_text"]) & markset, set())
            self.assertEqual(sum(1 for c in b["marked_text"] if c in markset), 4)
            self.assertEqual(len(b["inserted_marks"]), 4)
            self.assertEqual(hashlib.sha256(b["source_text"].encode("utf-8")).hexdigest(),
                             b["source_text_sha256"])
            self.assertEqual(hashlib.sha256(b["marked_text"].encode("utf-8")).hexdigest(),
                             b["marked_text_sha256"])
            for rec in b["inserted_marks"]:
                self.assertIn(rec["codepoint"], {f"U+{ord(c):04X}" for c in self.MARKS})
                self.assertEqual(b["marked_text"][rec["marked_offset"]], rec["mark"])
                self.assertIn("word", rec)
                self.assertIn("base_offset", rec)
        self.assertEqual(len(list((ROOT / self.CROPS).glob("*.png"))), 100)
        variants = {"clean": 0, "marked": 0}
        by_base_variant = {}
        for r in m["rows"]:
            self.assertRegex(r["id"], r"-(clean|marked)$")
            self.assertIn(r["variant"], ("clean", "marked"))
            variants[r["variant"]] += 1
            b = base_by_id[r["base_id"]]
            self.assertEqual(r["page_title"], b["page_title"])
            self.assertEqual(r["revid"], b["revid"])
            self.assertEqual(r["quality"], b["quality"])
            self.assertEqual(r["base_text"], b["source_text"])
            self.assertEqual(hashlib.sha256(r["text"].encode("utf-8")).hexdigest(), r["text_sha256"])
            if r["variant"] == "clean":
                self.assertEqual(r["text"], r["base_text"])
                self.assertEqual(r["mark_count"], 0)
                self.assertEqual(r["inserted_marks"], [])
            else:
                self.assertEqual(r["text"], b["marked_text"])
                self.assertEqual(r["mark_count"], 4)
                self.assertEqual(len(r["inserted_marks"]), 4)
            crop = ROOT / self.CROPS / r["file"]
            data = crop.read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), r["crop_sha256"], r["file"])
            self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
            w, h = struct.unpack(">II", data[16:24])
            self.assertEqual([w, h], r["crop_size"])
            self.assertEqual(r["crop_box"], [0, 0, w, h])
            by_base_variant.setdefault(r["base_id"], set()).add(r["variant"])
        self.assertEqual(variants, {"clean": 50, "marked": 50})
        self.assertTrue(all(v == {"clean", "marked"} for v in by_base_variant.values()))

    def test_marks_glyph_verification_and_alphabet(self):
        import json
        m = self.manifest()
        gv = m["glyph_verification"]
        self.assertEqual(gv["chosen_font"], "GeezaPro")
        self.assertEqual(gv["marks_checked"], 24)
        self.assertEqual(gv["marks_drawable"], 24)
        self.assertEqual(gv["undrawable_marks"], [])
        self.assertEqual(len(gv["per_mark"]), 24)
        for cp in range(0x06D6, 0x06EE):
            key = f"U+{cp:04X}"
            self.assertIn(key, gv["per_mark"])
            info = gv["per_mark"][key]
            self.assertTrue(info["drawable"], key)
            self.assertTrue(info["cmap_present"], key)
            self.assertGreater(info["pixel_diff_px"], 0, key)
            self.assertIn("in_waraqa_alphabet", info)
        cov = m["coverage"]
        self.assertEqual(cov["base_text_has_06d6_06ed"], 0)
        self.assertEqual(len(cov["marks_by_codepoint"]), 24)
        self.assertEqual(sum(v["inserted_count"] for v in cov["marks_by_codepoint"].values()), 200)
        for v in cov["marks_by_codepoint"].values():
            self.assertIn(v["inserted_count"], (8, 9))
            self.assertTrue(v["glyph_drawable"])
        self.assertEqual(cov["marks_in_waraqa_alphabet"],
                         ["U+06DD", "U+06DE", "U+06DF", "U+06E1", "U+06E5", "U+06E6", "U+06E9"])
        self.assertEqual(len(cov["marks_not_in_waraqa_alphabet"]), 17)
        fc = gv["fonts_checked"]
        self.assertEqual(fc["GeezaPro"]["cmap_marks_present"], 24)
        self.assertEqual(fc["GeezaPro"]["pixel_diff_drawable"], 24)
        self.assertEqual(fc["GeezaPro"]["undrawable"], [])
        self.assertEqual(fc["SFArabic"]["cmap_marks_present"], 24)
        self.assertEqual(fc["SFArabic"]["pixel_diff_drawable"], 24)
        self.assertEqual(fc["ArialHB"]["cmap_marks_present"], 0)
        self.assertEqual(len(fc["ArialHB"]["undrawable"]), 24)

    def test_marks_real_source_search_receipt(self):
        import json
        r = json.loads(text(f"{self.RES}/real-source-search.json"))
        self.assertEqual(r["outcome"].split(":")[0], "negative")
        self.assertEqual(r["queries"][0]["observed_totalhits"], 108)
        self.assertEqual(r["queries"][0]["quality_ge3_pages"], 73)
        self.assertEqual(r["queries"][0]["quality_ge3_books"], 27)
        self.assertGreaterEqual(r["queries"][0]["wikitext_marks_quality_ge3_total"], 1000)
        titles = {p["page_title"] for p in r["queries"][1]["candidate_pages"]}
        self.assertIn("صفحة:التوراة (مخطوطة 1353م).pdf/415", titles)
        for p in r["queries"][1]["candidate_pages"]:
            self.assertRegex(str(p["revid"]), r"^\d+$")
            self.assertGreaterEqual(p["quality"], 3)
            self.assertNotEqual(p["gt_lines"], p["projection_bands"],
                                p["page_title"])
            self.assertIn("count mismatch", p["pairing_gate"])

    def test_marks_receipts(self):
        import json
        for label, fname in self.RECEIPTS.items():
            d = json.loads(text(f"{self.RES}/{fname}"))
            self.assertEqual(d["label"], label)
            self.assertEqual(d["lines"], 100)
            self.assertEqual(len(d["per_line"]), 100)
            self.assertEqual(d["raw"], d["variants"]["raw"])
            self.assertEqual(d["norm"], d["variants"]["nfkc_nomarks_nopunct"])
            for v in self.VARIANTS:
                self.assertIn(v, d["variants"])
                s = d["variants"][v]
                for k in ("lines", "exact", "exact_rate", "char_edits", "ref_chars",
                          "cer_micro", "cer_macro", "word_edits", "ref_words",
                          "wer_micro", "wer_macro"):
                    self.assertIn(k, s, (label, v, k))
                self.assertEqual(s["lines"], 100)
                self.assertGreaterEqual(s["cer_micro"], 0.0)
                self.assertLessEqual(s["cer_micro"], 1.0)
            exact = sum(1 for r in d["per_line"] if r["hyp"] == r["ref"])
            self.assertEqual(exact, d["variants"]["raw"]["exact"])
            self.assertEqual(sorted(d["by_book"]),
                             ["adab", "araa", "damaa", "mudh", "riyad", "rum", "tijan"])
            self.assertEqual(d["by_variant"]["clean"]["lines"], 50)
            self.assertEqual(d["by_variant"]["marked"]["lines"], 50)
            mm = d["mark_metrics"]
            self.assertEqual(mm["scope"], "U+06D6..U+06ED")
            self.assertEqual(mm["reference_marks"], 200)
            self.assertEqual(mm["lines_with_reference_marks"], 50)
            self.assertEqual(mm["aligned_matched"] + mm["aligned_deleted"]
                             + mm["aligned_substituted"], 200)
            self.assertAlmostEqual(mm["emitted_fraction"],
                                   mm["aligned_matched"] / 200)
            self.assertAlmostEqual(mm["deleted_fraction"],
                                   mm["aligned_deleted"] / 200)
            self.assertEqual(sum(v for v in mm["ref_marks_by_codepoint"].values()), 200)
            self.assertEqual(d["mark_metrics_definition"]["keep_variants"],
                             ["raw", "nfkc", "nfkc_nopunct"])
            self.assertEqual(d["mark_metrics_definition"]["strip_variants"],
                             ["nfkc_nomarks", "nfkc_nomarks_nopunct",
                              "nfkc_nomarks_nopunct_nospace"])
            for r in d["per_line"]:
                self.assertIn("mark_metrics", r)
                self.assertIn("variant", r)
                self.assertIn("base_id", r)
            refsum = sum(r["mark_metrics"]["reference_marks"] for r in d["per_line"])
            self.assertEqual(refsum, 200)
            self.assertGreater(d["timing"]["mean_ms_per_line"], 0.0)
            if label.startswith("waraqa"):
                self.assertIn("confidence", d)
                self.assertEqual(d["confidence"]["n"], 100)
                self.assertRegex(d["engine"]["model_sha256"], r"^[0-9a-f]{64}$")
                self.assertEqual(d["engine"]["engine"], "waraqa")
            else:
                self.assertEqual(d["engine"]["lang"], "ara")
                self.assertEqual(d["engine"]["psm"], 13)
                self.assertNotIn("confidence", d)

    def test_marks_summary_and_doc_section(self):
        import json
        s = json.loads(text(f"{self.RES}/panel-summary.json"))
        self.assertEqual(s["label"], "synthetic-quranic-marks-minimal-pairs-v1")
        self.assertTrue(s["synthetic"])
        self.assertEqual(s["lines"], 100)
        self.assertEqual(s["base_lines"], 50)
        self.assertEqual(s["variants"], {"clean": 50, "marked": 50})
        self.assertEqual(s["marks_inserted"], 200)
        self.assertEqual(s["glyph_verification"]["chosen_font"], "GeezaPro")
        self.assertEqual(s["glyph_verification"]["marks_drawable"], 24)
        self.assertEqual(s["real_source_search"]["outcome"],
                         "negative: no clean bounded real line-for-line pairing")
        self.assertEqual([m["id"] for m in s["models"]],
                         ["waraqa-v1-f16", "waraqa-v1-q6_k", "waraqa-v1-q8_0", "waraqa-v1-q4_k",
                          "tesseract-lstm-ara"])
        for m in s["models"]:
            self.assertTrue((ROOT / m["receipt"]).exists())
            d = json.loads(text(m["receipt"]))
            for v in self.VARIANTS:
                self.assertAlmostEqual(m["variants"][v]["cer_micro"],
                                       d["variants"][v]["cer_micro"])
                self.assertAlmostEqual(m["variants"][v]["wer_micro"],
                                       d["variants"][v]["wer_micro"])
            self.assertAlmostEqual(m["mark_metrics"]["emitted_fraction"],
                                   d["mark_metrics"]["emitted_fraction"])
            self.assertEqual(m["by_variant"]["clean"]["exact"],
                             d["by_variant"]["clean"]["variants"]["raw"]["exact"])
            self.assertEqual(m["by_variant"]["marked"]["exact"],
                             d["by_variant"]["marked"]["variants"]["raw"]["exact"])
        doc = text("docs/waraqa-ocr.md")
        for key in ("synthetic-quranic-marks-minimal-pairs-v1", "20270101-marks",
                    "waraqa-panel-marks", "build_waraqa_marks_panel.py",
                    "real-source-search.json", "U+06D6..U+06ED", "ArialHB",
                    "emitted"):
            self.assertIn(key, doc)

    def test_marks_scoring_definition(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("bench_waraqa_panel",
                                                      ROOT / "tools/bench_waraqa_panel.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ref = "كتابۖ نورۗ"
        mm = mod.mark_line_metrics("كتاب نورۗ", ref)
        self.assertEqual(mm["reference_marks"], 2)
        self.assertEqual(mm["hypothesis_marks"], 1)
        self.assertEqual(mm["aligned_matched"], 1)
        self.assertEqual(mm["aligned_deleted"], 1)
        self.assertEqual(mm["aligned_substituted"], 0)
        self.assertAlmostEqual(mm["emitted_fraction"], 0.5)
        self.assertAlmostEqual(mm["deleted_fraction"], 0.5)
        self.assertEqual(mm["deleted_marks_by_codepoint"], {"U+06D6": 1})
        mm = mod.mark_line_metrics("كتابۗ نورۗ", ref)
        self.assertEqual(mm["aligned_matched"], 1)
        self.assertEqual(mm["aligned_substituted"], 1)
        self.assertEqual(mm["substituted_marks_by_codepoint"], {"U+06D6": 1})
        mm = mod.mark_line_metrics(ref + "ۙ", ref)
        self.assertEqual(mm["hypothesis_inserted"], 1)
        self.assertEqual(mm["emitted_fraction"], 1.0)
        agg = mod.mark_score([("كتاب", ref), (ref, ref)])
        self.assertEqual(agg["reference_marks"], 4)
        self.assertAlmostEqual(agg["emitted_fraction"], 0.5)
        self.assertEqual(agg["lines_with_reference_marks"], 2)
        self.assertEqual(agg["lines_all_reference_marks_emitted"], 1)


if __name__ == "__main__":
    unittest.main()
