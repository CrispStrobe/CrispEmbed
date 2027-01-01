"""Offline wiring, converter-contract and evidence checks for the HeOCR 48 px
CRNN line-reader family (heocr.crnn.line.v1, engine 32)."""
from pathlib import Path
import json
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]


def text(path):
    return (ROOT / path).read_text()


MODELS = [
    ("print", "1.1", "heocr-print-v1.1"),
    ("modern", "1.1", "heocr-modern-v1.1"),
    ("literature", "1.0", "heocr-literature-v1.0"),
    ("pointed", "2.0", "heocr-pointed-v2.0"),
    ("fullypointed", "1.0", "heocr-fullypointed-v1.0"),
    ("table", "1.2", "heocr-table-v1.2"),
]
RESULTS = "tests/results/heocr-crnn/20270101"


class HeocrCrnnWiring(unittest.TestCase):
    def test_stage_selector(self):
        for path, snippet in {
            "src/crispembed.h": "#define CRISPEMBED_OCR_ENGINE_HEOCR_CRNN 32",
            "crispembed-sys/src/lib.rs": "CRISPEMBED_OCR_ENGINE_HEOCR_CRNN: c_int = 32;",
            "crispembed/src/lib.rs": "OCR_ENGINE_HEOCR_CRNN: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_HEOCR_CRNN;",
            "python/crispembed/_binding.py": "OCR_ENGINE_HEOCR_CRNN = 32",
            "python/crispembed/__init__.py": '"OCR_ENGINE_HEOCR_CRNN"',
            "flutter/crispembed/lib/src/crispembed.dart": "crispOcrEngineHeocrCrnn = 32;",
            "examples/cli/main.cpp": 'if (n == "heocr-crnn" || n == "heocr_crnn") return 32;',
            "examples/server/server.cpp": 'if (n == "heocr-crnn" || n == "heocr_crnn") return 32;',
            "src/ocr_orchestrator.h": "heocr_crnn,        // 32, DBNet + HeOCR 48 px CRNN Hebrew print line readers",
        }.items():
            self.assertIn(snippet, text(path), path)
        self.assertIn("pub const OCR_ENGINE_COUNT: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_COUNT;",
                      text("crispembed/src/lib.rs"))

    def test_gate_and_dispatch(self):
        self.assertIn("CRISPEMBED_HEOCR_CRNN_OCR", text("src/ocr_orchestrator.cpp"))
        cli = text("examples/cli/main.cpp")
        self.assertIn('error: heocr-crnn needs CRISPEMBED_HEOCR_CRNN_OCR=1', cli)
        self.assertIn(': (eid == 32) ? "heocr-print-v1.1"', cli)
        self.assertIn('arch == "heocr_crnn"', cli)
        srv = text("examples/server/server.cpp")
        self.assertIn('error: heocr-crnn needs CRISPEMBED_HEOCR_CRNN_OCR=1', srv)
        self.assertIn(': (eid == 32) ? "heocr-print-v1.1"', srv)
        arch = text("src/crispembed.cpp")
        self.assertIn('if (arch == "heocr_crnn") return OCR_MODEL_HEOCR_CRNN;', arch)
        self.assertIn("heocr_crnn_init(path, n_threads)", arch)
        self.assertIn("return E::heocr_crnn;", arch)
        self.assertIn('#include "heocr_crnn_ocr.h"', arch)
        cmake = text("CMakeLists.txt")
        self.assertIn("src/heocr_crnn_ocr.cpp", cmake)
        self.assertIn("add_executable(test-heocr-crnn tests/test_heocr_crnn.cpp)", cmake)
        self.assertIn("add_executable(test-heocr-crnn-diff tests/test_heocr_crnn_diff.cpp)", cmake)
        self.assertIn("paddle_sequence", cmake)
        self.assertIn("exercise_heocr_crnn()", text("tests/test_paddle_sequence.cpp"))

    def test_converter_contract(self):
        converter = text("models/convert-heocr-crnn-to-gguf.py")
        for key in ("heocr.crnn.line.v1", "heocr_crnn", "MatMulInteger", "DynamicQuantizeLinear",
                    "_quantized", "dequant_per_channel", "positional.pos.weight", "heocr.canonical_marks",
                    "heocr.resample", "heocr.crnn.cantillation_router", "heocr.router", "heocr.router2",
                    "heocr.min_confidence", "heocr.crnn.alphabet", "--canonical-marks", "head.weight"):
            self.assertIn(key, converter)
        self.assertIn("prefixes", converter)  # second correction-stage prefix derived from the graph

    def test_runtime_contract(self):
        runtime = text("src/heocr_crnn_ocr.cpp")
        for key in ("heocr_crnn", "CRISPEMBED_HEOCR_CRNN_BENCH", "pillow_resize_u8", "pillow_lanczos_filter",
                    "cantillation_features", "router_stage_apply", "samekh_in_words",
                    "canonical_mark_order", "heocr_crnn_diff", "kDegenerateRowNorm", "1e-5f",
                    "ggml_gelu_erf", "ggml_pool_2d", "positional.pos.weight"):
            self.assertIn(key, runtime)
        header = text("src/heocr_crnn_ocr.h")
        for fn in ("heocr_crnn_init", "heocr_crnn_free", "heocr_crnn_recognize", "heocr_crnn_recognize_gray",
                   "heocr_crnn_set_convention", "heocr_crnn_last_confidence", "heocr_crnn_last_accepted",
                   "heocr_crnn_last_logits", "heocr_crnn_diff", "heocr_crnn_logical_from_visual",
                   "heocr_crnn_round_letters"):
            self.assertIn(fn, header)
        # no LM/priors in this family
        self.assertNotIn("heocr_priors", runtime)

    def test_dumper_and_sweep_contract(self):
        dumper = text("tools/dump_heocr_crnn_reference.py")
        for key in ("float_matmul_model", "heocr.decoded", "heocr.convention", "heocr.reference",
                    "input_width", "CrnnReader", "--original"):
            self.assertIn(key, dumper)
        sweep = text("tools/sweep_heocr_crnn_quant.py")
        for key in ("F16", "q8_0", "q6_k", "q5_k", "q4_k", "q4_0", "iq4_nl", "head_f32", "argmax_mismatches",
                    "lines_equal"):
            self.assertIn(key, sweep)
        bench = text("tools/bench_heocr_crnn_panel.py")
        for key in ("cer_micro", "wer_micro", "normalization", "POINTS"):
            self.assertIn(key, bench)
        table_builder = text("tools/build_heocr_crnn_table_panel.py")
        for key in ("datasets-server", "hebrew-table-scan-lines", "TRAIN-only", "CBS use licence",
                    "Central Bureau of Statistics", "WINDOW", "QUOTA_TOTAL", "window_row_indices"):
            self.assertIn(key, table_builder)
        pages_builder = text("tools/build_heocr_crnn_pages_panel.py")
        for key in ("he.wikisource.org", "Seligman Baer", "CC-BY-SA-4.0", "rejected_pages",
                    "crop_committed", "held_out", "find_peaks"):
            self.assertIn(key, pages_builder)

    def test_stage_parity_evidence(self):
        for name, _, _ in MODELS:
            for prec in ("f32", "f16"):
                path = f"{RESULTS}/stage-parity-{name}-{prec}.txt"
                doc = text(path)
                self.assertNotIn(" FAIL", doc, path)
                self.assertIn("decoded_vs_ref", doc)
                self.assertIn("PASS", doc)
                self.assertRegex(doc, r"logits_argmax\s+mismatches=0/\d+ PASS")

    def test_quant_sweep_evidence(self):
        sweep = json.loads(text(f"{RESULTS}/quant-sweep.json"))
        self.assertEqual(sorted(sweep["models"].keys()),
                         sorted(name for name, _, _ in MODELS))
        for name, entries in sweep["models"].items():
            self.assertIn("F16", entries, name)
            self.assertIn("q8_0", entries, name)
            self.assertEqual(entries["F16"]["lines_equal"], entries["F16"]["lines_total"], f"{name} F16")
            self.assertEqual(entries["F16"]["argmax_mismatches"], 0, f"{name} F16")
            self.assertEqual(entries["q8_0"]["lines_equal"], entries["q8_0"]["lines_total"], f"{name} q8_0")
            for recipe, row in entries.items():
                if "error" in row:
                    continue
                # A few frame-level argmax flips on blank columns are recorded,
                # not hidden; decoded text is what the panel and user see.
                self.assertLessEqual(row["argmax_mismatches"], 12, f"{name} {recipe}")
                self.assertLess(row["logits_cos_global_min"], 1.0000001)
                self.assertGreater(row["logits_cos_global_min"], 0.999)
                self.assertRegex(row["sha256"], r"^[0-9a-f]{64}$")

    def test_panels_evidence(self):
        for label in ("print", "modern", "literature", "pointed", "fullypointed"):
            doc = json.loads(text(f"{RESULTS}/cer-panel-{label}.json"))
            self.assertGreater(doc["lines"], 50)
            self.assertIn("cer_micro", doc["norm"])
            self.assertIn("licence", doc)

    def test_table_panel_evidence(self):
        manifest = json.loads(text(f"{RESULTS}/panels/cbs-table-scan-lines-150.json"))
        self.assertEqual(manifest["dataset"], "HeOCR/hebrew-table-scan-lines")
        self.assertEqual(manifest["config"], "default")
        self.assertEqual(manifest["split"], "train")
        self.assertFalse(manifest["held_out"])
        self.assertIn("Central Bureau of Statistics", manifest["credit"])
        self.assertIn("CBS use licence", manifest["licence"])
        self.assertIn("TRAIN-only", manifest["held_out_note"])
        self.assertEqual(manifest["counts"]["rows"], 150)
        self.assertEqual(len(manifest["rows"]), 150)
        self.assertEqual(len(manifest["selection"]["windows"]), 12)
        self.assertGreaterEqual(len(manifest["selection"]["window_row_indices"]), 150)
        for row in manifest["rows"]:
            self.assertRegex(row["served_image_sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(row["image_sha256_declared"], r"^[0-9a-f]{64}$")
            self.assertIn("CBS use licence", row["licence"])
            self.assertIn(row["shard"], ("data/train-00000.parquet", "data/train-00001.parquet"))
            self.assertTrue((ROOT / "tests/data/heocr-crnn-panel/cbs-table" / row["file"]).exists(), row["file"])
        for name in ("table", "table-q8_0"):
            doc = json.loads(text(f"{RESULTS}/cer-panel-{name}.json"))
            self.assertEqual(doc["lines"], 150)
            self.assertIn("cer_micro", doc["raw"])
            self.assertIn("cer_micro", doc["norm"])
            self.assertIn("CBS", doc["licence"])
            self.assertLess(doc["norm"]["cer_micro"], 0.05)

    def test_heldout_panel_evidence(self):
        manifest = json.loads(text(f"{RESULTS}/panels/wikisource-he-print-80.json"))
        self.assertTrue(manifest["held_out"])
        self.assertIn("CC-BY-SA-4.0", manifest["licence"])
        self.assertIn("assumption", manifest["held_out_note"])
        self.assertEqual(manifest["counts"]["lines"], 80)
        self.assertEqual(manifest["counts"]["books"], 2)
        self.assertEqual(len(manifest["rows"]), 80)
        srcs = {s["book"]: s for s in manifest["sources"]}
        self.assertEqual(srcs["seligman"]["file_licence"], "Public domain")
        self.assertTrue(srcs["seligman"]["crop_committed"])
        self.assertFalse(srcs["agadat"]["crop_committed"])
        self.assertIn("not stated", srcs["agadat"]["file_licence"])
        for p in manifest["pages"]:
            self.assertRegex(str(p["revid"]), r"^\d+$")
            self.assertGreaterEqual(p["quality"], 3)
            self.assertRegex(p["render_sha256"], r"^[0-9a-f]{64}$")
        for row in manifest["rows"]:
            self.assertRegex(row["crop_sha256"], r"^[0-9a-f]{64}$")
            self.assertGreaterEqual(row["quality"], 3)
            if row["book"] == "seligman":
                self.assertTrue(row["crop_committed"])
                self.assertTrue((ROOT / "tests/data/heocr-crnn-panel/wikisource-he" / row["file"]).exists(), row["file"])
            else:
                self.assertFalse(row["crop_committed"])
        self.assertGreaterEqual(len(manifest["rejected_pages"]), 3)
        for name in ("print", "literature", "pointed", "fullypointed"):
            doc = json.loads(text(f"{RESULTS}/cer-panel-heldout-{name}.json"))
            self.assertEqual(doc["lines"], 80)
            self.assertIn("cer_micro", doc["raw"])
            self.assertIn("cer_micro", doc["norm"])
            self.assertGreater(doc["norm"]["exact"], 0)
        modern_path = ROOT / f"{RESULTS}/cer-panel-heldout-modern.json"
        if modern_path.exists():
            doc = json.loads(modern_path.read_text())
            self.assertEqual(doc["lines"], 80)
            self.assertIn("cer_micro", doc["norm"])

    def test_publish_record_and_registry(self):
        record = json.loads(text(f"{RESULTS}/publish.json"))
        self.assertEqual(record["published"], True)
        self.assertEqual(record["visibility_after_checks"], "public")
        mgr = text("examples/cli/model_mgr.cpp").replace('"\n      "', "")
        hashes = text("examples/cli/model_hashes.h")
        for repo in record["repositories"]:
            self.assertRegex(repo["hub_revision"], r"^[0-9a-f]{40}$")
            self.assertTrue(repo["destination"].startswith("cstr/"))
            for row in repo["files"].values():
                self.assertRegex(row["sha256"], r"^[0-9a-f]{64}$")
                self.assertIn(f'"{row["filename"]}"', mgr)
                url = f"https://huggingface.co/{repo['destination']}/resolve/{repo['hub_revision']}/{row['filename']}"
                self.assertIn(url, mgr)
                self.assertIn(row["sha256"], hashes)
        for alias, filename in record["registry"]["aliases"].items():
            self.assertIn(f'{{ "{alias}", "{filename}"', mgr)
        self.assertIn("CRISPEMBED_HEOCR_CRNN_OCR", text("docs/environment-variables.md"))
        self.assertIn("CRISPEMBED_HEOCR_CRNN_OCR", text("docs/heocr-crnn.md"))


if __name__ == "__main__":
    unittest.main()
