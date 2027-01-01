"""Offline wiring checks for the Muharaf Arabic handwriting line OCR engine."""
from pathlib import Path
import json
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]


def text(path):
    return (ROOT / path).read_text()


class MuharafWiring(unittest.TestCase):
    def test_stage_selector(self):
        for path, snippet in {
            "src/crispembed.h": "#define CRISPEMBED_OCR_ENGINE_MUHARAF 31",
            "crispembed-sys/src/lib.rs": "CRISPEMBED_OCR_ENGINE_MUHARAF: c_int = 31;",
            "crispembed/src/lib.rs": "OCR_ENGINE_MUHARAF: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_MUHARAF;",
            "python/crispembed/_binding.py": "OCR_ENGINE_MUHARAF = 31",
            "python/crispembed/__init__.py": '"OCR_ENGINE_MUHARAF"',
            "flutter/crispembed/lib/src/crispembed.dart": "crispOcrEngineMuharaf = 31;",
            "examples/cli/main.cpp": 'if (n == "muharaf") return 31;',
            "examples/server/server.cpp": 'if (n == "muharaf") return 31;',
            "src/ocr_orchestrator.h": "muharaf,           // 31, DBNet + Muharaf Arabic handwriting line CTC",
        }.items():
            self.assertIn(snippet, text(path), path)
        self.assertIn("#define CRISPEMBED_OCR_ENGINE_COUNT 33", text("src/crispembed.h"))
        self.assertIn("pub const CRISPEMBED_OCR_ENGINE_COUNT: c_int = 33;", text("crispembed-sys/src/lib.rs"))

    def test_registry_and_gate(self):
        mgr = text("examples/cli/model_mgr.cpp")
        # clang-format may split long registry URL literals across lines.
        mgr = mgr.replace('"\n      "', "")
        rev = "6f9554db6a931df8364c0d85fbfa941854638366"
        base = f"https://huggingface.co/cstr/muharaf-arabic-ocr-GGUF/resolve/{rev}/"
        header = text("examples/cli/model_hashes.h")
        pins = {
            "muharaf-arabic-ocr-f16.gguf": "ee5e1530c63ae26ea16665ec8dd9d8cafadf283b9cd6a62760d6f41125defb9d",
            "muharaf-arabic-ocr-q8_0.gguf": "805edab190ae452ffc87663ee3244bc3ecf4b04982393d5b5493a08e74a57c15",
        }
        aliases = {
            "muharaf-arabic-ocr": "muharaf-arabic-ocr-f16.gguf",
            "muharaf-arabic-ocr-f16": "muharaf-arabic-ocr-f16.gguf",
            "muharaf-arabic-ocr-q8_0": "muharaf-arabic-ocr-q8_0.gguf",
        }
        for alias, filename in aliases.items():
            self.assertIn(f'{{ "{alias}", "{filename}"', mgr)
            url = base + filename
            self.assertIn(url, mgr)
            self.assertIn(f'{{ "{url}",\n      "{pins[filename]}" }},', header)
        self.assertIn("Muharaf Arabic handwriting line CTC", mgr)
        self.assertIn("CRISPEMBED_MUHARAF_OCR", text("src/ocr_orchestrator.cpp") + text("examples/cli/main.cpp"))
        cli = text("examples/cli/main.cpp")
        self.assertIn("error: muharaf needs CRISPEMBED_MUHARAF_OCR=1", cli)
        self.assertIn(': (eid == 31) ? "muharaf-arabic-ocr"', cli)
        self.assertIn('arch == "muharaf"', cli)
        arch = text("src/crispembed.cpp")
        self.assertIn('if (arch == "muharaf") return OCR_MODEL_MUHARAF;', arch)
        self.assertIn("muharaf_ocr_init(path, n_threads)", arch)
        self.assertIn("return E::muharaf;", arch)

    def test_publish_record(self):
        record = json.loads(text("tests/results/muharaf/20261231/publish.json"))
        self.assertEqual(record["upstream"], "sdkv2/muharaf-arabic-ocr")
        self.assertEqual(record["upstream_license"], "mit")
        self.assertEqual(record["upstream_revision"], "e75d511257d6a0c0ffdede92308e8e022c79e1c5")
        self.assertEqual(record["destination"], "cstr/muharaf-arabic-ocr-GGUF")
        self.assertTrue(record["private_during_upload"])
        self.assertEqual(record["visibility_after_checks"], "public")
        revision = record["hub_revision"]
        self.assertRegex(revision, r"^[0-9a-f]{40}$")
        mgr = text("examples/cli/model_mgr.cpp").replace('"\n      "', "")
        hashes = text("examples/cli/model_hashes.h")
        for row in record["files"].values():
            self.assertIn(f'"{row["filename"]}"', mgr)
            self.assertRegex(row["sha256"], r"^[0-9a-f]{64}$")
            url = f"https://huggingface.co/cstr/muharaf-arabic-ocr-GGUF/resolve/{revision}/{row['filename']}"
            self.assertIn(url, mgr)
            self.assertIn(f'"{url}",\n      "{row["sha256"]}"', hashes)
        doc = text("docs/muharaf-ocr.md")
        self.assertIn(revision, doc)
        self.assertIn("muharaf-arabic-ocr-q8_0.gguf", doc)
        self.assertNotIn("<!-- PUBLICATION -->", doc)

    def test_converter_contract(self):
        converter = text("models/convert-muharaf-to-gguf.py")
        for key in ("muharaf.alphabet", "muharaf.line_height", "muharaf.max_width", "muharaf.num_classes",
                    "muharaf.height_pooling", "muharaf.decode", "class 0 = CTC blank", "--parity-image",
                    "is_conv"):
            self.assertIn(key, converter)
        self.assertIn("submission_code.torch_models", converter)

    def test_runtime_contract(self):
        runtime = text("src/muharaf_ocr.cpp")
        for key in ("CRISPEMBED_MUHARAF_BENCH", "pillow_bilinear_resize_u8", "ggml_gelu_erf",
                    "kv_str_array(meta, \"muharaf.alphabet\""):
            self.assertIn(key, runtime)
        header = text("src/muharaf_ocr.h")
        for fn in ("muharaf_ocr_init", "muharaf_ocr_free", "muharaf_ocr_recognize",
                   "muharaf_ocr_recognize_gray", "muharaf_ocr_last_confidence",
                   "muharaf_ocr_last_logits", "muharaf_ocr_diff"):
            self.assertIn(fn, header)
        self.assertIsNone(re.search(r"muharaf[_-]?debug", runtime, re.I))

    def test_diff_harness(self):
        runtime = text("src/muharaf_ocr.cpp")
        self.assertIn('#include "crispembed_diff.h"', runtime)
        self.assertIn("muharaf_ocr_diff(", runtime)
        for key in ('"muharaf.stem0"', '"muharaf.ha_weights"', '"muharaf.pooled"', '"muharaf.final_norm"',
                    'ln + "ffn_gelu"', "kDegenerateRowNorm"):
            self.assertIn(key, runtime)
        header = text("src/muharaf_ocr.h")
        self.assertIn("int muharaf_ocr_diff(muharaf_ocr_context * ctx, const char * ref_path);", header)
        cmake = text("CMakeLists.txt")
        self.assertIn("add_executable(test-muharaf-diff tests/test_muharaf_diff.cpp)", cmake)
        self.assertIn("add_executable(test-muharaf tests/test_muharaf.cpp)", cmake)
        dumper = text("tools/dump_muharaf_reference.py")
        for key in ("torch", "muharaf.decoded", "ha_weights", "ffn_gelu", "final_norm", "register_forward_hook",
                    "--label"):
            self.assertIn(key, dumper)
        doc = text("docs/muharaf-ocr.md")
        for key in ("crispembed-diff", "crispembed-quantize", "quant-sweep.json", "argmax",
                    "cer-panel.json", "0.1710"):
            self.assertIn(key, doc)
        for name in ("quant-sweep.json", "stage-parity-f32.txt", "stage-parity-f16.txt", "publish.json",
                     "cer-panel.json", "cer-panel-manifest.json"):
            self.assertTrue((ROOT / "tests/results/muharaf/20261231" / name).exists(), name)

    def test_results_files(self):
        parity32 = text("tests/results/muharaf/20261231/stage-parity-f32.txt")
        parity16 = text("tests/results/muharaf/20261231/stage-parity-f16.txt")
        self.assertEqual(parity32.count(" FAIL"), 0)
        self.assertEqual(parity16.count(" FAIL"), 0)
        self.assertIn("decoded_vs_ref", parity32)
        sweep = json.loads(text("tests/results/muharaf/20261231/quant-sweep.json"))
        self.assertIn("q8_0", sweep["recipes"])
        self.assertIn("recommendation", sweep)
        rec = sweep["recipes"]["q8_0"]["summary"]
        self.assertEqual(rec["lines_exact"], 11)
        manifest = json.loads(text("tests/results/muharaf/20261231/cer-panel-manifest.json"))
        self.assertEqual(manifest["dataset"], "aamijar/muharaf-public")
        self.assertEqual(manifest["dataset_revision"], "20f5f2864fd922d30a9620c45fe2bb3049c702ef")
        self.assertEqual(manifest["dataset_license"], "CC-BY-NC-SA-4.0")
        self.assertEqual(manifest["split"], "test")
        self.assertEqual(manifest["offset"], 0)
        self.assertEqual(manifest["length"], 100)
        self.assertEqual([r["index"] for r in manifest["rows"]], list(range(100)))
        self.assertNotIn("text", manifest["rows"][0])
        panel = json.loads(text("tests/results/muharaf/20261231/cer-panel.json"))
        self.assertEqual(panel["lines"], 100)
        self.assertEqual(panel["lines_failed"], [])
        self.assertEqual(panel["agreement"]["f32_vs_torch_text_equal"], "100/100")
        self.assertTrue(0.15 < panel["metrics"]["f16"]["norm"]["char_micro"] < 0.19)
        self.assertTrue(0.15 < panel["metrics"]["q8_0"]["raw"]["char_micro"] < 0.19)

    def test_synthetic_contract(self):
        harness = text("tests/test_paddle_sequence.cpp")
        self.assertIn("void muharaf_fixture(const char * path)", harness)
        self.assertIn("void exercise_muharaf()", harness)
        self.assertIn("exercise_muharaf();", harness)

    def test_fixture_provenance(self):
        fixture = json.loads(text("tests/data/muharaf/fixture.json"))
        self.assertIn("sdkv2/muharaf-arabic-ocr", fixture["dataset"])
        for name in ("short_line.png", "long_line.png", "remainder_line.png"):
            self.assertTrue((ROOT / "tests/data/muharaf" / name).exists(), name)
            self.assertIn(name, fixture["files"])

    def test_env_docs(self):
        env = text("docs/environment-variables.md")
        for name in ("CRISPEMBED_MUHARAF_OCR", "CRISPEMBED_MUHARAF_BENCH"):
            self.assertIn(name, env)


if __name__ == "__main__":
    unittest.main()
