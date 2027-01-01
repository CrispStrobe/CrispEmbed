"""Offline wiring checks for the PyLaia HOME-Alcar Latin line OCR engine."""
from pathlib import Path
import json
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]


def text(path):
    return (ROOT / path).read_text()


class PylaiaWiring(unittest.TestCase):
    def test_stage_selector(self):
        for path, snippet in {
            "src/crispembed.h": "#define CRISPEMBED_OCR_ENGINE_PYLAIA 30",
            "crispembed-sys/src/lib.rs": "CRISPEMBED_OCR_ENGINE_PYLAIA: c_int = 30;",
            "crispembed/src/lib.rs": "OCR_ENGINE_PYLAIA: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_PYLAIA;",
            "python/crispembed/_binding.py": "OCR_ENGINE_PYLAIA = 30",
            "python/crispembed/__init__.py": '"OCR_ENGINE_PYLAIA"',
            "flutter/crispembed/lib/src/crispembed.dart": "crispOcrEnginePylaia = 30;",
            "examples/cli/main.cpp": 'if (n == "pylaia") return 30;',
            "examples/server/server.cpp": 'if (n == "pylaia") return 30;',
            "src/ocr_orchestrator.h": "pylaia,            // 30, DBNet + PyLaia HOME-Alcar medieval Latin line CRNN-CTC",
        }.items():
            self.assertIn(snippet, text(path), path)
        self.assertIn("#define CRISPEMBED_OCR_ENGINE_COUNT 32", text("src/crispembed.h"))
        self.assertIn("pub const CRISPEMBED_OCR_ENGINE_COUNT: c_int = 32;", text("crispembed-sys/src/lib.rs"))

    def test_registry_and_gate(self):
        mgr = text("examples/cli/model_mgr.cpp").replace('"\n      "', "")
        aliases = {
            "pylaia-home-alcar": "pylaia-home-alcar-f16.gguf",
            "pylaia-home-alcar-f16": "pylaia-home-alcar-f16.gguf",
            "pylaia-home-alcar-q8_0": "pylaia-home-alcar-q8_0.gguf",
        }
        for alias, filename in aliases.items():
            self.assertIn(f'{{ "{alias}", "{filename}"', mgr)
        self.assertIn("PyLaia HOME-Alcar medieval Latin line OCR", mgr)
        self.assertIn("CRISPEMBED_PYLAIA_OCR", text("src/ocr_orchestrator.cpp") + text("examples/cli/main.cpp"))
        cli = text("examples/cli/main.cpp")
        self.assertIn("error: pylaia needs CRISPEMBED_PYLAIA_OCR=1", cli)
        self.assertIn(': (eid == 30) ? "pylaia-home-alcar"', cli)
        self.assertIn('arch == "pylaia"', cli)
        arch = text("src/crispembed.cpp")
        self.assertIn('if (arch == "pylaia") return OCR_MODEL_PYLAIA;', arch)
        self.assertIn("pylaia_ocr_init(path, n_threads)", arch)
        self.assertIn("return E::pylaia;", arch)

    def test_publish_record(self):
        record = json.loads(text("tests/results/pylaia/20261231/publish.json"))
        self.assertEqual(record["upstream"], "Teklia/pylaia-home-alcar")
        self.assertEqual(record["upstream_license"], "mit")
        self.assertEqual(record["upstream_revision"], "6eb4072a2251b5c1dcce6641afe51b8c351fff86")
        self.assertEqual(record["upstream_files"]["weights.ckpt"]["sha256"],
                         "d11c5c5b6b01a8a45ab48f5433e6f86a5266b8c55fc82c68ac05cd3fe2f9c2a7")
        self.assertEqual(record["upstream_files"]["model"]["sha256"],
                         "e440353b46d736f2d6ebcd5fc577bbf2e6eec0931f2c215483eb73e6c94451b0")
        self.assertEqual(record["destination"], "cstr/pylaia-home-alcar-GGUF")
        self.assertEqual(record["visibility_after_checks"], "public")
        revision = record["hub_revision"]
        self.assertRegex(revision, r"^[0-9a-f]{40}$")
        mgr = text("examples/cli/model_mgr.cpp").replace('"\n      "', "")
        hashes = text("examples/cli/model_hashes.h")
        for row in record["files"].values():
            self.assertIn(f'"{row["filename"]}"', mgr)
            self.assertRegex(row["sha256"], r"^[0-9a-f]{64}$")
            url = f"https://huggingface.co/cstr/pylaia-home-alcar-GGUF/resolve/{revision}/{row['filename']}"
            self.assertIn(url, mgr)
            self.assertIn(f'"{url}",\n      "{row["sha256"]}"', hashes)
        self.assertIn(revision, text("docs/pylaia-ocr.md"))
        # Only F16 and Q8_0 are published; no 4-bit file.
        self.assertEqual(set(record["files"]), {"f16", "q8_0"})

    def test_converter_contract(self):
        converter = text("models/convert-pylaia-to-gguf.py")
        for key in ("pylaia.alphabet", "pylaia.line_height", "pylaia.height_after_conv",
                    "pylaia.width_stride", "pylaia.num_classes", "pylaia.conv_channels",
                    "pylaia.conv_pools", "pylaia.space_index", "BN_EPS = 1e-5",
                    "class 0 must be <ctc>", "CONV_POOLS = ((2, 2), (2, 2), (0, 0), (2, 2))"):
            self.assertIn(key, converter)
        self.assertIn("--parity-image", converter)
        self.assertIn("load_checkpoint", converter)
        self.assertIn("arch=\"pylaia\"", converter)

    def test_runtime_contract(self):
        runtime = text("src/pylaia_ocr.cpp")
        for key in ("CRISPEMBED_PYLAIA_BENCH", "pillow_lanczos_resize_u8", "ggml_leaky_relu",
                    "pylaia_ocr_diff(", "ggml_cpy", "pylaia.space_index"):
            self.assertIn(key, runtime)
        header = text("src/pylaia_ocr.h")
        for fn in ("pylaia_ocr_init", "pylaia_ocr_free", "pylaia_ocr_recognize",
                   "pylaia_ocr_recognize_gray", "pylaia_ocr_last_confidence",
                   "pylaia_ocr_last_confidences", "pylaia_ocr_last_logits",
                   "pylaia_ocr_last_timing", "pylaia_ocr_diff"):
            self.assertIn(fn, header)
        self.assertIsNone(re.search(r"pylaia[_-]?debug", runtime, re.I))

    def test_diff_harness(self):
        runtime = text("src/pylaia_ocr.cpp")
        self.assertIn('#include "crispembed_diff.h"', runtime)
        for stage in ('"pylaia.conv"', '"pylaia.seq"', '"pylaia.logits"', '_fwd', '_rev'):
            self.assertIn(stage, runtime)
        header = text("src/pylaia_ocr.h")
        self.assertIn("int pylaia_ocr_diff(pylaia_ocr_context * ctx, const char * ref_path);", header)
        cmake = text("CMakeLists.txt")
        self.assertIn("add_executable(test-pylaia-diff tests/test_pylaia_diff.cpp)", cmake)
        self.assertIn("add_executable(test-pylaia tests/test_pylaia.cpp)", cmake)
        self.assertIn("list(APPEND CRISPEMBED_SOURCES src/pylaia_ocr.cpp)", cmake)
        dumper = text("tools/dump_pylaia_reference.py")
        for key in ("pylaia.decoded", "pylaia.confidence", "reference_run", "register_forward_hook",
                    "torch.nn.LSTM", "CONV_POOLS", "--pylaia-src"):
            self.assertIn(key, dumper)
        doc = text("docs/pylaia-ocr.md")
        for key in ("crispembed-diff", "crispembed-quantize", "quant-sweep.json", "argmax",
                    "bench-alcar40.json", "kraken-ppocrv6-small"):
            self.assertIn(key, doc)
        for name in ("quant-sweep.json", "stage-parity-f32.txt", "stage-parity-f16.txt",
                     "bench-alcar40.json", "publish.json"):
            self.assertTrue((ROOT / "tests/results/pylaia/20261231" / name).exists(), name)

    def test_evidence_records(self):
        sweep = json.loads(text("tests/results/pylaia/20261231/quant-sweep.json"))
        recipes = sweep["recipes"]
        self.assertEqual(sweep["recommendation"]["publish"],
                         ["pylaia-home-alcar-f16.gguf (F16 reference)",
                          "pylaia-home-alcar-q8_0.gguf (plain crispembed-quantize q8_0 from F16)"])
        self.assertEqual(recipes["f32"]["lines_exact"], 9)
        self.assertEqual(recipes["f16"]["lines_exact"], 9)
        self.assertEqual(recipes["f16"]["argmax_mismatches"], 0)
        self.assertEqual(recipes["q8_0"]["lines_exact"], 9)
        self.assertGreaterEqual(recipes["q8_0"]["logits_cos_global_min"], 0.9999)
        # Every matrix is 256-aligned, so no k-quant fallback occurred.
        self.assertEqual(recipes["q6_k"]["tensor_types"], {"F32": 17, "F16": 4, "Q6_K": 13})
        self.assertEqual(recipes["q8_0"]["tensor_types"], {"F32": 17, "F16": 4, "Q8_0": 13})
        bench = json.loads(text("tests/results/pylaia/20261231/bench-alcar40.json"))
        self.assertEqual(bench["dataset"], "Teklia/HOME-Alcar-line")
        f16 = bench["models"]["pylaia-f16"]
        self.assertEqual(f16["lines"], 40)
        self.assertAlmostEqual(f16["cer_micro"], 0.0845, places=4)
        self.assertAlmostEqual(bench["models"]["pylaia-q8_0"]["cer_micro"], 0.0849, places=4)
        for name in ("pylaia-f32", "pylaia-f16", "pylaia-q8_0", "pylaia-q6_k", "pylaia-q4_k"):
            self.assertEqual(bench["models"][name]["lines_exact_rc0"], 40, name)

    def test_fixture_provenance(self):
        fixture = json.loads(text("tests/data/pylaia/fixture.json"))
        self.assertEqual(fixture["dataset"], "Teklia/HOME-Alcar-line")
        self.assertEqual(fixture["licence"], "MIT")
        self.assertEqual(fixture["split"], "test")
        self.assertEqual(fixture["row"], 0)
        self.assertTrue((ROOT / "tests/data/pylaia" / fixture["file"]).exists())

    def test_synthetic_contract(self):
        harness = text("tests/test_paddle_sequence.cpp")
        self.assertIn("void pylaia_fixture(const char * path)", harness)
        self.assertIn("void exercise_pylaia()", harness)
        self.assertIn("exercise_pylaia();", harness)
        self.assertIn('gguf_set_val_str(f, "general.architecture", "pylaia")', harness)

    def test_env_docs(self):
        env = text("docs/environment-variables.md")
        for name in ("CRISPEMBED_PYLAIA_OCR", "CRISPEMBED_PYLAIA_BENCH"):
            self.assertIn(name, env)


if __name__ == "__main__":
    unittest.main()
