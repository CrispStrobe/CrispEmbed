"""Offline wiring checks for the Muharaf Arabic handwriting line OCR engine."""
from pathlib import Path
import hashlib
import importlib.util
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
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
        for name in ("CRISPEMBED_MUHARAF_OCR", "CRISPEMBED_MUHARAF_BENCH", "CRISPEMBED_MUHARAF_LM"):
            self.assertIn(name, env)


def load_reference():
    path = ROOT / "tools" / "muharaf_beam_lm_reference.py"
    spec = importlib.util.spec_from_file_location("muharaf_beam_lm_reference", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["muharaf_beam_lm_reference"] = module
    spec.loader.exec_module(module)
    return module


class MuharafLmDecoder(unittest.TestCase):
    TINY_LM = {
        "order": 3,
        "smoothing": 0.1,
        "vocabulary": ["a", "b", "c", " "],
        "context_counts": {"": 8, "\x02": 2, "a": 2, "b": 1, "c": 1, " ": 2, "ab": 1, "a ": 1},
        "ngram_counts": {"a": 3, "b": 2, "c": 1, " ": 2, "\x02a": 2, "ab": 1, "a ": 1, "bc": 1, "c ": 1, " b": 1},
    }
    TINY_LOGITS = [
        [0.1, 1.5, -0.5, 0.2, 0.0],
        [-0.2, 0.4, 0.9, 0.1, 0.3],
        [0.3, -0.1, 1.2, 0.6, 0.0],
    ]
    TINY_ALPHABET = ["a", "b", "c", " "]

    def test_reference_lm_formula(self):
        ref = load_reference()
        lm = ref.CharNgramLM(self.TINY_LM)
        self.assertAlmostEqual(lm.logprob("", "a"), math.log(3.1 / 8.4), places=12)
        self.assertAlmostEqual(lm.logprob("\x02", "a"), math.log(2.1 / 2.4), places=12)
        # Unseen context "zz" backs off twice to "".
        self.assertAlmostEqual(lm.logprob("zz", "a"), lm.logprob("", "a"), places=12)
        self.assertEqual(lm.next_context("\x02\x02", "a"), "\x02a")

    def test_reference_synthetic_decode(self):
        ref = load_reference()
        lm = ref.CharNgramLM(self.TINY_LM)
        defaults = ref.LmConfig()
        self.assertEqual((defaults.lm_weight, defaults.length_bonus, defaults.blank_penalty,
                          defaults.score_mode, defaults.word_boundary_bonus, defaults.beam_width, defaults.top_k),
                         (0.2, 0.1, 0.6, "sum", 0.0, 25, 40))
        cfg = ref.LmConfig(lm_weight=0.2, length_bonus=0.1, blank_penalty=0.6, beam_width=4, top_k=3)
        result = ref.decode(self.TINY_LOGITS, self.TINY_ALPHABET, lm, cfg, nbest=3)
        self.assertEqual(result.text, "ab")
        self.assertAlmostEqual(result.score, -1.8788878298046494, places=12)
        self.assertEqual([row["text"] for row in result.nbest][0], "ab")
        self.assertEqual(len(result.nbest), 3)
        # mask float32 input the way the C++ decoder sees raw logits
        mat32 = [[struct.unpack("f", struct.pack("f", value))[0] for value in row] for row in self.TINY_LOGITS]
        cfg2 = ref.LmConfig(lm_weight=25.0, length_bonus=0.0, blank_penalty=0.0, beam_width=4, top_k=4)
        r2 = ref.decode(mat32, self.TINY_ALPHABET, lm, cfg2)
        self.assertEqual(r2.text, "")
        self.assertAlmostEqual(r2.score, -6.0354309770548538, places=12)

    def test_reference_config_summary(self):
        ref = load_reference()
        summary = {
            "selected_config": {"lm_weight": 0.2, "length_bonus": 0.1, "blank_penalty": 0.6,
                                "score_mode": "sum", "word_boundary_bonus": 0.0},
            "wide_validation_best": {"wide_beam_width": 25, "wide_beam_top_k": 40},
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "summary.json"
            path.write_text(json.dumps(summary))
            cfg = ref.load_config(path)
        self.assertEqual((cfg.lm_weight, cfg.length_bonus, cfg.blank_penalty, cfg.beam_width, cfg.top_k),
                         (0.2, 0.1, 0.6, 25, 40))
        bad = json.loads(json.dumps(summary))
        bad["selected_config"]["score_mode"] = "mean"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.json"
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                ref.load_config(path)

    def test_real_logits_fixture_parity(self):
        ref = load_reference()
        fixture = json.loads(text("tests/data/muharaf/lm/expected_short_line.json"))
        logits_path = ROOT / fixture["fixture"]
        alphabet_path = ROOT / fixture["alphabet_file"]
        min_lm_path = ROOT / fixture["min_lm"]["file"]
        raw = logits_path.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), fixture["logits_sha256"])
        self.assertEqual(hashlib.sha256(alphabet_path.read_bytes()).hexdigest(), fixture["alphabet_sha256"])
        self.assertEqual(hashlib.sha256(min_lm_path.read_bytes()).hexdigest(), fixture["min_lm"]["sha256"])
        steps, classes = fixture["steps"], fixture["classes"]
        self.assertEqual(len(raw), steps * classes * 4)
        values = struct.unpack("<%df" % (steps * classes), raw)
        matrix = [values[t * classes:(t + 1) * classes] for t in range(steps)]
        alphabet = text(fixture["alphabet_file"]).splitlines()
        self.assertEqual(len(alphabet), classes - 1)
        lm = ref.CharNgramLM.load(min_lm_path)
        cfg = ref.LmConfig.from_dict({**fixture["config"]})
        result = ref.decode(matrix, alphabet, lm, cfg)
        self.assertEqual(result.text, fixture["min_lm"]["text"])
        self.assertAlmostEqual(result.score, fixture["min_lm"]["score"], places=9)
        # Full upstream LM parity when the 10 MB JSON is available locally
        # (never committed; see docs/muharaf-ocr.md for its pinned URL/hash).
        full_path = Path(os.environ.get("MUHARAF_CHAR_LM", "")) if os.environ.get("MUHARAF_CHAR_LM") else None
        if full_path and full_path.is_file():
            self.assertEqual(hashlib.sha256(full_path.read_bytes()).hexdigest(), fixture["full_lm"]["sha256"])
            full_lm = ref.CharNgramLM.load(full_path)
            full_result = ref.decode(matrix, alphabet, full_lm, cfg)
            self.assertEqual(full_result.text, fixture["full_lm"]["text"])
            self.assertAlmostEqual(full_result.score, fixture["full_lm"]["score"], places=8)

    def test_cpp_reference_synthetic_and_real_parity(self):
        binary = ROOT / "build" / "test-muharaf-lm"
        if not binary.exists():
            self.skipTest("build/test-muharaf-lm not built")
        # C++ self-test includes the synthetic hand-computed cases.
        proc = subprocess.run([str(binary)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("all synthetic checks passed", proc.stdout)
        fixture = json.loads(text("tests/data/muharaf/lm/expected_short_line.json"))
        proc = subprocess.run([
            str(binary), "decode", "--lm", str(ROOT / fixture["min_lm"]["file"]), "--alphabet",
            str(ROOT / fixture["alphabet_file"]), "--logits", str(ROOT / fixture["fixture"]), "--format", "f32",
            "--steps", str(fixture["steps"]), "--classes", str(fixture["classes"]),
        ], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        row = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(row["text"], fixture["min_lm"]["text"])
        self.assertAlmostEqual(row["score"], fixture["min_lm"]["score"], places=9)
        full_path = Path(os.environ.get("MUHARAF_CHAR_LM", "")) if os.environ.get("MUHARAF_CHAR_LM") else None
        if full_path and full_path.is_file():
            proc = subprocess.run([
                str(binary), "decode", "--lm", str(full_path), "--alphabet",
                str(ROOT / fixture["alphabet_file"]), "--logits", str(ROOT / fixture["fixture"]), "--format", "f32",
                "--steps", str(fixture["steps"]), "--classes", str(fixture["classes"]),
            ], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            row = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertEqual(row["text"], fixture["full_lm"]["text"])
            self.assertAlmostEqual(row["score"], fixture["full_lm"]["score"], places=8)

    def test_lm_wiring(self):
        header = text("src/muharaf_ocr.h")
        for key in ("muharaf_lm_config", "muharaf_lm_decoder_init", "muharaf_lm_decoder_decode",
                    "muharaf_ocr_set_lm", "muharaf_ocr_clear_lm", "muharaf_ocr_last_score"):
            self.assertIn(key, header)
        runtime = text("src/muharaf_ocr.cpp")
        for key in ("muharaf_lm_decoder_decode", "CRISPEMBED_MUHARAF_LM", "muharaf_ocr_set_lm"):
            self.assertIn(key, runtime)
        lm_src = text("src/muharaf_lm.cpp")
        for key in ("char_lm.json", "context_counts", "ngram_counts", "blank_penalty", "logprob"):
            self.assertIn(key, lm_src)
        cli = text("examples/cli/main.cpp")
        self.assertIn("--muharaf-lm", cli)
        self.assertIn("crispembed_ocr_model_set_muharaf_lm", cli)
        self.assertIn("crispembed_ocr_model_set_muharaf_lm", text("src/crispembed.h"))
        self.assertIn("crispembed_ocr_model_set_muharaf_lm", text("src/crispembed.cpp"))
        self.assertIn("add_executable(test-muharaf-lm tests/test_muharaf_lm.cpp)", text("CMakeLists.txt"))
        self.assertIn("muharaf_beam_lm_reference.py", text("docs/muharaf-ocr.md"))
        self.assertIn("CRISPEMBED_MUHARAF_LM", text("docs/environment-variables.md"))


if __name__ == "__main__":
    unittest.main()
