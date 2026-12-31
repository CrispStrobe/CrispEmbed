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
        self.assertIn("#define CRISPEMBED_OCR_ENGINE_COUNT 29", text("src/crispembed.h"))

    def test_registry_and_gate(self):
        mgr = text("examples/cli/model_mgr.cpp")
        self.assertIn('"waraqa-v1", "waraqa-v1-f32.gguf"', mgr)
        self.assertIn("CRISPEMBED_WARAQA_OCR", text("src/crispembed.cpp") + text("examples/cli/main.cpp"))
        arch = text("src/crispembed.cpp")
        self.assertIn('if (arch == "waraqa") return OCR_MODEL_WARAQA;', arch)
        self.assertIn("waraqa_ocr_init(path, n_threads)", arch)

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


if __name__ == "__main__":
    unittest.main()
