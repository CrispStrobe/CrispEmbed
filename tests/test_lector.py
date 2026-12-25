"""Offline checks for page profiles and historical line comparisons."""
import json
import math
from pathlib import Path
import runpy
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
ocr = runpy.run_path(str(ROOT / "tools/historical_ocr.py"))
converter = ocr["CONVERTER"]
sample = runpy.run_path(str(ROOT / "tests/test_qwen35_medusa.py"))["_sample_config"]


class Lector(unittest.TestCase):
    def test_schemas(self):
        for name, (revision, version, side) in converter["LECTOR"].items():
            small = version == 9
            config = sample()
            t = config["text_config"]
            if small:
                t.update(hidden_size=2048, intermediate_size=6144, num_hidden_layers=24,
                         num_attention_heads=8, num_key_value_heads=2, linear_num_value_heads=16,
                         mtp_num_hidden_layers=1, layer_types=t["layer_types"][:24])
                config["vision_config"]["out_hidden_size"] = 2048
            profile = dict(name=name, source_model="julioalonzom/" + name,
                           source_revision=revision, format_version=version)
            text, vision = converter["validate_config"](config, profile)
            schema = converter["_medusa02_profile"]().dense_schema(text, vision)
            self.assertEqual(len(schema), 617 if small else 723)
            self.assertEqual(sum(math.prod(v) for v in schema.values()), 2213241664 if small else 4539265536)
            self.assertEqual(len({converter["tensor_name"](k) for k in schema}), len(schema))
            t["num_key_value_heads"] += 1
            with self.assertRaises(ValueError):
                converter["validate_config"](config, profile)

    def test_pin_and_prompt(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "prompt.txt").write_text("wrong")
            (root / "generation_config.json").write_text(json.dumps({"eos_token_id": [248046, 248046]}))
            for name, (revision, _, _) in converter["LECTOR"].items():
                for pin in (revision, "0" * 40):
                    with self.assertRaises(ValueError):
                        converter["lector_profile"](root, name, "julioalonzom/" + name, pin)

    def test_diplomatic(self):
        raw = "ſæculum œ ẽ ᾧ בּ ^[⟦M⟧ iii]"
        result = ocr["reading"]("test", raw, "context_limit", [0, 0, 40, 10])
        self.assertEqual(result["raw"], raw)
        self.assertTrue(result["search"].startswith("saeculum oe ẽ"))
        self.assertTrue(result["review"])

    def test_stage_selector(self):
        for path, snippet in {
            "src/crispembed.h": "#define CRISPEMBED_OCR_ENGINE_LECTOR 27",
            "crispembed-sys/src/lib.rs": "CRISPEMBED_OCR_ENGINE_LECTOR: c_int = 27;",
            "crispembed/src/lib.rs": "OCR_ENGINE_LECTOR: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_LECTOR;",
            "python/crispembed/_binding.py": "OCR_ENGINE_LECTOR = 27",
            "python/crispembed/__init__.py": '"OCR_ENGINE_LECTOR"',
            "flutter/crispembed/lib/src/crispembed.dart": "crispOcrEngineLector = 27;",
            "examples/cli/main.cpp": 'if (n == "lector") return 27;',
            "examples/server/server.cpp": 'if (n == "lector") return 27;',
        }.items():
            self.assertIn(snippet, (ROOT / path).read_text(), path)

    def test_regions(self):
        self.assertEqual(ocr["regions"]((5, 6), None), [[0, 0, 5, 6]])
        for box in ([-1, 0, 3, 5], [0, 0, 8, 1], [1, 1, 1, 2]):
            with self.assertRaises(ValueError):
                ocr["regions"]((5, 6), [box])


if __name__ == "__main__":
    unittest.main()
