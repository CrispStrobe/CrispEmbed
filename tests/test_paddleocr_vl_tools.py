"""Weight-free controls for the PaddleOCR-VL converter metadata and suite inputs."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TEMPLATE_TAIL = '{%%- if add_generation_prompt -%%}\n    {{- "%s" -}}\n{%%- endif -%%}\n'


class ConverterTemplateTest(unittest.TestCase):
    def setUp(self):
        self.converter = load("convert_paddleocr_vl", "models/convert-paddleocr-vl-to-gguf.py")

    def prompt_for(self, literal, as_tokenizer_config=False):
        with tempfile.TemporaryDirectory() as tmp:
            text = "{{- cls_token -}}\n" + TEMPLATE_TAIL % literal
            if as_tokenizer_config:
                (Path(tmp) / "tokenizer_config.json").write_text(json.dumps({"chat_template": text}))
            else:
                (Path(tmp) / "chat_template.jinja").write_text(text)
            return self.converter.generation_prompt(tmp)

    def test_v10_trailing_space(self):
        self.assertEqual(self.prompt_for("Assistant: "), "Assistant: ")

    def test_v15_newline_escape(self):
        self.assertEqual(self.prompt_for("Assistant:\\n"), "Assistant:\n")
        self.assertEqual(self.prompt_for("Assistant:\\n", as_tokenizer_config=True), "Assistant:\n")

    def test_missing_template_records_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(self.converter.generation_prompt(tmp))


class ConverterNormalizerTest(unittest.TestCase):
    def test_space_prefix(self):
        converter = load("convert_paddleocr_vl", "models/convert-paddleocr-vl-to-gguf.py")
        replace_only = {"normalizer": {"type": "Sequence", "normalizers": [
            {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"}]}}
        prepend = {"normalizer": {"type": "Sequence", "normalizers": [
            {"type": "Prepend", "prepend": "\u2581"},
            {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"}]}}
        self.assertFalse(converter.normalizer_prepends_space(replace_only))
        self.assertTrue(converter.normalizer_prepends_space(prepend))
        self.assertFalse(converter.normalizer_prepends_space({}))


class SuiteInputsTest(unittest.TestCase):
    def test_cases_exist(self):
        cases = json.loads((ROOT / "tests/fixtures/paddleocr-vl/cases.json").read_text(encoding="utf-8"))["cases"]
        validate = load("paddleocr_vl_validate", "tools/paddleocr_vl_validate.py")
        self.assertEqual(len({c["id"] for c in cases}), len(cases))
        suite = load("paddleocr_vl_suite", "tools/paddleocr_vl_suite.py")
        for case in cases:
            self.assertEqual(("image" in case) + ("source" in case), 1, case["id"])
            path = case.get("image", case.get("source"))
            self.assertTrue((ROOT / path).is_file(), path)
            self.assertIn(case["task"], validate.PROMPTS)
            if "gold_file" in case:
                self.assertTrue((ROOT / case["gold_file"]).is_file())
            if "gold_json" in case:
                gold = json.loads((ROOT / case["gold_json"]).read_text(encoding="utf-8"))
                self.assertTrue(gold["text"].strip())
            for arm in case.get("arms", []):
                self.assertIn(arm, suite.ARMS)

    def test_production_decode_comparison(self):
        suite = load("paddleocr_vl_suite", "tools/paddleocr_vl_suite.py")
        native = {"grid_thw": [1, 2, 4], "input_ids": [1, 2], "token_ids": [3, 4, 3, 4],
                  "eos": True, "capped": False, "text": "ab\nab\n", "raw_text": "ab\nab\n</s>"}
        self.assertTrue(suite.same_native_decode(native, dict(native)))
        self.assertFalse(suite.same_native_decode(native, dict(native, token_ids=[3, 4, 3])))
        self.assertFalse(suite.same_native_decode(native, dict(native, eos=False)))
        self.assertFalse(suite.same_native_decode(native, {}))
        self.assertEqual(suite.ARMS["default"], ({}, 1))
        self.assertEqual(suite.ARMS["default-production-decode"], ({}, 0))
        self.assertEqual(suite.ARMS["default-ngram-3"],
                         ({"CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM": "3"}, 0))

    def test_persistent_graph_evidence(self):
        suite = load("paddleocr_vl_suite", "tools/paddleocr_vl_suite.py")
        run = {"grid_thw": [1, 2, 4], "input_ids": [1, 2], "token_ids": [3, 4, 3, 4],
               "eos": True, "capped": False, "text": "ab\nab\n", "raw_text": "ab\nab\n</s>"}
        native = dict(run, runs=[dict(run), dict(run)])
        control = suite.decode_graph_counts("[qwen2vl-bench] decode_graphs: reuse=0 builds=3 steps=3\n" * 2)
        candidate = suite.decode_graph_counts("[qwen2vl-bench] decode_graphs: reuse=1 builds=1 steps=3\n" * 2)
        self.assertTrue(suite.decode_graph_ab(native, native, control, candidate)["pass"])
        self.assertFalse(suite.decode_graph_ab(native, native, control, control)["pass"])
        self.assertFalse(suite.decode_graph_ab(native, native, control, candidate[:1])["pass"])
        self.assertFalse(suite.decode_graph_ab(native, native, control, [])["pass"])
        changed = dict(native, runs=[run, dict(run, text="different")])
        self.assertFalse(suite.decode_graph_ab(native, changed, control, candidate)["pass"])
        capped = dict(native, eos=False, capped=True, runs=[dict(run, eos=False, capped=True)] * 2)
        self.assertFalse(suite.decode_graph_ab(capped, capped, control, candidate)["pass"])
        equal_counts = suite.decode_graph_counts("[qwen2vl-bench] decode_graphs: reuse=1 builds=3 steps=3\n" * 2)
        self.assertFalse(suite.decode_graph_ab(native, native, control, equal_counts)["pass"])

    def test_text_metrics(self):
        validate = load("paddleocr_vl_validate", "tools/paddleocr_vl_validate.py")
        m = validate.text_metrics("abc def", "abd def")
        self.assertEqual((m["character_errors"], m["word_errors"]), (1, 1))
        self.assertFalse(m["exact"])


if __name__ == "__main__":
    unittest.main()
