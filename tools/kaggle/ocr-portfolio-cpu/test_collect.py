import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import collect


class TestReduction(unittest.TestCase):
    def test_invoice_separators_preserve_numbers_and_hyphens(self):
        from layout import table_text, digits
        text = "| 2026-0417 | Fine-grain | |---|:---:| | -12,30 | 4 |"
        self.assertEqual(table_text(text), "2026-0417 Fine-grain -12,30 4")
        self.assertEqual(digits(text), "2026041712304")

    def test_incomplete_upstream(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "internvl2-fresh-compare.json").write_text('{"status":"failed_or_incomplete"}')
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                collect.internvl(root)

    def test_repeated_heading_without_stderr_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model.jsonl").write_text(json.dumps(dict(page="p.png", length=11, repeat=False)))
            log = root / "model-p.png.log"
            log.write_text("a b c a b c\n---\nlog")
            page = collect.samples(root)["model"]["p.png"]
            self.assertEqual(page["opening_trigram_count"], 2)
            self.assertFalse(page["repeat"])
            log.write_text("old\n---\nlog")
            with self.assertRaises(ValueError):
                collect.samples(root)

    def test_page_worker_precedes_matching_stage_probe(self):
        with patch.dict(os.environ):
            import portfolio
        name = "granite-vision-3.3-2b-q8_0"
        self.assertIn(name, portfolio.PROBES)
        with patch.object(portfolio, "SHARD", "pages"), patch.object(portfolio, "pages") as pages, \
                patch.object(portfolio, "precision") as precision:
            portfolio.worker(name, "scratch")
            pages.assert_called_once_with(name, "scratch")
            precision.assert_not_called()

    def test_q4_control_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model-q4_k.json").write_text(json.dumps({
                "all-vision": dict(tensors=["vis.block"], bytes_added=12, rc=0)}))
            (root / "model-q4_k-all-vision.log").write_text("layer: cos=1.0 PASS")
            row = collect.controls(root)["model-q4_k-all-vision"]
            self.assertEqual(row["promoted"], ["vis.block"])
            self.assertEqual(row["bytes_added"], 12)

    def test_scoped_text_extraction(self):
        tagged = "<PAGE><BLOCK>text[33, 196, 636, 740]<FORK>The quick brown fox jumps over the lazy dog. 12345"
        self.assertTrue(collect.fox("unlimited-ocr2", tagged)["fox_exact"])
        self.assertFalse(collect.fox("other", tagged)["fox_exact"])
        self.assertTrue(collect.fox("firered-ocr", "785,3974,13876,38835,34208,916")["token_id_fallback"])
    def test_interleaved_loader(self):
        log = "layer: cos=1.0 cos_globcrispembed_diff: loaded 45 tensors from ref.gguf\n=1.0 PASS"
        self.assertEqual(collect.describe(log)["counts"], {"PASS": 1})

    def test_strict_stage_status_survives_repeat(self):
        log = """[a] FAIL diff logits cos=0.1 FAIL
        diff logits: cos_min=0.91 max_abs=3.0 FAIL
        diff logits: cos_min=0.999 max_abs=0.05 PASS"""
        result = collect.describe(log)
        self.assertEqual(result["counts"], {"FAIL": 1})
        self.assertEqual(result["stages"]["logits"]["max_abs"], 3.0)

    def test_missing_is_not_zero_cosine(self):
        log = "stem cos_min=0 |mine|=0 |ref|=0 FAIL\nhead cos_min=nan FAIL"
        self.assertEqual(collect.describe(log)["counts"], {"unavailable": 2})
        self.assertEqual(collect.describe("No vision tensors")["counts"], {})

    def test_truncated_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "python.json").write_text(json.dumps(dict(generated=[1, 2], source="s", weights="w")))
            (root / "native.json").write_text(json.dumps(dict(f16=dict(tokens=[1]))))
            (root / "f16.log").write_text("")
            row = collect.controls(root)["f16"]
            self.assertFalse(row["exact"])
            self.assertEqual(row["first_token_difference"], 1)

    def test_regions_are_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "parseq.jsonl").write_text("\n".join(json.dumps(dict(
                variant=str(i), text=t, truth="a b", rc=0)) for i, t in enumerate(
                ["regions=2 mean_conf=0.91\na\nb", "regions=0 mean_conf=0.00"])))
            results = collect.samples(root)["parseq"]
            self.assertEqual(results["0"]["edits"], 0)
            self.assertIsNone(results["1"]["edits"])


if __name__ == "__main__":
    unittest.main()
