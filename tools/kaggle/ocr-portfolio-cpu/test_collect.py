import json
from pathlib import Path
import tempfile
import unittest

import collect


class TestReduction(unittest.TestCase):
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
