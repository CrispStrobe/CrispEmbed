import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest


_path = Path(__file__).resolve().parents[1] / "tools" / "salamanca_canine.py"
_spec = importlib.util.spec_from_file_location("salamanca_canine", _path)
canine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(canine)


class CanineContractTest(unittest.TestCase):
    def test_codepoints_preserve_marks_spaces_and_non_bmp_characters(self):
        context = canine.context("ai\u0304am ", "𝔄nima")
        self.assertEqual(context, "ai\u0304am ↵𝔄nima")
        ids, mask = canine.encode(context)
        expected = [0xE000, 97, 105, 772, 97, 109, 32, 0x21B5, 0x1D504, 110, 105,
                    109, 97, 0xE001]
        self.assertEqual(ids, expected + [0] * (128 - len(expected)))
        self.assertEqual(mask, [1] * len(expected) + [0] * (128 - len(expected)))

    def test_windows_count_codepoints(self):
        left, right = "a" * 50 + "𝔄", "𝔅" + "b" * 50
        text = canine.context(left, right)
        self.assertEqual(text, "a" * 39 + "𝔄↵𝔅" + "b" * 39)

    def test_rejects_empty_lines_and_embedded_boundaries(self):
        for bad in ("", " ", "a\x00b", "a\ue003b", "a\nb", "a↵b", "\ud800"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                canine.context(bad, "ordo")

    def test_uses_the_published_threshold(self):
        cutoff = math.log(canine.THRESHOLD / (1 - canine.THRESHOLD))
        self.assertTrue(canine.prediction(cutoff + 0.001)["proposed_join"])
        self.assertFalse(canine.prediction(cutoff - 0.001)["proposed_join"])
        self.assertEqual(canine.prediction(-1000)["nonbreaking_score"], 0)
        self.assertEqual(canine.prediction(1000)["nonbreaking_score"], 1)
        with self.assertRaises(ValueError):
            canine.prediction(float("nan"))

    def test_receipt_rejects_an_unqualified_or_replaced_graph(self):
        with tempfile.TemporaryDirectory() as output:
            graph = Path(output) / "model.onnx"
            graph.write_bytes(b"test graph")
            receipt = dict(
                schema=canine.PARITY_SCHEMA,
                weights={"sha256": canine.WEIGHTS_SHA256},
                graph_input_shape=[4, 128],
                threshold=canine.THRESHOLD,
                decision_mismatches=1,
                max_logit_error=0.0,
                graph_sha256=canine.sha256(graph),
                pairs=[{"id": "test"}],
            )
            path = graph.with_name("parity.json")
            path.write_text(json.dumps(receipt))
            with self.assertRaises(ValueError):
                canine.verify_export(graph)
            receipt["decision_mismatches"] = 0
            path.write_text(json.dumps(receipt))
            canine.verify_export(graph)
            graph.write_bytes(b"changed graph")
            with self.assertRaises(ValueError):
                canine.verify_export(graph)


if __name__ == "__main__":
    unittest.main()
