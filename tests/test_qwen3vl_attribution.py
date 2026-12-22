"""Offline checks for the Qwen3-VL 2B drift attribution. No model or network."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest

LANE = Path(__file__).parent / "results/ocr-portfolio/qwen3vl/20261222"
spec = importlib.util.spec_from_file_location("qwen3vl_attribute", LANE / "attribute.py")
att = importlib.util.module_from_spec(spec)
spec.loader.exec_module(att)


class Attribution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = att.load()
        cls.report = att.analyse(*cls.data)

    def changed(self, edit):
        arms, logs, storage = copy.deepcopy(self.data)
        edit(arms, logs, storage)
        return att.analyse(arms, logs, storage)

    def test_committed_receipt_is_current(self):
        self.assertEqual(json.loads((LANE / "attribution.json").read_text(encoding="utf-8")), self.report)

    def test_vision_loss_is_shared_and_position_is_only_part_of_it(self):
        self.assertTrue(all(self.report["vision_same_in_q8_and_q4"].values()))
        self.assertEqual(self.report["position"]["first_below_limit"], {
            "f16": "vis_layer_17", "q8_0": "vis_layer_3", "q8_0-pos": "vis_layer_10", "q8_0-tower": "vis_layer_17"})
        first = self.report["position"]["loss"]["vis_layer_0"]
        self.assertGreater(first["q8_0"], first["q8_0-pos"])
        self.assertGreater(first["q8_0-pos"], first["q8_0-tower"])

    def test_largest_growth_is_block_10(self):
        for arm in ("q8_0", "q8_0-pos"):
            self.assertEqual(self.report["block_growth"][arm][0]["after"], "vis_layer_10")

    def test_q4_decoder_drifts_from_a_clean_input(self):
        row = self.report["decoder"]["q4_k"]
        self.assertTrue(row["input_equals_f16"])
        self.assertEqual(row["first_below_limit"], "llm_layer_0")
        self.assertLess(row["last_logits"], 0.94)
        self.assertFalse(row["exact_tokens"])

    def test_vision_difference_between_quants_is_reported(self):
        def edit(arms, logs, storage):
            arms["q4_k"]["stages"]["vis_layer_5"]["max_abs"] += 1
        self.assertFalse(self.changed(edit)["vision_same_in_q8_and_q4"]["plain"])

    def test_pass_difference_is_reported(self):
        def edit(arms, logs, storage):
            logs["arms"]["q4_k"]["taps_changed_between_passes"] = ["last_logits"]
        self.assertFalse(self.changed(edit)["kv"]["taps_identical_with_and_without_cache_writes"])

    def test_bad_evidence_is_rejected(self):
        def no_tap(arms, logs, storage):
            del arms["f16"]["stages"]["last_logits"]

        def no_arm(arms, logs, storage):
            del arms["q4_k-pos"]

        def wrong_verdict(arms, logs, storage):
            arms["q8_0"]["stages"]["vis_layer_10"]["status"] = "PASS"

        def wrong_tokens(arms, logs, storage):
            logs["arms"]["q4_k"]["tokens"] = logs["reference_tokens"]

        for edit in (no_tap, no_arm, wrong_verdict, wrong_tokens):
            with self.subTest(edit.__name__), self.assertRaises(ValueError):
                self.changed(edit)


if __name__ == "__main__":
    unittest.main()
