"""Offline checks for the Qwen3-VL 2B matched-logit fox receipt. No model or network."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

LANE = Path(__file__).parent / "results/ocr-portfolio/qwen3vl/20261222"
sys.path.insert(0, str(LANE))
import fox  # noqa: E402
import recipes  # noqa: E402


class Fox(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.arms, cls.native, cls.storage = fox.load()

    def test_every_planned_arm_is_present_once(self):
        planned = {(n, a if isinstance(a, str) else "rules") for n, _, a in recipes.fox_arms()}
        self.assertEqual(set(self.arms), planned)
        self.assertEqual(len(self.data["arms"]), len(planned))
        self.assertEqual(self.data["fox_restored"]["skipped"], [])
        self.assertTrue(self.data["fox_restored"]["identical"] and self.data["fox_reference"]["exact"])

    def test_missing_pages_stay_visible(self):
        self.assertIn("NameError", self.data["ended_with"])
        self.assertFalse({"page", "page_reference", "text", "done"} & set(self.data))

    def test_receipt_is_in_written_form(self):
        self.assertEqual((LANE / "fox.json").read_text(encoding="utf-8"), fox.write(self.data))

    def test_handoff_tables_are_current(self):
        text = (LANE / "HANDOFF.md").read_text(encoding="utf-8")
        for part in fox.tables():
            self.assertIn(part, text)
        size = recipes.file_bytes(recipes.Q4 + [(recipes.FFN, "q8_0")], self.storage)
        self.assertIn(f"it would take {size:,} bytes", text)

    def test_first_choice_against_native(self):
        differ = {n for n in recipes.NATIVE if (self.arms[n, "kernel"]["margin"] > 0) != self.native[n]["exact"]}
        self.assertEqual(differ, {"q4_k-pos", "q4_k-tower"})

    def test_vision_loss_does_not_change_choices(self):
        for (name, act), arm in self.arms.items():
            if name.startswith("v-"):
                self.assertEqual(arm["logits"]["flips"], 0, name)
                self.assertGreater(arm["logits"]["cos_min"], 0.999, name)

    def test_decoder_groups(self):
        def low(name):
            return self.arms[name, "kernel"]["logits"]["cos_min"]
        best = {n for n in recipes.DECODER if low(n) > 0.84}
        self.assertEqual(best, {"d-q4-down-q8", "d-q4-ffn-q8", "d-q4-layers-0-2-q8"})
        self.assertGreater(low("d-q4-down-q8"), 0.94)
        self.assertLess(low("d-q4-layers-0-2-q8"), 0.94)
        for op in "qkvo":
            self.assertLess(self.arms[f"d-q4-{op}-q8", "kernel"]["margin"], 0)

    def test_reduce_reads_only_rows(self):
        stage = dict(cos=1.0, below=0, rows=2, worst=0, norms=[1.0, 1.0], max_abs=0.0)
        rows = [dict(kind="setup", gpu="x"), dict(kind="fox", arm="a", act="none", margin=1.0, logits={}, stages={"s": stage}, tokens=None)]
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "log"
            log.write_text("noise\n" + "".join(f"ROW {json.dumps(r)}\n" for r in rows) + "ValueError: bad\n")
            got = fox.reduce(log, log)
        self.assertEqual(got["arms"][0]["stages"]["s"], [1.0, 0, 0, 1.0, 1.0, 0.0])
        self.assertEqual((got["setup"]["gpu"], got["ended_with"]), ("x", "ValueError: bad"))
        self.assertEqual(json.loads(fox.write(got)), got)


if __name__ == "__main__":
    unittest.main()
