"""Cross-check the published receipts independently of the training workspace."""

import json
from pathlib import Path
import unittest


def report(name):
    folder = Path(__file__).resolve().parents[2] / "docs/validation/nlp/replay"
    return json.loads((folder / (name + ".json")).read_text(encoding="utf-8"))


class ReplayEvidenceTests(unittest.TestCase):
    def test_strata_sum_to_native_totals(self):
        strata = report("split-effect")
        run = report("replay")["context/ar"]
        self.assertEqual(run["parent"], run["weights"])
        for field in ("tokens", "fixed", "broken", "baseline_correct", "candidate_correct"):
            self.assertEqual(sum(row[field] for row in strata.values()), run["evaluation"]["paired"][field])

    def test_matched_controls_and_teacher_receipts(self):
        for seed in (271229, 271230, 271231):
            suffix = "" if seed == 271229 else f"-{seed}"
            results = report("repeats" if suffix else "replay")
            control = results[f"control{suffix}/context/he"]
            self.assertEqual(control["seed"], seed)
            self.assertNotIn("supplement", control)
            for group, name in (("benyehuda7", "thought"), ("benyehuda12", "science")):
                with self.subTest(seed=seed, group=group):
                    candidate = results[f"{group}{suffix}/context/he"]
                    for key in ("seed", "input", "parent", "total", "budget", "splitter", "counts"):
                        self.assertEqual(candidate[key], control[key])
                    self.assertEqual(candidate["dev"][0], control["dev"][0])
                    source, labels = report(name + ".sources"), report(name + ".labels")
                    extra = candidate["supplement"]
                    self.assertEqual(source["split"], "train")
                    self.assertEqual(len(source["works"]), extra["source_groups"])
                    self.assertEqual(extra["raw"], source["output_sha256"])
                    self.assertEqual(extra["raw"], labels["input_sha256"])
                    self.assertEqual(extra["annotated"], labels["output_sha256"])
                    for split in ("test", "dev"):
                        self.assertFalse(labels["counts"][split])
                    self.assertEqual(extra["counts"]["surfaces"], labels["counts"]["train"]["surfaces"])
                    pair = report(f"{group}{suffix}-paired")
                    for side, run in (("baseline", control), ("candidate", candidate)):
                        self.assertEqual(pair["sha256"][side], run["summary"]["sha256"])
                        self.assertEqual(pair["sha256"]["data"], run["evaluation"]["paired"]["sha256"]["data"])
                        self.assertEqual(pair["tokens"], run["summary"]["tokens"])
                        self.assertEqual(pair[side + "_correct"], run["summary"]["correct"])
                    self.assertEqual(pair["candidate_correct"] - pair["baseline_correct"],
                                     pair["fixed"] - pair["broken"])

    def test_sentences_stay_paired_across_seeds(self):
        from hebrew_stability import stability
        gold = [["A", "B", None], ["C"]]
        before = [["B", "B", "X"], ["X"]]
        after = [["A", "X", "Y"], ["C"]]
        result = stability(gold, [before, before], [after, [after[0], ["X"]]])
        self.assertEqual(result["scored_sentences"], 2)
        self.assertEqual(result["unique_positions"], 3)
        self.assertEqual(result["fixed"], 3)
        self.assertEqual(result["broken"], 2)
        self.assertEqual(result["fixed_every_seed"], 1)
        self.assertEqual(result["broken_every_seed"], 1)
        with self.assertRaises(ValueError):
            stability(gold, [before], [after, after])
