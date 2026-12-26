"""Offline receipt integrity only. A recorded failure remains a failed comparison."""
import itertools
import json
import math
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent / "results" / "lector"
CASES = {"latin", "long-s"}
PUBLISHED = {"f16": .98, "q8_0": .97, "q4_k": .94}
SINGLE = {"vision-f16", "attention-q8", "tied-q8", "gates-f16", "delta-qkv-q8"}
FOLLOWUP = {"down-q8", "delta-out-q8", "mlp-q8", "attention-down-q8", "tied-attention-q8"}


def read(name, file):
    return json.loads((ROOT / name / (file + ".json")).read_text(encoding="utf-8"))


def stages(layers, probes, count):
    names = {"input.pixel_values", "input.image_grid_thw", "prefill.vision.embedded", "prefill.vision.merger"}
    names.update(f"prefill.vision.layer.{i}" for i in range(24))
    names.update(f"generated.scores.{i}" for i in range(count))
    for prefix in ["prefill"] + [f"generated.probe.{i}" for i in probes]:
        names.update(prefix + "." + k for k in ("decoder.inputs_embeds", "decoder.norm", "logits"))
        for i in range(layers):
            names.add(f"{prefix}.decoder.layer.{i}")
            fields = ("keys", "values") if i % 4 == 3 else ("conv_states", "recurrent_states")
            names.update(f"{prefix}.cache.{i}.{field}" for field in fields)
    return names


class Evidence(unittest.TestCase):
    def check_receipt(self, model, file, layers):
        report, pin = read(model, file), read(model, "verified")
        self.assertEqual(report["build"]["mode"], "portable")
        self.assertEqual(report["strict"], {"cos_min": .99999, "max_abs": .002, "calibrated": False})
        for key in ("revision", "hub_revision"):
            self.assertEqual(report[key], pin[key])
        for kind in PUBLISHED:
            for field in ("sha256", "bytes", "filename", "overrides"):
                self.assertEqual(report["recipes"][kind][field], pin["files"][kind][field])
        variants = set(PUBLISHED) | (FOLLOWUP if file == "step6" else SINGLE)
        self.assertCountEqual([(r["variant"], r["case"]) for r in report["results"]],
                              itertools.product(variants, CASES))
        for r in report["results"]:
            with self.subTest(model=model, file=file, variant=r["variant"], case=r["case"]):
                ref = report["reference"][r["case"]]
                self.assertEqual(ref["source_sha256"], pin["source_sha256"])
                self.assertTrue(ref["decode_probes"]["observer_off_ids_scores_exact"])
                self.assertEqual(ref["dtype"], "bfloat16")
                ids = ref["generated_ids"]
                self.assertEqual(ids[-1], 248046)
                self.assertTrue(ref["reached_eos"])
                self.assertEqual(r["expected_steps"], len(ids))
                self.assertEqual(r["size"], report["recipes"][r["variant"]]["bytes"])
                self.assertEqual(len(r["teacher_ids"]), len(ids))
                self.assertEqual(r["teacher_mismatches"], sum(x != y for x, y in zip(ids, r["teacher_ids"])))
                self.assertEqual(len(r["ids"]), len(r["confidence"]))
                aligned = min(len(ids), len(r["ids"]))
                for i in range(aligned):
                    if ids[i] != r["ids"][i]:
                        aligned = i + 1
                        break
                self.assertGreater(aligned, 0)
                self.assertEqual(r["aligned_free_steps"], aligned)
                probes = [1, 6] if file == "step6" else [1]
                self.assertEqual(ref["decode_probes"]["steps"], probes)
                expected = {("teacher", k) for k in stages(layers, probes, len(ids))}
                expected.add(("head", "prefill.logits"))
                expected.update(("free", f"generated.scores.{i}") for i in range(aligned))
                rows = r["stages"]
                self.assertCountEqual([(x[0], x[1]) for x in rows], expected)
                self.assertTrue(all(len(x) == 11 and x[2] > 0 and all(map(math.isfinite, x[3:10])) for x in rows))
                self.assertEqual(sum(not x[-1] for x in rows), r["strict_failures"])
                self.assertTrue(all(not x[-1] or (x[3] >= .99999 and x[5] <= .002) for x in rows))
                self.assertEqual(r["threshold"], PUBLISHED.get(r["variant"], .94))
                for scope in ("teacher", "free"):
                    scores = [x for x in rows if x[0] == scope and x[1].startswith("generated.scores.")]
                    self.assertTrue(all(x[2] == 248320 for x in scores))
                    self.assertEqual(list(min((x[3], x[1]) for x in scores)), r[scope + "_min"])
                exact = r["text"] == ref["decoded"] and r["ids"] == ids and "stop=1 " in r["free"]
                self.assertEqual(r["status"], (3 if r["strict_failures"] else 0) if exact else 1)
                self.assertEqual(r["final_pass"], exact and min(r["teacher_min"][0], r["free_min"][0]) > r["threshold"])

    def test_published_and_trials(self):
        self.check_receipt("lector-2b-v1", "portable", 24)
        self.check_receipt("lector-2b-v1", "step6", 24)
        self.check_receipt("lector-4b-v2", "portable", 32)

    def test_divergence_is_retained(self):
        run = read("lector-2b-v1", "step6")
        ref = run["reference"]["long-s"]
        self.assertTrue(all(v["same_worker_exact"] for v in run["reference"].values()))
        self.assertFalse(read("lector-2b-v1", "cross-worker")["reference"]["anchor_exact"])
        self.assertEqual(ref["top5"][6]["ids"][:2], [733, 271])
        rows = {r["variant"]: r for r in run["results"] if r["case"] == "long-s"}
        self.assertEqual(rows["q4_k"]["ids"][6], 271)
        mixed = rows["tied-attention-q8"]
        self.assertEqual(mixed["ids"], ref["generated_ids"])
        self.assertEqual(mixed["teacher_ids"][6], 271)
        four = read("lector-4b-v2", "portable")
        self.assertTrue(all(r["observer_off_exact"] for r in four["results"]))
        second = {r["variant"]: r for r in four["results"] if r["case"] == "long-s"}
        self.assertEqual(second["q4_k"]["ids"][7], 271)
        self.assertEqual(second["q4_k"]["teacher_ids"][7], 198)
        self.assertEqual(second["attention-q8"]["ids"], four["reference"]["long-s"]["generated_ids"])
        failed = read("lector-4b-v2", "incomplete")
        self.assertEqual(set(failed["errors"]), set(failed["logs"]))
        self.assertEqual(len(failed["errors"]), 16)


if __name__ == "__main__":
    unittest.main()
