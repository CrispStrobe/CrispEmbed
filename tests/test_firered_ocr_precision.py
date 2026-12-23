import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import firered_ocr_precision as precision
import firered_ocr_hosted as hosted


class Precision(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ref = self.root / "example"
        self.ids = [0, 151645]
        self.a = np.array([1., 0.], dtype="<f4")
        np.save(self.ref, np.stack([self.a, self.a]))
        np.save(self.ref.with_suffix(".merger.npy"), self.a)
        self.a.tofile(self.root / "c0_vis_merger_output.f32")
        self.a.tofile(self.root / "c0_prefill_logits_last.f32")
        self.decode = self.root / "c0_decode1_logits.f32"
        self.a[::-1].tofile(self.decode)

    def test_minimum_includes_last_position(self):
        row = precision.score(self.root, self.ref, self.ids)
        self.assertEqual(row["cosines"], [1., 0.])
        self.assertEqual(row["minimum"], 0.)
        self.assertEqual(row["changed"], [1])
        self.assertEqual(row["reference_choice_changes"], [1])
        self.assertEqual(row["merger_cosine"], 1.)

    def test_missing_and_invalid(self):
        for bad in ([0., 0.], [1., np.nan], [1.]):
            np.array(bad, dtype="<f4").tofile(self.decode)
            with self.assertRaises(ValueError):
                precision.score(self.root, self.ref, self.ids)
        self.decode.unlink()
        with self.assertRaisesRegex(ValueError, "decode count"):
            precision.score(self.root, self.ref, self.ids)

    def test_private_transfer_gate(self):
        old = json.loads((Path(__file__).parent.parent / hosted.LANE / "hosted-ngram.json").read_text(
            encoding="utf-8"))
        report = dict(finished=True, build_mode="portable", source=old["source"],
                      source_files=old["source_sha256"], models=old["models"], precision={}, steps={})
        for kind, bar in precision.BARS.items():
            exact = kind != "q4_k"
            sim = 1.0 if exact else bar
            row = dict(cases={}, bar=bar, minimum=sim, passes_cosine=exact, same_decoded_controls=exact)
            if exact:
                row["private_parts"] = [[f"firered-{kind}.gguf.part000", old["models"][kind]["bytes"], "00"*32]]
            for case, ref in old["upstream"]["cases"].items():
                n = len(ref["ids"])
                row["cases"][case] = dict(cosines=[sim]*n, minimum=sim, positions=n, worst_index=0,
                                          merger_cosine=1., reference_ids_exact=True)
                report["steps"][f"precision-{kind}-{case}"] = {"rc": 0}
            report["precision"][kind] = row
        self.assertEqual(precision.verify_report(report, old), ["f16", "q8_0"])
        row["passes_cosine"] = True
        with self.assertRaisesRegex(ValueError, "decision"):
            precision.verify_report(report, old)
        row["passes_cosine"] = False
        report["precision"]["q8_0"]["cases"]["table"]["cosines"].pop()
        with self.assertRaisesRegex(ValueError, "partial logit"):
            precision.verify_report(report, old)

    def test_retained_portable_panel(self):
        lane = Path(__file__).resolve().parents[1] / hosted.LANE
        old = json.loads((lane / "hosted-ngram.json").read_text(encoding="utf-8"))
        folder = lane / "position"
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(precision.verify_report(report, old), ["f16", "q8_0"])
        for kind, row in report["precision"].items():
            inventory = json.loads((folder / f"{kind}-inventory.json").read_text(encoding="utf-8"))
            precision.verify_layout(inventory)
            self.assertEqual(len(inventory), 625)
            self.assertEqual(row["tensors"], len(inventory))
            cases = row["cases"].values()
            self.assertEqual(sum(r["positions"] for r in cases), 752)
            self.assertFalse(any(r["reference_choice_changes"] for r in cases))
            self.assertEqual(sum(len(r["changed"]) for r in cases), int(kind == "q4_k"))

    def test_quantized_panel_changes_only_decoder_projection_types(self):
        folder = Path(__file__).resolve().parents[1] / hosted.LANE / "position"
        q8, q4 = (json.loads((folder / f"{q}-inventory.json").read_text(encoding="utf-8"))
                  for q in ("q8_0", "q4_k"))
        self.assertEqual(set(q8), set(q4))
        projections = ("attn_k", "attn_o", "attn_q", "attn_v", "ffn_down", "ffn_gate", "ffn_up")
        changed = {f"l.blk.{i}.{p}.weight" for i in range(28) for p in projections}
        self.assertEqual({name for name in q8 if q8[name] != q4[name]}, changed)
        for name in changed:
            self.assertEqual((q8[name][0], q4[name][0]), ("Q8_0", "Q4_K"))
            self.assertEqual(q8[name][1], q4[name][1])

    def test_incomplete_inventory(self):
        with self.assertRaisesRegex(ValueError, "source tensor set"):
            precision.expected_shapes({})
        with self.assertRaisesRegex(ValueError, "keys or dimensions"):
            precision.verify_layout({"v.patch_embed.weight": ["F16", [1536, 1024]]})

    def test_bundle(self):
        folder = self.root / "out"
        hosted.prepare("account", folder, "precision")
        source = (folder / "firered.py").read_text(encoding="utf-8")
        compile(source, "firered.py", "exec")
        self.assertIn("\nPRECISION = True\n", source)
        self.assertIn("\nSMOKE = False\n", source)
        meta = json.loads((folder / "kernel-metadata.json").read_text())
        self.assertEqual((meta["is_private"], meta["enable_gpu"]), ("true", "false"))


if __name__ == "__main__":
    unittest.main()
