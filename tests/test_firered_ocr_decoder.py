import fnmatch
import json
from pathlib import Path
import tempfile
import unittest

import firered_ocr_decoder as decoder
import firered_ocr_hosted as hosted


class Decoder(unittest.TestCase):
    def test_interventions_partition_real_inventory(self):
        lane = Path(__file__).resolve().parents[1] / hosted.LANE
        q4, q8 = (json.loads((lane / "position" / f"{q}-inventory.json").read_text())
                  for q in ("q4_k", "q8_0"))
        covered = set()
        for group, count in (("attention", 112), ("feedforward", 84)):
            spec = decoder.overrides(group)
            self.assertEqual(spec[::2], ["--tensor-type"] * (count // 28))
            chosen = {name for name in q4 for arg in spec[1::2]
                      if fnmatch.fnmatchcase(name, arg.removesuffix("=q8_0"))}
            expected = decoder.expected(q4, q8, group)
            self.assertEqual(chosen, {name for name in q4 if q4[name] != expected[name]})
            self.assertEqual(len(chosen), count)
            self.assertTrue(covered.isdisjoint(chosen))
            covered.update(chosen)
        self.assertEqual(covered, {name for name in q4 if q4[name] != q8[name]})

    def test_all_reference_caps(self):
        lane = Path(__file__).resolve().parents[1] / hosted.LANE
        old = json.loads((lane / "hosted-ngram.json").read_text(encoding="utf-8"))
        for case in hosted.CASES:
            ids = old["upstream"]["cases"][case]["ids"]
            limit = hosted.LIMIT.get(case, 256)
            forced = list(map(int, decoder.padded(ids, limit).split()))
            self.assertEqual(len(forced), limit)
            self.assertEqual(forced[:forced.index(151645) + 1], ids)
        for bad in ([2], [151645, 151645], [], [1, 2, 151645]):
            with self.assertRaises(ValueError):
                decoder.padded(bad, 2)

    def test_private_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "kernel"
            hosted.prepare("account", folder, "decoder")
            source = (folder / "firered.py").read_text(encoding="utf-8")
            compile(source, "firered.py", "exec")
            for flag in ("PRECISION", "DECODER"):
                self.assertIn(f"\n{flag} = True\n", source)
            self.assertIn('"tests/firered_ocr_decoder.py":', source)
            meta = json.loads((folder / "kernel-metadata.json").read_text())
            self.assertIn("firered-decoder", meta["id"])
            self.assertEqual((meta["is_private"], meta["enable_gpu"]), ("true", "false"))
