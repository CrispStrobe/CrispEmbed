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
