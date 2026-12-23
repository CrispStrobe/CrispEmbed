"""Small archive controls for the hosted Markdown comparison."""
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ovis_reference_replay as replay


class NativeMarkdownTest(unittest.TestCase):
    def setUp(self):
        self.capture = {"token_ids": [248046], "raw_markdown": ""}
        self.step = dict(step=0, hf_id=248046, native_id=248046, hf_argmax=248046,
                         native_argmax=248046, count=248320, cosine=1., max_abs=0.,
                         hf_norm=1., native_norm=1., rms=0.)
        self.row = dict(native=self.capture.copy(), exact=True, matched_prefix_logits=[self.step],
                        inputs={k: dict(count=1, max_abs=0.) for k in replay.FIELDS - {"attention_mask"}})

    def verify(self):
        data = io.BytesIO()
        raw = json.dumps(self.capture).encode()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr("comparison.json", json.dumps({"columns": self.row}))
            archive.writestr("ovisocr3-markdown-hf-smoke/columns/capture.json", raw)
        with patch.object(replay, "CAPTURES", {"columns": hashlib.sha256(raw).hexdigest()}):
            return replay.native_markdown(data)

    def test_complete(self):
        self.assertEqual(self.verify()["columns"]["stop_id"], 248046)

    def test_missing_logits(self):
        self.row["matched_prefix_logits"].clear()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.verify()

    def test_argmax_differs_despite_exact_flag(self):
        self.step["native_argmax"] = 42
        with self.assertRaisesRegex(ValueError, "invalid logit"):
            self.verify()

    def test_stage_failure_despite_matching_tokens(self):
        self.row["prefill_pass"] = False
        with self.assertRaisesRegex(ValueError, "prefill failed"):
            self.verify()

    def test_pixel_error(self):
        self.row["inputs"]["pixel_values"]["max_abs"] = .01
        with self.assertRaisesRegex(ValueError, "input drift"):
            self.verify()

    def test_changed_stop(self):
        self.row["native"]["token_ids"] = [248044]
        with self.assertRaisesRegex(ValueError, "generation drift"):
            self.verify()
