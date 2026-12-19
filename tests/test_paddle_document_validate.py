"""Model-free checks for the live structured-output gate."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import paddle_document_validate as gate


def fixture():
    blocks = [
        dict(block_id=i, query=10-i, rank=i, label_id=gate.LABELS.index(label), label=label, score=0.99,
             task=task, prompt=gate.PROMPTS[task], complete=True, warnings=[], status="eos", text="Hello",
             token_ids=[32, 2], terminal_token=2, mean_confidence=0.97, crop_width=32, crop_height=16,
             quad=[0, 0, 32, 0, 32, 16, 0, 16], box=[0, 0, 32, 16], crop_quad=[0, 0, 31, 0, 31, 15, 0, 15])
        for i, (label, task) in enumerate([("doc_title", "ocr"), ("table", "table")])
    ]
    blocks[1].update(text="<fcel>1<nl>", table_html="<table><tr><td>1</td></tr></table>")
    return dict(schema="crispembed.paddle_document.v1", layout="PP-DocLayoutV4", recognizer="PaddleOCR-VL-1.8",
                source_safetensors_sha256=gate.SOURCE, rgb_sha256="5"*64, complete=True, truncated_blocks=0,
                incomplete_blocks=0, layout_only_blocks=0, coordinates="original_page_pixels",
                crop_method="clipped_projective_quad", warp_params=[0, 1, 0, 0, 0], width=32, height=16,
                threshold=0.5, max_tokens=8, backend="CPU", slots=2, gpu_projection_steps=0,
                shared_steps=1, decode_steps=1, peak_width=2, blocks=blocks)


class DocumentGate(unittest.TestCase):
    def test_batch(self):
        page = fixture()
        result = gate.validate(page, shared=True, expect=["table"])
        self.assertEqual(result["completion"]["eos"], 2)
        self.assertEqual(result["tables"], [{"index": 1, "rows": 1, "columns": 1}])
        with self.assertRaises(ValueError):
            gate.validate(page, gpu=True)
        with self.assertRaises(ValueError):
            gate.validate(page, expect=["display_formula"])

    def test_reject_bad_evidence(self):
        for fault in (dict(rank=0), dict(query=10), dict(token_ids=[2, 31, 2]), dict(token_ids=[32]),
                      dict(terminal_token=-1), dict(text=" "), dict(crop_quad=[-1] * 8),
                      dict(prompt="OCR:"), dict(table_html="<table></table>"), dict(status="length")):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                page = fixture()
                page["blocks"][1].update(fault)
                gate.validate(page)

    def test_page_correction(self):
        page = fixture()
        page.update(crop_method="paddlex_page", page_correction="plain", page_homography=None,
                    clockwise_quarter_turns=0)
        for b in page["blocks"]:
            b["crop_matrix"] = None
        gate.validate(page)
        page["warp_params"][0] = 90
        with self.assertRaises(ValueError):
            gate.validate(page)
        page.update(page_correction="quarter_turn", clockwise_quarter_turns=1)
        for b in page["blocks"]:
            b.update(crop_width=16, crop_height=32, crop_matrix=[0, -1, 15, 1, 0, 0, 0, 0, 1])
            b["crop_quad"] = [0, 15, 0, 0, 31, 0, 31, 15]
        gate.validate(page)
        page["blocks"][1]["crop_matrix"][2] = 32
        with self.assertRaises(ValueError):
            gate.validate(page)
        page["warp_params"][1] = 0.6
        with self.assertRaises(ValueError):
            gate.validate(page)

    def test_homography_provenance(self):
        page = fixture()
        # A shear of 0.25 in the square network space of a 32 x 16 page. Some inverse corners
        # are outside the page and must be sampled as white padding.
        page.update(crop_method="paddlex_page", page_correction="homography",
                    warp_params=[0, 0.95, 14.036243, 0, 0], clockwise_quarter_turns=0,
                    page_homography=[1, 0.5, -4, 0, 1, 0, 0, 0, 1])
        for b in page["blocks"]:
            b.update(crop_width=40, crop_height=16, crop_matrix=[1, 0.5, 0, 0, 1, 0, 0, 0, 1],
                     crop_quad=[0, 0, 39, 0, 31.5, 15, -7.5, 15])
        gate.validate(page)
        for fault in (dict(page_homography=[0]*9), dict(warp_params=[0, 0.95, 4, 0, 0]),
                      dict(clockwise_quarter_turns=1), dict(crop_method="clipped_projective_quad")):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                gate.validate({**page, **fault})
        # Both frames reproduce their corners, yet omit the page shear.
        for matrix in (None, [1, 0, 0, 0, 1, 0, 0, 0, 1]):
            altered = copy.deepcopy(page)
            altered["blocks"][0].update(crop_width=32, crop_quad=[0, 0, 31, 0, 31, 15, 0, 15],
                                        crop_matrix=matrix)
            with self.assertRaises(ValueError):
                gate.validate(altered)
        page["blocks"][0]["crop_matrix"][0] = float("nan")
        with self.assertRaises(ValueError):
            gate.validate(page)

    def test_structure(self):
        page = fixture()
        result = gate.validate(page)
        expected = dict(rgb_sha256=page["rgb_sha256"], labels=["doc_title", "table"],
                        tables=[dict(index=1, rows=1, columns=1)], texts={"0": "Hello"})
        gate.check_structure(page, result, expected)
        for fault in (dict(labels=["table"]), dict(texts={"0": "Goodbye"}), dict(tables=[]), dict(rgb_sha256="0"*64)):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                gate.check_structure(page, result, {**expected, **fault})

    def test_serial(self):
        page = fixture()
        serial = copy.deepcopy(page)
        serial.update(slots=1, shared_steps=0, peak_width=1)
        self.assertEqual(gate.compare(page, serial)["confidence_max_abs"], 0)
        serial["blocks"][0]["token_ids"][0] += 1
        with self.assertRaises(ValueError):
            gate.compare(page, serial)


if __name__ == "__main__":
    unittest.main()
