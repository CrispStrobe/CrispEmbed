import json
from pathlib import Path
import tempfile
import unittest

from granite_compare import JPEG_REV, NATIVE, RESIZE, SOURCE, compare, digest


class Tokens:
    def decode(self, ids, skip_special_tokens=False):
        return "".join({1: "abc", 2: "d", 3: "e", 4: "</s>"}[i] for i in ids)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "sample.txt").write_bytes(b"abcd")
        self.panel = dict(inputs={"sample.jpg": dict(grid=[1, 2], image_sha256="hash", gold_sha256=digest(b"abcd"))},
                          runs={"granite-vision-3.3-2b-f16-anyres": dict(pages={"sample.jpg": dict(text_sha256="old")})})
        self.receipt = dict(revision="pin", source_sha256="f16")
        names = ["prompt_ids", "packed", "prefill_logits"] + [f"llm_layer_{i}_out" for i in range(40)]
        names += [f"tile_{i}_{key}" for i in range(3) for key in
                  ("pixels", "vis_patch_embed", "vis_layer_3", "vis_layer_7", "vis_layer_15", "vis_layer_26", "projector")]
        src = dict(page="sample.jpg", source=SOURCE, commit=NATIVE, weights="pin", image_sha256="hash",
                   ids=[7], generated=[1, 2, 4], top=[[1, 1, 2, 0], [2, 2, 3, 1], [4, 3, 1, 1]], text="abcd</s>",
                   eos=4, processor="sample", torch="", torchvision="", transformers="4.57.6", taps=len(names)+1)
        (self.root / "source.json").write_text(json.dumps(src))
        (self.root / "status.json").write_text(json.dumps(dict(rc=1, f16="f16")))
        self.log = "prompt_ids exact=1 elements=1\n"
        self.log += "".join(f"C++ stage: {k} (1 elements)\n cos_min=1.000000 max_abs=0.00e+00 PASS\n" for k in names)
        self.log += "top 1 1 2 0\ngenerated 1\ntop 3 2 2 1\ngenerated 3\nlength mismatch generated_ids (2)\n"

    def run_case(self):
        (self.root / "native.txt").write_text(self.log)
        return compare(self.root, self.root, self.panel, self.receipt, Tokens())

    def test_shorter_native_decode(self):
        case = self.run_case()
        self.assertEqual(case["common_prefix"], 1)
        self.assertEqual(case["first_difference"]["native"]["chosen"], 3)
        self.assertEqual(case["counts"], {"PASS": 64, "length_mismatch": 1})
        self.assertFalse(case["native"]["eos"])
        self.assertEqual(case["native"]["edits"], 1)
        self.assertEqual(case["python"]["edits"], 0)

    def test_native_resize_requires_exact_pixels(self):
        path = self.root / "source.json"
        src = json.loads(path.read_bytes())
        src["commit"] = RESIZE
        path.write_text(json.dumps(src))
        log = self.log.replace("tile_0_pixels (1 elements)\n cos_min=1.000000 max_abs=0.00e+00",
                               "tile_0_pixels (1 elements)\n cos_min=1.000000 max_abs=7.84e-03")
        (self.root / "native.txt").write_text(log)
        with self.assertRaisesRegex(ValueError, "Normalized tiles"):
            compare(self.root, self.root, self.panel, self.receipt, Tokens(), resize=True)

    def test_injected_pixels_cannot_certify_resize(self):
        with self.assertRaisesRegex(ValueError, "cannot inject"):
            compare(self.root, self.root, self.panel, self.receipt, Tokens(), resize=True, pixels=True)

    def test_jpeg_identity(self):
        target = self.root / "stb-torch"
        target.mkdir()
        src = json.loads((self.root / "source.json").read_bytes())
        src["commit"] = JPEG_REV
        (target / "source.json").write_text(json.dumps(src))
        (target / "native.txt").write_text(self.log)
        status = dict(rc=1, f16="f16", decoder="stb", resize="torch", rgb_sha256="stb-digest")
        decode = {"sample.jpg": dict(sha256="hash", stb_sha256="stb-digest")}

        def run():
            (target / "status.json").write_text(json.dumps(status))
            return compare(target, self.root, self.panel, self.receipt, Tokens(), jpeg=decode)

        self.assertEqual(run()["commit"], JPEG_REV)
        for key in ("decoder", "resize", "rgb_sha256"):
            saved = status[key]
            status[key] = "wrong"
            with self.assertRaisesRegex(ValueError, "Mismatched JPEG"):
                run()
            status[key] = saved

    def test_missing_stage(self):
        self.log = self.log.replace("tile_0_pixels", "wrong")
        with self.assertRaisesRegex(ValueError, "Stage mismatch"):
            self.run_case()

    def test_unexpected_processor_edit(self):
        path = self.root / "source.json"
        src = json.loads(path.read_bytes())
        src["text"] = "unrelated"
        path.write_text(json.dumps(src))
        with self.assertRaisesRegex(ValueError, "decoding difference"):
            self.run_case()

    def test_wrong_input(self):
        (self.root / "sample.txt").write_text("wrong")
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            self.run_case()


if __name__ == "__main__":
    unittest.main()
