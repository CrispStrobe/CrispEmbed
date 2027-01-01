"""Offline wiring/contract checks for the Kraken Genizah BLLA port (HTR-10)."""
from pathlib import Path
import hashlib
import json
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]


def text(path: str) -> str:
    return (ROOT / path).read_text()


def normalized(path: str) -> str:
    # clang-format can split long C string literals across two lines.
    return text(path).replace('"\n      "', "")


class GenizahBllaWiring(unittest.TestCase):
    def test_converter_contract(self):
        conv = text("models/convert-kraken-safetensors-to-gguf.py")
        for snippet in (
            "kraken_meta",
            "blla.layer_specs",
            "blla.layer_names",
            "blla.vgsl",
            "general.source",
            "Apache-2.0",
            "read_safetensors",
            "bias_ih_l0",
            "bias_hh_l0",
            "blla.l4.w",
            "--fp32",
            "--f16-body",
            "--f16-glob",
            "parse_vgsl",
            'arch="kraken_blla"',
        ):
            self.assertIn(snippet, conv, snippet)
        self.assertIn("parse_vgsl", conv)
        self.assertNotIn("import torch", conv)

    def test_runtime_contract(self):
        runtime = text("src/kraken_blla.cpp")
        for snippet in (
            "pillow_lanczos_resize_u8",
            "preprocess_blla",
            "blla.layer_names",
            "input_canvas",
            "class_argmax",
            "kDegenerateRowNorm",
            "kraken_blla_diff(",
            "CRISPEMBED_BLLA_MAX_HEIGHT",
            "crispembed_diff.h",
        ):
            self.assertIn(snippet, runtime, snippet)
        header = text("src/kraken_blla.h")
        self.assertIn("kraken_blla_diff(kraken_blla_context * ctx", header)
        cmake = text("CMakeLists.txt")
        self.assertIn("add_executable(test-kraken-blla-diff tests/test_kraken_blla_diff.cpp)", cmake)
        self.assertIn("add_executable(test-kraken-blla tests/test_kraken_blla.cpp)", cmake)
        self.assertTrue((ROOT / "tests/test_kraken_blla_diff.cpp").exists())
        self.assertNotIn("CRISPEMBED_BLLA_ARGMAX_MAX", runtime)

    def test_synthetic_extension(self):
        parity = text("tests/test_kraken_blla_parity.py")
        for snippet in ("GENIZAH_LIKE_SPECS", "bilstm_x:15:10:5", "Image.Resampling.LANCZOS",
                        "synth_genizah_resize_f32", "blla.layer_names"):
            self.assertIn(snippet, parity, snippet)

    def test_tools_contract(self):
        dump = text("tools/dump_kraken_blla_reference.py")
        for snippet in ("load_models", "register_forward_hook", "input_canvas", "kraken_blla.vgsl",
                        "ImageInputTransforms", "valid_norm=False"):
            self.assertIn(snippet, dump, snippet)
        parity = text("tools/parity_kraken_blla_page.py")
        for snippet in ("_compute_segmentation_map", "net.predict", "class_argmax_mismatches",
                        "baseline", "polyline"):
            self.assertIn(snippet, parity, snippet)
        sweep = text("tools/sweep_genizah_blla_quant.py")
        for snippet in ("class_argmax_mismatches", "l_16", "tensor_types"):
            self.assertIn(snippet, sweep, snippet)

    def test_results_records(self):
        res = "tests/results/genizah-blla/20261231"
        for name in ("stage-parity-f32.txt", "stage-parity-f16.txt", "quant-sweep.json",
                     "parity-msheb-f32.json", "parity-msheb-f16.json",
                     "parity-msheb-q8_0.json", "parity-msheb-q6_k.json",
                     "page-source.json", "publish.json"):
            self.assertTrue((ROOT / res / name).exists(), name)
        for g in ("f32", "f16"):
            txt = text(f"{res}/stage-parity-{g}.txt")
            self.assertEqual(txt.count("class_argmax"), 4)
            self.assertEqual(txt.count("rc=0"), 4)
            self.assertNotIn("FAIL", txt, g)
            # 4 crops x (input_canvas + 17 layers + class_argmax) plus headers
            self.assertEqual(len(re.findall(r"^(?:input_canvas|C_0|Gn_1|C_2|Gn_3|C_4|Gn_5|C_6|Gn_7|C_8|Gn_9|L_10|L_11|C_12|Gn_13|L_14|L_15|l_16) ", txt, re.M)), 72)
        sweep = json.loads(text(f"{res}/quant-sweep.json"))
        self.assertEqual(sorted(sweep["images"]),
                         ["msheb_crop.png", "piyyut_crop.png", "rois_crop.png", "strip_350.png"])
        self.assertEqual(len(sweep["recipes"]), 14)
        self.assertEqual(sweep["recipes"]["f32"]["summary"]["class_argmax_mismatches"], "0/143550")
        self.assertEqual(sweep["recipes"]["f16"]["summary"]["class_argmax_mismatches"], "0/143550")
        self.assertEqual(sweep["recipes"]["q8_0"]["summary"]["class_argmax_mismatches"], "12/143550")
        self.assertEqual(sweep["recipes"]["q8_0"]["tensor_types"], {"F32": 28, "Q8_0": 22})
        self.assertEqual(sweep["recipes"]["q6_k"]["tensor_types"], {"F32": 28, "Q8_0": 19, "Q6_K": 3})
        p32 = json.loads(text(f"{res}/parity-msheb-f32.json"))
        self.assertEqual(p32["prob_map"]["class_argmax_mismatches"], 0)
        self.assertEqual(p32["prob_map"]["class_argmax_total"], 2431800)
        self.assertEqual(p32["baselines"]["upstream_count"], 23)
        self.assertEqual(p32["baselines"]["native_count"], 23)
        self.assertEqual(p32["baselines"]["regions_upstream"], 1)
        self.assertEqual(p32["baselines"]["regions_native"], 1)
        self.assertGreaterEqual(p32["prob_map"]["cos_global"], 0.999999)
        p16 = json.loads(text(f"{res}/parity-msheb-f16.json"))
        self.assertEqual(p16["prob_map"]["class_argmax_mismatches"], 0)
        pq8 = json.loads(text(f"{res}/parity-msheb-q8_0.json"))
        self.assertEqual(pq8["prob_map"]["class_argmax_mismatches"], 64)
        self.assertEqual(pq8["baselines"]["native_count"], 23)
        page = json.loads(text(f"{res}/page-source.json"))
        self.assertIn("Public domain", page["license"])
        self.assertEqual(page["original_jpeg"]["sha256"],
                         "e0a7c719d761393aa3548a21c6e1b7b0910c73f3bd9fbcd757f8dfb2d69acef6")

    def test_publish_record(self):
        rec = json.loads(text("tests/results/genizah-blla/20261231/publish.json"))
        self.assertEqual(rec["upstream"], "isaacmg/kraken-genizah-segmenter")
        self.assertEqual(rec["upstream_revision"], "0f58d3f88bd0c5a17a493ebd1dde2ba3712952ae")
        self.assertEqual(rec["upstream_license"], "apache-2.0")
        self.assertEqual(rec["destination"], "cstr/kraken-genizah-blla-GGUF")
        self.assertRegex(rec["hub_revision"], r"^[0-9a-f]{40}$")
        self.assertTrue(rec["private_during_upload"])
        self.assertEqual(rec["visibility_after_checks"], "public")
        self.assertTrue(rec["q8_0_reproducible_from_f16"])
        self.assertEqual(rec["files"]["f16"]["bytes"], 4751200)
        self.assertEqual(rec["files"]["q8_0"]["bytes"], 1381728)
        for row in rec["files"].values():
            self.assertRegex(row["sha256"], r"^[0-9a-f]{64}$")
            self.assertTrue(row["filename"].startswith("kraken-genizah-blla-"))
        self.assertEqual(rec["registry"]["aliases"], {})
        self.assertNotIn("<!-- PUBLICATION -->", text("docs/kraken-genizah-blla.md"))

    def test_docs_and_fixture(self):
        doc = text("docs/kraken-genizah-blla.md")
        for snippet in (
            "isaacmg/kraken-genizah-segmenter",
            "0f58d3f88bd0c5a17a493ebd1dde2ba3712952ae",
            "10.5281/zenodo.22879549",
            "9fadff2e87dddb73c500b6aee62ab1485c33eb3d",
            "kraken-genizah-blla-f16.gguf",
            "kraken-genizah-blla-q8_0.gguf",
            "Public domain",
            "Open gates",
            "views.py",
        ):
            self.assertIn(snippet, doc, snippet)
        for public in ("docs/kraken-genizah-blla.md", "README.md"):
            body = normalized(public)
            self.assertNotIn("/Volumes/PortableSSD", body)
            self.assertNotIn("/Users/", body)
        self.assertIn("Kraken Genizah BLLA", text("README.md"))
        self.assertIn("HTR-10", text("PLAN.md"))
        self.assertIn("Kraken Genizah BLLA segmenter", text("HISTORY.md"))
        fixture = ROOT / "tests/data/genizah/ms_heb_e39_78b_crop.jpg"
        self.assertTrue(fixture.exists())
        self.assertEqual(hashlib.sha256(fixture.read_bytes()).hexdigest(),
                         "f2df981d18bc10a7565ea3af008222a8788c2f839cf4fda03a369583d49b3aed")
        self.assertIn("Public domain", text("tests/data/genizah/README.md"))


if __name__ == "__main__":
    unittest.main()
