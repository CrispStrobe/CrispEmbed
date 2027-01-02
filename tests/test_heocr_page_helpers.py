"""Offline wiring, contract, fixture and publication checks for the two HeOCR
page-level helper models (UVDoc flattening + scan-table detector v1.3)."""
from pathlib import Path
import hashlib
import json
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = "tests/results/heocr-page-helpers/20270101"
FIXTURES = "tests/data/heocr-page-helpers"


def text(path):
    return (ROOT / path).read_text()


def json_file(path):
    return json.loads(text(path))


class PageHelpersWiring(unittest.TestCase):
    def test_converter_contracts(self):
        uvdoc = text("models/convert-uvdoc-to-gguf.py")
        for key in ("uvdoc", "heocr-flatten-uvdoc-v1.0.onnx", "DequantizeLinear",
                    "out.prelu", "488", "712", "--fp16", "bent_deg", "around", "reshape(w.shape[0], -1)"):
            self.assertIn(key, uvdoc)
        table = text("models/convert-heocr-table-det-to-gguf.py")
        for key in ("heocr_table_det", "heocr-scan-table-detector-v1.3.onnx", "18c081c0",
                    "DequantizeLinear", "transposed", "page.", "link.w1", "link.w2", "68",
                    "240", "--fp16", "reshape(w.shape[0], -1)", "score_threshold", "link_veto"):
            self.assertIn(key, table)

    def test_dumper_contracts(self):
        uvdoc = text("tools/dump_uvdoc_reference.py")
        for key in ("Flattener", "488", "712", "grid_rows", "grid_pixels", "bend_deg", "ORT_DISABLE_ALL",
                    "layer", "bridge", "out.0.prelu"):
            self.assertIn(key, uvdoc)
        table = text("tools/dump_heocr_table_det_reference.py")
        for key in ("float_graph_model", "ORT_DISABLE_ALL", "--original", "page_tensor", "decode_boxes",
                    "v13_affine", "link_hidden", "continuation_logit", "heocr_table_det.boxes",
                    "heocr_table_det.link_logits", "pair_features"):
            self.assertIn(key, table)

    def test_runtime_contracts(self):
        uvdoc = text("src/uvdoc.cpp")
        for key in ("ggml_conv_2d", "ggml_concat", "reflect", "out.prelu", "pad_reflect_2d",
                    "pillow_resize_bilinear", "bend_deg_impl", "around_impl", "sample_bicubic",
                    "uvdoc_diff", "kGridRows", "kAroundRows", "crispembed_diff::Ref"):
            self.assertIn(key, uvdoc)
        header = text("src/uvdoc.h")
        for fn in ("uvdoc_init", "uvdoc_free", "uvdoc_grid", "uvdoc_grid_pixels", "uvdoc_bend_deg",
                   "uvdoc_around_grid", "uvdoc_flatten", "uvdoc_diff"):
            self.assertIn(fn, header)
        table = text("src/heocr_table_det.cpp")
        for key in ("ggml_conv_2d", "page_tensor", "pillow_resize_bilinear", "to_gray_luma",
                    "score_threshold", "min_width", "nms_iou", "link_cut", "link_veto",
                    "heocr_table_det_diff", "link_hidden", "stable_sort"):
            self.assertIn(key, table)
        header = text("src/heocr_table_det.h")
        for fn in ("heocr_table_det_init", "heocr_table_det_free", "heocr_table_det_detect",
                   "heocr_table_det_continuation", "heocr_table_det_diff", "heocr_table_det_link_threshold"):
            self.assertIn(fn, header)

    def test_c_abi_and_layers(self):
        h = text("src/crispembed.h")
        for fn in ("crispembed_uvdoc_init", "crispembed_uvdoc_free", "crispembed_uvdoc_grid",
                   "crispembed_uvdoc_flatten", "crispembed_uvdoc_free_image",
                   "crispembed_heocr_table_det_init", "crispembed_heocr_table_det_free",
                   "crispembed_heocr_table_det_detect", "crispembed_heocr_table_det_continuation",
                   "crispembed_heocr_table_box"):
            self.assertIn(fn, h)
        cpp = text("src/crispembed.cpp")
        self.assertIn('#include "uvdoc.h"', cpp)
        self.assertIn('#include "heocr_table_det.h"', cpp)
        for fn in ("crispembed_uvdoc_flatten", "crispembed_heocr_table_det_detect"):
            self.assertIn(fn, cpp)
        self.assertNotIn("OCR_MODEL_UVDOC", cpp)
        self.assertNotIn("OCR_MODEL_HEOCR_TABLE", cpp)

    def test_cli_server_gates(self):
        cli = text("examples/cli/main.cpp")
        for key in ("--flatten-page", "--table-detect", "CRISPEMBED_UVDOC", "CRISPEMBED_HEOCR_TABLE_DET",
                    "crispembed_uvdoc_flatten", "crispembed_heocr_table_det_detect",
                    "resolve_model(flatten_page_model", "resolve_model(table_detect_model",
                    "error: --flatten-page needs CRISPEMBED_UVDOC=1",
                    "error: --table-detect needs CRISPEMBED_HEOCR_TABLE_DET=1"):
            self.assertIn(key, cli)
        srv = text("examples/server/server.cpp")
        for key in ('"/preprocess/flatten-page"', '"/table/detect"', "CRISPEMBED_UVDOC",
                    "CRISPEMBED_HEOCR_TABLE_DET", "crispembed_uvdoc_init",
                    "crispembed_heocr_table_det_init"):
            self.assertIn(key, srv)
        # default-off gates are documented by the generated env-var table
        env = text("docs/environment-variables.md")
        for name in ("CRISPEMBED_UVDOC", "CRISPEMBED_HEOCR_TABLE_DET"):
            self.assertRegex(env, r"\| `" + name + r"` \| on \| off \|")

    def test_bindings(self):
        py = text("python/crispembed/_binding.py")
        for key in ("crispembed_uvdoc_grid", "crispembed_uvdoc_flatten", "crispembed_heocr_table_det_detect",
                    "crispembed_heocr_table_det_continuation", "def uvdoc_grid", "def flatten_page",
                    "def table_detect", "def table_continuation", "_HeocrTableBox"):
            self.assertIn(key, py)
        sysrs = text("crispembed-sys/src/lib.rs")
        for key in ("crispembed_uvdoc_init", "crispembed_uvdoc_flatten", "crispembed_heocr_table_det_detect",
                    "CrispembedHeocrTableBox"):
            self.assertIn(key, sysrs)
        rs = text("crispembed/src/lib.rs")
        for key in ("uvdoc_flatten_page", "heocr_table_detect", "heocr_table_continuation", "HeocrTableBox"):
            self.assertIn(key, rs)
        dart = text("flutter/crispembed/lib/src/crispembed.dart")
        for key in ("uvdocGrid", "flattenPage", "tableDetect", "crispembed_uvdoc_init",
                    "crispembed_heocr_table_det_init"):
            self.assertIn(key, dart)
        bindings = text("flutter/crispembed/lib/src/crispembed_bindings.dart")
        self.assertIn("CrispembedHeocrTableBoxFFI", bindings)
        self.assertIn("CrispembedUvdocFlattenNative", bindings)

    def test_cmake_and_synthetic(self):
        cmake = text("CMakeLists.txt")
        for target in ("test-uvdoc", "test-uvdoc-diff", "test-heocr-table-det", "test-heocr-table-det-diff"):
            self.assertIn(f"add_executable({target} ", cmake)
        for src in ("src/uvdoc.cpp", "src/heocr_table_det.cpp"):
            self.assertIn(src, cmake)
        seq = text("tests/test_paddle_sequence.cpp")
        self.assertIn("void exercise_uvdoc()", seq)
        self.assertIn("void exercise_heocr_table_det()", seq)
        self.assertIn("exercise_uvdoc();", seq)
        self.assertIn("exercise_heocr_table_det();", seq)
        self.assertIn("UVDoc synthetic graph check", seq)
        self.assertIn("HeOCR table detector synthetic graph check", seq)

    def test_registry_and_env(self):
        reg = text("examples/cli/model_mgr.cpp")
        for key in (
            "heocr-flatten-uvdoc-v1.0-GGUF/resolve/687399ded7eb5808011386ef4d7a60d24adfeab0/",
            "687399ded7eb5808011386ef4d7a60d24adfeab0/",
            "7c2eed40b077eeeaa3b51e09381527b7f0900a01/",
            "cstr/heocr-scan-table-detector-v1.3-GGUF/resolve/",
            '"uvdoc"', '"uvdoc-q8_0"', '"heocr-table-det"', '"heocr-table-det-q8_0"',
            '"https://huggingface.co/cstr/heocr-flatten-uvdoc-v1.0-GGUF"',
            '"https://huggingface.co/cstr/heocr-scan-table-detector-v1.3-GGUF"',
        ):
            self.assertIn(key, reg)
        hashes = text("examples/cli/model_hashes.h")
        for asset in ("heocr-flatten-uvdoc-v1.0-f16.gguf", "heocr-flatten-uvdoc-v1.0-q8_0.gguf",
                      "heocr-scan-table-detector-v1.3-f16.gguf", "heocr-scan-table-detector-v1.3-q8_0.gguf"):
            self.assertIn(asset, hashes)

    def test_helpers_are_not_orchestrator_engines(self):
        orch = text("src/ocr_orchestrator.h")
        for name in ("uvdoc", "table_det"):
            self.assertNotRegex(orch, r"\b" + name + r"\b")
        self.assertNotIn("crispembed_uvdoc", text("src/ocr_orchestrator.cpp"))
        self.assertNotIn("heocr_table_det", text("src/ocr_orchestrator.cpp"))
        doc = text("docs/heocr-page-helpers.md")
        self.assertIn("not** wired into `ocr_orchestrator`", doc)


class PageHelpersEvidence(unittest.TestCase):
    def test_parity_evidence(self):
        expected = {
            "table-det-parity-f32.txt": "boxes_vs_ref",
            "table-det-parity-f16.txt": "boxes_vs_ref",
            "uvdoc-world-almanac-1918-page51-parity-f32.txt": "grid_pixels",
            "uvdoc-world-almanac-1918-page51-parity-f16.txt": "grid_pixels",
            "uvdoc-bent-page-parity-f32.txt": "bend_deg",
            "uvdoc-bent-page-parity-f16.txt": "bend_deg",
        }
        for name, marker in expected.items():
            doc = text(f"{RESULTS}/{name}")
            self.assertNotIn(" FAIL", doc, name)
            self.assertIn(" PASS", doc, name)
            self.assertIn(marker, doc, name)

    def test_quant_sweep(self):
        sweep = json_file(f"{RESULTS}/quant-sweep.json")
        self.assertEqual(sweep["recipes"], ["F16", "q8_0", "q6_k", "q5_k", "q4_k", "q4_0", "iq4_nl", "q5_0"])
        u = sweep["models"]["uvdoc"]
        self.assertEqual(u["q8_0"]["tensor_types"].get("Q8_0"), 42)
        self.assertLess(u["q8_0"]["grid_max_abs"], 0.005)
        self.assertLess(u["q8_0"]["grid_pixels_max_abs"], 2.0)
        self.assertGreater(u["q8_0"]["min_cos_global"], 0.9999)
        # 4-bit recipes are clearly unsafe and stay unpublished
        self.assertGreater(u["q4_0"]["grid_pixels_max_abs"], 10.0)
        self.assertEqual(u["q4_0"]["bend_deg"]["pass"], False)
        t = sweep["models"]["heocr_table_det"]
        self.assertEqual(t["F16"]["boxes"]["pass"], True)
        self.assertEqual(t["F16"]["link_logits"]["pass"], True)
        self.assertEqual(t["q8_0"]["boxes"]["count"], 1)
        self.assertLess(t["q8_0"]["boxes"]["max_abs"], 2.0)
        self.assertLess(t["q8_0"]["link_logits"]["max_abs"], 1e-3)
        self.assertGreater(t["q4_0"]["boxes"]["max_abs"], 10.0)

    def test_fixtures_and_provenance(self):
        fixture = json_file(f"{FIXTURES}/fixture.json")
        self.assertEqual(len(fixture["fixtures"]), 2)
        for entry in fixture["fixtures"]:
            path = ROOT / FIXTURES / entry["file"]
            self.assertTrue(path.exists(), entry["file"])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), entry["sha256"])
            self.assertEqual(path.stat().st_size, entry["bytes"])
            self.assertIn("licence", entry)
        self.assertIn("Public domain", fixture["fixtures"][0]["licence"])
        self.assertIn("commons.wikimedia.org", fixture["fixtures"][0]["upstream_url"])
        self.assertIn("make_uvdoc_bent_fixture.py", fixture["fixtures"][1]["generator"])
        self.assertIn("19.75", fixture["fixtures"][1]["provenance"])

    def test_publish_record(self):
        rec = json_file(f"{RESULTS}/publish.json")
        self.assertEqual(rec["published"], True)
        repos = {r["destination"]: r for r in rec["repositories"]}
        self.assertEqual(set(repos), {"cstr/heocr-scan-table-detector-v1.3-GGUF",
                                      "cstr/heocr-flatten-uvdoc-v1.0-GGUF"})
        table = repos["cstr/heocr-scan-table-detector-v1.3-GGUF"]
        self.assertEqual(table["upstream_revision"], "cb91b9437bc4bde535e12232f04a9e10fe76c93b")
        self.assertEqual(table["upstream_file_sha256"], "18c081c0cfd0834b3e9a709f0eccd6e722bb6626fa74e1ea569b4a9b2e16dfaa")
        self.assertEqual(table["files"]["f16"]["sha256"], "1a0ea75eb279354a7dc26281134d7fb3f25cfac6fa7430d03256c0ec73290660")
        self.assertEqual(table["files"]["q8_0"]["sha256"], "f91bf2205cf53d43512df7013563e587f36e863f3d42329cad86cb06d81541fc")
        self.assertEqual(table["visibility_after_checks"], "public")
        self.assertEqual(table["readback"]["anonymous"], "sha256 match")
        uvdoc = repos["cstr/heocr-flatten-uvdoc-v1.0-GGUF"]
        self.assertEqual(uvdoc["upstream_revision"], "0ba4107b4c4fbd58336e398a102c027c9e6276af")
        self.assertEqual(uvdoc["upstream_file_sha256"], "a09e0eb4b4f1c046408b9c92c059c9c56cf6f15ab1ea454593b42ad86f558803")
        self.assertEqual(uvdoc["files"]["f16"]["sha256"], "8c7afdb37d94befa3cddbc474451aef7cc5e7816e697189b5f183d78ffe8d979")
        self.assertEqual(uvdoc["files"]["q8_0"]["sha256"], "a301ae0ca567703e804f957accb0f2d02e8e9355d9f9ae42f7c4cf80bca20ce0")
        self.assertEqual(uvdoc["visibility_after_checks"], "public")
        self.assertEqual(uvdoc["readback"]["anonymous"], "sha256 match")
        # registry rows pin the same hub revisions
        reg = text("examples/cli/model_mgr.cpp")
        for entry in rec["repositories"]:
            self.assertIn(f"{entry['hub_revision']}/", reg)
            self.assertIn(entry["destination"] + "/resolve/", reg)

    def test_docs(self):
        doc = text("docs/heocr-page-helpers.md")
        for key in ("cb91b9437bc4bde535e12232f04a9e10fe76c93b", "0ba4107b4c4fbd58336e398a102c027c9e6276af",
                    "18c081c0cfd0834b3e9a709f0eccd6e722bb6626fa74e1ea569b4a9b2e16dfaa",
                    "a09e0eb4b4f1c046408b9c92c059c9c56cf6f15ab1ea454593b42ad86f558803",
                    "CRISPEMBED_UVDOC", "CRISPEMBED_HEOCR_TABLE_DET", "cstr/heocr-flatten-uvdoc-v1.0-GGUF",
                    "cstr/heocr-scan-table-detector-v1.3-GGUF", "21/21 PASS", "63/63 PASS"):
            self.assertIn(key, doc)
        self.assertIn("docs/heocr-page-helpers.md", text("README.md"))
        self.assertIn("HTR-06 page helpers", text("PLAN.md"))
        self.assertIn("HeOCR page helpers", text("HISTORY.md"))


if __name__ == "__main__":
    unittest.main()
