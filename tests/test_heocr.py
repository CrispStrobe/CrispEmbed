"""Offline wiring checks for the HeOCR Hebrew line OCR engine."""
from pathlib import Path
import json
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]


def text(path):
    return (ROOT / path).read_text()


class HeocrWiring(unittest.TestCase):
    def test_stage_selector(self):
        for path, snippet in {
            "src/crispembed.h": "#define CRISPEMBED_OCR_ENGINE_HEOCR 29",
            "crispembed-sys/src/lib.rs": "CRISPEMBED_OCR_ENGINE_HEOCR: c_int = 29;",
            "crispembed/src/lib.rs": "OCR_ENGINE_HEOCR: i32 = crispembed_sys::CRISPEMBED_OCR_ENGINE_HEOCR;",
            "python/crispembed/_binding.py": "OCR_ENGINE_HEOCR = 29",
            "python/crispembed/__init__.py": '"OCR_ENGINE_HEOCR"',
            "flutter/crispembed/lib/src/crispembed.dart": "crispOcrEngineHeocr = 29;",
            "examples/cli/main.cpp": 'if (n == "heocr") return 29;',
            "examples/server/server.cpp": 'if (n == "heocr") return 29;',
            "src/ocr_orchestrator.h": "heocr,             // 29, DBNet + HeOCR Hebrew line reader",
        }.items():
            self.assertIn(snippet, text(path), path)
        self.assertIn("#define CRISPEMBED_OCR_ENGINE_COUNT 32", text("src/crispembed.h"))
        self.assertIn("pub const CRISPEMBED_OCR_ENGINE_COUNT: c_int = 32;", text("crispembed-sys/src/lib.rs"))

    def test_registry_and_gate(self):
        mgr = text("examples/cli/model_mgr.cpp")
        aliases = {
            "heocr-handwriting-v1.4": "heocr-handwriting-v1.4-f16.gguf",
            "heocr-handwriting-v1.4-f16": "heocr-handwriting-v1.4-f16.gguf",
            "heocr-handwriting-v1.4-q8_0": "heocr-handwriting-v1.4-q8_0.gguf",
            "heocr-handwriting-mobile": "heocr-handwriting-mobile-v1.0-f16.gguf",
            "heocr-handwriting-mobile-f16": "heocr-handwriting-mobile-v1.0-f16.gguf",
            "heocr-handwriting-mobile-q8_0": "heocr-handwriting-mobile-v1.0-q8_0.gguf",
        }
        for alias, filename in aliases.items():
            self.assertIn(f'{{ "{alias}", "{filename}"', mgr)
        self.assertIn("HeOCR Hebrew handwriting line reader", mgr)
        self.assertIn("CRISPEMBED_HEOCR_OCR", text("src/ocr_orchestrator.cpp") + text("examples/cli/main.cpp"))
        cli = text("examples/cli/main.cpp")
        self.assertIn('error: heocr needs CRISPEMBED_HEOCR_OCR=1', cli)
        self.assertIn(': (eid == 29) ? "heocr-handwriting-v1.4"', cli)
        self.assertIn('arch == "heocr"', cli)
        arch = text("src/crispembed.cpp")
        self.assertIn('if (arch == "heocr") return OCR_MODEL_HEOCR;', arch)
        self.assertIn("heocr_ocr_init(path, n_threads)", arch)
        self.assertIn("return E::heocr;", arch)

    def test_publish_handoff(self):
        record = json.loads(text("tests/results/heocr/20261231/publish-handoff.json"))
        self.assertEqual(record["upstream"], "HeOCR/heocr-reader-handwriting")
        self.assertEqual(record["upstream_license"], "apache-2.0")
        self.assertEqual(record["upstream_file_sha256"],
                         "8cc46e527735330b49ecd077235fa64080e9d6f4cd039c26c8a466969f3e9d9f")
        self.assertEqual(record["destination"], "cstr/heocr-handwriting-v1.4-GGUF")
        self.assertTrue(record["published"])
        revision = record["hub_revision"]
        self.assertRegex(revision, r"^[0-9a-f]{40}$")
        # clang-format may split long registry URL literals across lines.
        mgr = text("examples/cli/model_mgr.cpp").replace('"\n      "', "")
        hashes = text("examples/cli/model_hashes.h")
        for row in record["files"].values():
            self.assertIn(f'"{row["filename"]}"', mgr)
            self.assertRegex(row["sha256"], r"^[0-9a-f]{64}$")
            url = f"https://huggingface.co/cstr/heocr-handwriting-v1.4-GGUF/resolve/{revision}/{row['filename']}"
            self.assertIn(url, mgr)
            self.assertIn(f'"{url}",\n      "{row["sha256"]}"', hashes)
        published = json.loads(text("tests/results/heocr/20261231/publish.json"))
        self.assertEqual(published["hub_revision"], revision)
        self.assertEqual(published["visibility_after_checks"], "public")
        doc = text("docs/heocr-ocr.md")
        self.assertIn(revision, doc)
        self.assertNotIn("not\npublished to the Hub yet", doc)

    def test_converter_contract(self):
        converter = text("models/convert-heocr-to-gguf.py")
        for key in ("heocr.alphabet", "heocr.line_height", "heocr.max_width", "heocr.priors",
                    "heocr.width_scales_permille", "position_embedding", "class 0 = blank"):
            self.assertIn(key, converter)
        self.assertIn("--parity-image", converter)
        self.assertIn('name not in ("position_embedding", "head.weight")', converter)

    def test_mobile_converter_contract(self):
        converter = text("models/convert-heocr-to-gguf.py")
        # per-channel int8 DequantizeLinear resolution (conv weights/biases) and
        # per-column MatMulInteger weights, with variable encoder topology read
        # from the graph instead of the v1.4 constants.
        for key in ("_dequant_values", 'node.op_type == "DequantizeLinear"', 'op_type == "MatMulInteger"',
                    "head_shapes", "attn_scales", "block_channels", "stem_channels",
                    "heocr.stem_channels", '"--source"', '"--name"'):
            self.assertIn(key, converter)
        self.assertNotIn("if layers != 8:", converter)
        runtime = text("src/heocr_ocr.cpp")
        for key in ("c->head_dim", "c->attn_scale", "num_blocks", "cnn_channels.size()",
                    "1.0f / std::sqrt((float)c->head_dim)"):
            self.assertIn(key, runtime)
        self.assertNotIn("expected head_dim 64", runtime)
        # v1.4 byte compatibility: the topology keys beyond the v1.4 baseline are
        # only written when they differ from it.
        self.assertIn("if info[\"stem_channels\"] != STEM_CHANNELS:", converter)

    def test_mobile_dequant_semantics(self):
        """Per-channel/per-column int8 DequantizeLinear math matches ONNX."""
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        import importlib.util
        spec = importlib.util.spec_from_file_location("convert_heocr", ROOT / "models/convert-heocr-to-gguf.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        # per-column MatMulInteger weight [in, out] (mobile onnx::MatMul_498 layout)
        q = np.array([[1, 2], [3, 4]], dtype=np.int8)
        scale = np.array([0.5, 0.25], dtype=np.float32)
        zp = np.array([0, -1], dtype=np.int8)
        out = mod._dequant_values(q, scale, zp, 1, "test")
        np.testing.assert_allclose(out, np.array([[0.5, 0.75], [1.5, 1.25]], dtype=np.float32), rtol=0, atol=0)
        # per-output-channel conv weight [out, in, kh, kw] (axis 0) with int32 bias
        qc = np.arange(8, dtype=np.int8).reshape(2, 1, 2, 2)
        out_c = mod._dequant_values(qc, np.array([0.125, 2.0], np.float32), np.array([0, 4], np.int8), 0, "test")
        self.assertEqual(out_c[0].ravel().tolist(), [0.0, 0.125, 0.25, 0.375])
        self.assertEqual(out_c[1].ravel().tolist(), [(v - 4) * 2.0 for v in (4, 5, 6, 7)])
        qb = np.array([100, -20], dtype=np.int32)
        out_b = mod._dequant_values(qb, np.array([0.01, 0.02], np.float32), np.array([0, 0], np.int32), 0, "bias")
        np.testing.assert_allclose(out_b, np.array([1.0, -0.4], np.float32), rtol=0, atol=1e-7)
        # per-tensor scalar
        out_s = mod._dequant_values(np.array([2, -3], np.int8), np.float32(0.5), np.int8(1), 1, "t")
        np.testing.assert_allclose(out_s, np.array([0.5, -2.0], np.float32), rtol=0, atol=0)

    def test_runtime_contract(self):
        runtime = text("src/heocr_ocr.cpp")
        for key in ("CRISPEMBED_HEOCR_BENCH", "heocr_ocr_logical_from_visual", "pillow_precompute",
                    "torch_expf", "dyn_quant" if False else "beam_decode"):
            self.assertIn(key, runtime)
        header = text("src/heocr_ocr.h")
        for fn in ("heocr_ocr_init", "heocr_ocr_free", "heocr_ocr_recognize",
                   "heocr_ocr_recognize_gray", "heocr_ocr_last_confidence",
                   "heocr_ocr_logical_from_visual", "heocr_ocr_logical_left_to_right",
                   "heocr_ocr_diff"):
            self.assertIn(fn, header)
        self.assertIsNone(re.search(r"heocr[_-]?debug", runtime, re.I))

    def test_diff_harness(self):
        runtime = text("src/heocr_ocr.cpp")
        self.assertIn('#include "crispembed_diff.h"', runtime)
        self.assertIn("heocr_ocr_diff(", runtime)
        self.assertIn('"heocr.stem"', runtime)
        self.assertIn('ln + "ffn_gelu"', runtime)
        self.assertIn("kDegenerateRowNorm", runtime)
        header = text("src/heocr_ocr.h")
        self.assertIn("int heocr_ocr_diff(heocr_ocr_context * ctx, const char * ref_path);", header)
        cmake = text("CMakeLists.txt")
        self.assertIn("add_executable(test-heocr-diff tests/test_heocr_diff.cpp)", cmake)
        self.assertIn("add_executable(test-heocr tests/test_heocr.cpp)", cmake)
        dumper = text("tools/dump_heocr_reference.py")
        for key in ("onnxruntime", "heocr.decoded", "heocr.visual", "ffn_gelu", "final_norm",
                    "--float-matmul", "float_matmul_model"):
            self.assertIn(key, dumper)
        doc = text("docs/heocr-ocr.md")
        for key in ("crispembed-diff", "crispembed-quantize", "quant-sweep.json", "argmax"):
            self.assertIn(key, doc)
        for name in ("quant-sweep.json", "stage-parity-f32.txt", "stage-parity-f16.txt",
                     "publish-handoff.json"):
            self.assertTrue((ROOT / "tests/results/heocr/20261231" / name).exists(), name)

    def test_synthetic_contract(self):
        harness = text("tests/test_paddle_sequence.cpp")
        self.assertIn("void heocr_fixture(const char * path)", harness)
        self.assertIn("void exercise_heocr()", harness)
        self.assertIn("exercise_heocr();", harness)
        self.assertIn("heocr_ocr_logical_from_visual(", harness)

    def test_fixture_provenance(self):
        fixture = json.loads(text("tests/data/heocr/fixture.json"))
        self.assertEqual(fixture["dataset"], "HeOCR/hebrew-handwriting-lines-v1")
        self.assertEqual(fixture["licence"], "CC0-1.0")
        self.assertTrue((ROOT / "tests/data/heocr" / fixture["file"]).exists())

    def test_mobile_records(self):
        d = ROOT / "tests/results/heocr/20270101"
        for name in ("stage-parity-f32.txt", "stage-parity-f16.txt", "stage-parity-int8-reference-f32.txt",
                     "quant-sweep.json", "cer-panel.json", "cer-panel-manifest.json", "publish.json"):
            self.assertTrue((d / name).exists(), name)
        sweep = json.loads(text("tests/results/heocr/20270101/quant-sweep.json"))
        self.assertEqual(sweep["profile"], "heocr-reader-handwriting-mobile-v1.0")
        self.assertEqual(sweep["recipes"]["f32"]["summary"]["lines_exact"], 9)
        self.assertEqual(sweep["recipes"]["f16"]["summary"]["lines_exact"], 9)
        self.assertEqual(sweep["recipes"]["f16"]["summary"]["argmax_mismatches"], 0)
        self.assertIn("default", sweep["recommendation"])
        parity = text("tests/results/heocr/20270101/stage-parity-f32.txt")
        self.assertIn("cos_min=1.0000000", parity)
        self.assertNotIn(" FAIL", parity)
        self.assertIn("mismatches=0/", parity)
        f16 = text("tests/results/heocr/20270101/stage-parity-f16.txt")
        self.assertNotIn(" FAIL", f16)
        doc = text("docs/heocr-ocr.md")
        self.assertIn("heocr-reader-handwriting-mobile", doc)
        self.assertIn("heocr-handwriting-mobile-v1.0", doc)
        self.assertIn("20270101", doc)

    def test_mobile_publish_record(self):
        record = json.loads(text("tests/results/heocr/20270101/publish.json"))
        self.assertEqual(record["upstream"], "HeOCR/heocr-reader-handwriting-mobile")
        self.assertEqual(record["upstream_file_sha256"],
                         "522e1cbad6f2c6501ba20c24e6717812b679bae66bd9db546d615b3d61f351f9")
        self.assertEqual(record["upstream_license"], "apache-2.0")
        self.assertEqual(record["destination"], "cstr/heocr-handwriting-mobile-v1.0-GGUF")
        self.assertTrue(record["published"])
        self.assertEqual(record["visibility_after_checks"], "public")
        revision = record["hub_revision"]
        self.assertRegex(revision, r"^[0-9a-f]{40}$")
        mgr = text("examples/cli/model_mgr.cpp").replace('"\n      "', "")
        hashes = text("examples/cli/model_hashes.h")
        for row in record["files"].values():
            self.assertIn(f'"{row["filename"]}"', mgr)
            self.assertRegex(row["sha256"], r"^[0-9a-f]{64}$")
            url = f"https://huggingface.co/cstr/heocr-handwriting-mobile-v1.0-GGUF/resolve/{revision}/{row['filename']}"
            self.assertIn(url, mgr)
            self.assertIn(f'"{url}",\n      "{row["sha256"]}"', hashes)
        doc = text("docs/heocr-ocr.md")
        self.assertIn(revision, doc)

    def test_env_docs(self):
        env = text("docs/environment-variables.md")
        for name in ("CRISPEMBED_HEOCR_OCR", "CRISPEMBED_HEOCR_BENCH"):
            self.assertIn(name, env)

    def test_sibling_graph_check(self):
        record = json.loads(text("tests/results/heocr/20261231/siblings-graph-check.json"))
        self.assertEqual(record["engine"], 29)
        self.assertEqual(record["baseline"]["onnx_sha256"],
                         "8cc46e527735330b49ecd077235fa64080e9d6f4cd039c26c8a466969f3e9d9f")
        names = {s["name"]: s for s in record["siblings"]}
        for name in ("heocr-reader-handwriting-mobile", "heocr-reader-print", "heocr-reader-modern",
                     "heocr-reader-pointed", "heocr-reader-literature", "heocr-reader-fullypointed",
                     "heocr-reader-table", "heocr-scan-table-detector"):
            self.assertIn(name, names)
            self.assertFalse(names[name]["converted"], name)
            self.assertFalse(names[name]["ran_test_heocr"], name)
            self.assertEqual(names[name]["licence"], "apache-2.0", name)
            self.assertRegex(names[name]["onnx_sha256"], r"^[0-9a-f]{64}$")
        mobile = names["heocr-reader-handwriting-mobile"]
        self.assertIn("4 transformer encoder layers", mobile["topology_family"])
        self.assertIn("256d", mobile["topology_family"])
        self.assertIn("DequantizeLinear", mobile["v14_converter"])
        self.assertEqual(mobile["line_height"], 64)
        self.assertEqual(mobile["num_classes"], 55)
        for name in ("heocr-reader-print", "heocr-reader-modern", "heocr-reader-pointed",
                     "heocr-reader-literature", "heocr-reader-fullypointed", "heocr-reader-table"):
            self.assertEqual(names[name]["line_height"], 48, name)
            self.assertIn("heocr.crnn.line.v1", names[name]["schema"], name)
            self.assertIn("/cnn/stem/stem.0/Conv", names[name]["v14_converter"], name)
        self.assertEqual(names["heocr-reader-print"]["num_classes"], 162)
        self.assertEqual(names["heocr-reader-modern"]["num_classes"], 171)
        order = next(r for r in record["other_heocr_repos_checked"] if r["repo"] == "HeOCR/heocr-order")
        self.assertFalse(order["present_on_hf"])
        tess = next(r for r in record["other_heocr_repos_checked"] if r["repo"] == "HeOCR/heocr-tess-modern")
        self.assertIn("Tesseract", tess["kind"])
        doc = text("docs/heocr-ocr.md")
        self.assertIn("siblings-graph-check.json", doc)
        self.assertIn("heocr-reader-handwriting-mobile", doc)
        self.assertIn("heocr.crnn.line.v1", doc)
        self.assertIn("None was\nconverted or run", doc)

    def test_cer_panel(self):
        manifest = json.loads(text("tests/results/heocr/20261231/cer-panel-manifest.json"))
        self.assertEqual(manifest["dataset"], "HeOCR/hebrew-handwriting-lines-v1")
        self.assertEqual(manifest["dataset_revision"], "031ab4274547ff3c1bb16f10b5e4ac3742f16523")
        self.assertEqual(manifest["licence"], "CC0-1.0")
        self.assertEqual(manifest["split"], "DEV")
        rows = manifest["rows"]
        indices = [r["index"] for r in rows]
        self.assertEqual(len(rows), 100)
        self.assertEqual(indices, sorted(set(indices)))
        self.assertIn(480, indices)
        for row in rows:
            self.assertTrue(row["text"].strip())
            self.assertIn("031ab4274547ff3c1bb16f10b5e4ac3742f16523/images/", row["url"])
        panel = json.loads(text("tests/results/heocr/20261231/cer-panel.json"))
        self.assertEqual(panel["dataset"], manifest["dataset"])
        self.assertEqual(panel["dataset_revision"], manifest["dataset_revision"])
        self.assertEqual(panel["dataset_license"], "CC0-1.0")
        self.assertEqual(panel["lines"], 100)
        self.assertEqual(panel["lines_decoded"], 100)
        self.assertEqual(panel["lines_failed"], [])
        self.assertEqual(panel["row_indices"], indices)
        self.assertEqual(panel["manifest"], "tests/results/heocr/20261231/cer-panel-manifest.json")
        for variant in ("raw", "norm", "norm_ns", "norm_np"):
            metrics = panel["metrics"][variant]
            self.assertTrue(0.0 < metrics["char_micro"] < 1.0, variant)
            self.assertEqual(metrics["lines_exact"], 0, variant)
        self.assertEqual(len(panel["per_line"]), 100)
        self.assertIn("beam", panel["decoder"])
        self.assertIn("text_clear", panel["subsets"])
        self.assertLess(panel["subsets"]["text_clear"]["norm_char_micro"],
                        panel["subsets"]["text_doubtful"]["norm_char_micro"])
        tool = text("tools/bench_heocr_handwriting_panel.py")
        for key in ("--manifest", "text_doubtful", "norm_np", "edit_distance"):
            self.assertIn(key, tool)
        doc = text("docs/heocr-ocr.md")
        self.assertIn("cer-panel.json", doc)
        self.assertIn("0.2694", doc)
        self.assertIn("cer-panel-manifest.json", doc)


if __name__ == "__main__":
    unittest.main()
