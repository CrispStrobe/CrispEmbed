"""Weight-free controls for tools/ci-heavy/internvl2_fresh_compare.py."""

import hashlib
import importlib.util
from pathlib import Path
import py_compile
import unittest

ROOT = Path(__file__).resolve().parent.parent


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class InternVL2FreshCompareControls(unittest.TestCase):
    def setUp(self):
        self.mod = load("internvl2_fresh", "tools/ci-heavy/internvl2_fresh_compare.py")

    def test_pins_and_default_pages_exist(self):
        self.assertEqual(self.mod.MODEL, "OpenGVLab/InternVL2-1B")
        self.assertEqual(len(self.mod.MODEL_REVISION), 40)
        self.assertEqual(len(self.mod.WEIGHTS_SHA256), 64)
        self.assertEqual(len(self.mod.GGUF_REVISION), 40)
        self.assertEqual(set(self.mod.VARIANTS), {"f16", "q8_0", "f32"})
        self.assertTrue(self.mod.CONVERTER.is_file())
        for name, spec in self.mod.VARIANTS.items():
            if name != "f32":
                self.assertEqual(len(spec["sha256"]), 64)
            self.assertTrue(spec["file"].endswith(".gguf"))
        for pid, rel in self.mod.DEFAULT_PAGES:
            self.assertTrue((ROOT / rel).is_file(), (pid, rel))
            self.assertGreater(hashlib.sha256((ROOT / rel).read_bytes()).digest_size, 0)

    def test_candidate_recipe_commands(self):
        self.assertEqual(set(self.mod.CANDIDATE_RECIPES), {
            "q8_fresh", "q8_f32src", "q4k_default", "q4k_vision_f16", "q4k_vision_f16_ffn_iq4nl",
            "q4k_vision_f16_ffn_q5_0", "q4k_vision_f16_ffn_q8_0",
            "q4k_vision_q6k_ffn_iq4nl", "q8_fresh_lmhead_f16",
            "q4k_vf16_down_q5k_gu_q5", "q4k_vf16_down_q6k_gu_q5",
            "q4k_vf16_down_q8_gu_q5", "q4k_vf16_down_q6k_gu_q8",
            "q4k_vf16_down_q5k_gu_q8", "q4k_vq8_down_q6k_gu_q5",
            "q4k_vq8_down_q8_gu_q5", "q8_policy_v1", "compact_policy_v1",
            "q8_f32src_lmhead_f16", "q8_f32src_lmhead_embed_f16", "q8_lmhead_policy_v1"})
        self.assertEqual(
            self.mod.candidate_quantize_command("/q", "in.gguf", "out.gguf", "q4k_vision_f16_ffn_iq4nl"),
            ["/q", "in.gguf", "out.gguf", "q4_k",
             "--tensor-type", "v.*=f16",
             "--tensor-type", "l.blk.*.ffn_gate.weight=iq4_nl",
             "--tensor-type", "l.blk.*.ffn_up.weight=iq4_nl"])
        self.assertEqual(
            self.mod.candidate_quantize_command("/q", "in.gguf", "out.gguf", "q8_fresh"),
            ["/q", "in.gguf", "out.gguf", "q8_0"])
        with self.assertRaises(KeyError):
            self.mod.candidate_quantize_command("/q", "in.gguf", "out.gguf", "missing")

    def test_precision_modes_and_bench_parse(self):
        self.assertTrue({"legacy", "f32", "attn", "vision", "vision_attn", "llm",
                         "matmul", "full"}.issubset(self.mod.PRECISION_MODES))
        self.assertEqual(self.mod.PRECISION_MODES["f32"], {"CRISPEMBED_INTERNVL2_F32_EXACT": "1"})
        self.assertEqual(self.mod.PRECISION_MODES["vision_attn"]["CRISPEMBED_INTERNVL2_PRECISION_MODE"],
                         "vision_attn")
        bench = self.mod.parse_bench(
            "[internvl2-bench] vision_encoder: 120ms\n"
            "[internvl2-bench] prefill: 340ms\n"
            "[internvl2-bench] decode_total: 800ms (8 steps)\n"
            "[internvl2-bench] total: 1200ms\n")
        self.assertEqual(bench, {"vision_encoder_ms": 120, "prefill_ms": 340, "decode_total_ms": 800,
                                 "decode_steps": 8, "generate_total_ms": 1200,
                                 "decode_ms_per_step": 100.0})
        self.assertEqual(self.mod.parse_bench("no bench output"), {})

    def test_stage_parsing_and_earliest_divergence(self):
        text = "\n".join([
            "  vis_patch_embed_t0: cos_min=1.000000 cos_glob=1.000000 max_abs=0.000000 |mine|=1.0000 |ref|=1.0000 PASS",
            "  vis_layer_23_t0: cos_min=0.999900 cos_glob=0.999950 max_abs=0.002100 |mine|=2.0000 |ref|=2.0000 PASS",
            "  llm_logits: cos_min=0.970000 cos_glob=0.999000 max_abs=0.300000 |mine|=8.0000 |ref|=8.1000 FAIL",
        ])
        stages = self.mod.parse_stage_lines(text)
        self.assertEqual([s["name"] for s in stages], ["vis_patch_embed_t0", "vis_layer_23_t0", "llm_logits"])
        self.assertAlmostEqual(stages[2]["max_abs"], 0.3)
        s = self.mod.summarize_stages(stages)
        self.assertEqual(s["count"], 3)
        self.assertTrue(s["complete"])
        self.assertEqual(s["earliest_stage_below_min_cos"], "llm_logits")
        self.assertEqual(s["earliest_stage_above_max_abs"], "vis_layer_23_t0")
        self.assertEqual(s["worst_cos_min"]["stage"], "llm_logits")
        self.assertEqual(s["worst_max_abs"]["stage"], "llm_logits")
        self.assertFalse(s["all_stages_min_cos"])
        self.assertFalse(s["all_stages_max_abs"])

    def test_empty_stage_parse_is_incomplete(self):
        self.assertEqual(self.mod.parse_stage_lines("no stage metrics here"), [])
        self.assertFalse(self.mod.summarize_stages([])["complete"])

    def test_native_backend_controls(self):
        self.assertEqual(set(self.mod.BACKENDS), {"cpu", "cuda", "vulkan"})
        self.assertEqual(self.mod.backend_env("cpu")["INTERNVL2_OCR_FORCE_CPU"], "1")
        self.assertEqual(self.mod.backend_env("cuda")["INTERNVL2_OCR_FORCE_CPU"], "0")
        self.assertEqual(self.mod.backend_env("vulkan")["INTERNVL2_OCR_FORCE_CPU"], "0")
        cpu_flags = self.mod.configure_flags("cpu")
        cuda_flags = self.mod.configure_flags("cuda", "75")
        vk_flags = self.mod.configure_flags("vulkan")
        self.assertIn("-DGGML_CUDA=OFF", cpu_flags)
        self.assertIn("-DGGML_CUDA=ON", cuda_flags)
        self.assertIn("-DGGML_CUDA_NO_VMM=ON", cuda_flags)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=75", cuda_flags)
        self.assertIn("-DGGML_CUDA=OFF", vk_flags)
        self.assertIn("-DGGML_VULKAN=ON", vk_flags)
        self.assertNotIn("-DGGML_CUDA=ON", cpu_flags)

    def test_text_metrics(self):
        m = self.mod.text_metrics("The quick brown fox.", "The quick  brown cat.")
        self.assertFalse(m["exact"])
        self.assertEqual(m["word_errors"], 1)
        self.assertGreater(m["character_errors"], 0)
        self.assertEqual(self.mod.text_metrics("a  b\nc", "a b c")["exact"], True)

    def test_scripts_parse(self):
        for rel in ("tools/dump_internvl2_upstream_reference.py",
                    "tools/ci-heavy/internvl2_fresh_compare.py",
                    "tools/ci-heavy/internvl2_resource_probe.py"):
            py_compile.compile(str(ROOT / rel), doraise=True)


if __name__ == "__main__":
    unittest.main()
