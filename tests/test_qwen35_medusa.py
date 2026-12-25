"""Unit tests for ENC-PSL/Medusa0.2Line-4B (HTR-04) profile, BF16 reader, and native grouped-GDN parity."""

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models"))
import qwen35_medusa02_profile as medusa


def _sample_config() -> dict:
    return {
        "model_type": "qwen3_5",
        "tie_word_embeddings": True,
        "text_config": {
            "hidden_size": 2560,
            "intermediate_size": 9216,
            "num_hidden_layers": 32,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "vocab_size": 248320,
            "full_attention_interval": 4,
            "hidden_act": "silu",
            "attn_output_gate": True,
            "rms_norm_eps": 1e-6,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "layer_types": ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(32)],
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000.0,
            },
        },
        "vision_config": {
            "depth": 24,
            "hidden_size": 1024,
            "intermediate_size": 4096,
            "num_heads": 16,
            "out_hidden_size": 2560,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_position_embeddings": 2304,
            "in_channels": 3,
            "hidden_act": "gelu_pytorch_tanh",
        },
    }


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header = {}
    offset = 0
    payload = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        payload.extend(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(payload)


class Medusa02ProfileTests(unittest.TestCase):
    def test_expected_schema_has_723_tensors_and_grouped_gdn_shapes(self):
        cfg = _sample_config()
        schema = medusa.expected_tensor_schema(cfg)
        self.assertEqual(len(schema), 723)
        self.assertEqual(schema["model.language_model.embed_tokens.weight"], [248320, 2560])
        self.assertEqual(schema["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"], [8192, 2560])
        self.assertEqual(schema["model.language_model.layers.0.linear_attn.in_proj_z.weight"], [4096, 2560])
        self.assertEqual(schema["model.language_model.layers.0.linear_attn.conv1d.weight"], [8192, 1, 4])
        self.assertEqual(schema["model.language_model.layers.0.linear_attn.A_log"], [32])
        self.assertEqual(schema["model.language_model.layers.3.self_attn.q_proj.weight"], [8192, 2560])
        self.assertEqual(schema["model.visual.patch_embed.proj.weight"], [1024, 3, 2, 16, 16])
        self.assertEqual(schema["model.visual.merger.linear_fc2.weight"], [2560, 4096])

    def test_rejects_tampered_config_and_revision(self):
        cfg = _sample_config()
        cfg["text_config"]["linear_num_key_heads"] = 32
        with self.assertRaises(ValueError):
            medusa.validate_config(cfg)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                medusa.load_profile(td, medusa.MODEL, "0" * 40)

    def test_zero_pytorch_safetensors_reader_bf16_f16_f32(self):
        f32_vals = np.array([1.5, -2.25, 0.0, 3.75], dtype=np.float32)
        bf16_u16 = (f32_vals.view(np.uint32) >> 16).astype("<u2")
        f16_vals = np.array([[0.5, -1.0], [2.0, 4.0]], dtype="<f2")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.safetensors"
            _write_safetensors(
                p,
                {
                    "a_bf16": ("BF16", [4], bf16_u16.tobytes()),
                    "b_f16": ("F16", [2, 2], f16_vals.tobytes()),
                    "c_f32": ("F32", [4], f32_vals.astype("<f4").tobytes()),
                },
            )
            got = {name: (dt, sh, arr) for name, dt, sh, arr in medusa.iter_safetensors_f32(p)}
            self.assertEqual(got["a_bf16"][0], "BF16")
            np.testing.assert_array_equal(got["a_bf16"][2], f32_vals)
            np.testing.assert_array_equal(got["b_f16"][2], f16_vals.astype(np.float32))
            np.testing.assert_array_equal(got["c_f32"][2], f32_vals)

    def test_native_grouped_gdn_and_frontend_binary(self):
        binary = ROOT / "build" / "test-qwen35-medusa"
        if not binary.is_file():
            self.skipTest("build/test-qwen35-medusa not built")
        res = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, msg=res.stdout + "\n" + res.stderr)
        self.assertIn("PASS MEDUSA_FRONTEND_AND_FENCE", res.stdout)
        self.assertIn("PASS test-qwen35-medusa", res.stdout)


if __name__ == "__main__":
    unittest.main()
