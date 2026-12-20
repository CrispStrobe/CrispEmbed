#!/usr/bin/env python3
"""Exercise mixed matrix precision on a small real GGUF, without model weights."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from gguf import GGUFReader, GGUFWriter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quantizer", default="build/crispembed-quantize")
    args = ap.parse_args()
    quantizer = str(Path(args.quantizer).resolve())
    with tempfile.TemporaryDirectory(prefix="crispembed-quant-override-") as directory:
        root = Path(directory)
        source, baseline, mixed = root / "source.gguf", root / "baseline.gguf", root / "mixed.gguf"
        rng = np.random.default_rng(42)
        data = {name: rng.normal(size=shape).astype(np.float32) for name, shape in {
            "token_embd.weight": (16, 256), "blk.0.ffn_gate.weight": (16, 256),
            "blk.0.ffn_down.weight": (16, 256), "blk.0.shortconv.in_proj.weight": (16, 256),
            "blk.0.shortconv.conv.weight": (256, 3), "blk.0.ffn_norm.weight": (256,),
            "untouched.weight": (16, 256), "narrow.weight": (16, 64), "float32.weight": (16, 256),
        }.items()}
        writer = GGUFWriter(str(source), "lfm2")
        writer.add_name("override-fixture")
        for name, values in data.items():
            writer.add_tensor(name, values)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

        def run(output, *rules):
            return subprocess.run([quantizer, str(source), str(output), "q4_k", *rules],
                                  capture_output=True, text=True)

        p = run(baseline)
        assert p.returncode == 0, p.stderr
        p = run(mixed, "--tensor-type", "*.ffn_*.*=q8_0",
                "--tensor-type", "blk.0.ffn_down.weight=f16",
                "--tensor-type", "blk.?.shortconv.*=f16",
                "--tensor-type", "token_embd.weight=f16",
                "--tensor-type", "narrow.weight=q6_k", "--tensor-type", "float32.weight=f32")
        assert p.returncode == 0, p.stderr
        before = {t.name: t for t in GGUFReader(baseline).tensors}
        after = {t.name: t for t in GGUFReader(mixed).tensors}
        for name, expected in {
            "token_embd.weight": "F16", "blk.0.ffn_gate.weight": "Q8_0",
            "blk.0.ffn_down.weight": "F16", "blk.0.shortconv.in_proj.weight": "F16",
            "blk.0.shortconv.conv.weight": "F32", "blk.0.ffn_norm.weight": "F32",
            "untouched.weight": "Q4_K", "narrow.weight": "Q8_0", "float32.weight": "F32",
        }.items():
            assert after[name].tensor_type.name == expected, (name, after[name].tensor_type)
        for name in ["blk.0.shortconv.conv.weight", "blk.0.ffn_norm.weight", "untouched.weight"]:
            np.testing.assert_array_equal(after[name].data, before[name].data)
        for name in ["token_embd.weight", "blk.0.ffn_down.weight", "blk.0.shortconv.in_proj.weight"]:
            np.testing.assert_array_equal(after[name].data, data[name].astype(np.float16))
        np.testing.assert_array_equal(after["float32.weight"].data, data["float32.weight"])
        # 4-bit override targets (docs/qwen2vl-q4k-recipes.md): from a Q8_0 base,
        # Q4_K on 256-wide rows, the legacy fallback on narrow rows, IQ4_NL.
        lowered = root / "lowered.gguf"
        p = subprocess.run([quantizer, str(source), str(lowered), "q8_0", "--tensor-type", "blk.0.ffn_gate.weight=q4_k",
                            "--tensor-type", "narrow.weight=q4_k", "--tensor-type", "blk.0.ffn_down.weight=iq4_nl",
                            "--tensor-type", "untouched.weight=q5_0"], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        low = {t.name: t.tensor_type.name for t in GGUFReader(lowered).tensors}
        for name, expected in {"blk.0.ffn_gate.weight": "Q4_K", "narrow.weight": "Q4_0",
                               "blk.0.ffn_down.weight": "IQ4_NL", "untouched.weight": "Q5_0",
                               "token_embd.weight": "Q8_0", "blk.0.ffn_norm.weight": "F32"}.items():
            assert low[name] == expected, (name, low[name])
        # A named qwen2vl policy refuses a model it was not measured on.
        p = subprocess.run([quantizer, str(source), str(root / "policy.gguf"), "q8_0"], capture_output=True, text=True,
                           env={**os.environ, "CRISPEMBED_QUANTIZE_QWEN2VL_POLICY": "teleocr_q4k_v1"})
        assert p.returncode != 0 and "needs a teleocr source" in p.stderr, p.stderr
        p = subprocess.run([quantizer, str(source), str(root / "policy.gguf"), "q8_0"], capture_output=True, text=True,
                           env={**os.environ, "CRISPEMBED_QUANTIZE_QWEN2VL_POLICY": "nope"})
        assert p.returncode != 0 and "unknown CRISPEMBED_QUANTIZE_QWEN2VL_POLICY" in p.stderr, p.stderr
        # OXR large-tensor policy: explicit overrides apply after the policy, so
        # a mixed recipe can protect the tied LM head (e.g. F16) while the other
        # large tables remain Q8_0/Q4_K as the policy selects.
        oxr_source, oxr_default, oxr_mixed = root / "oxr.gguf", root / "oxr-default.gguf", root / "oxr-mixed.gguf"
        oxr_tensors = {
            "llm.model.embed_tokens.weight": (16, 256), "llm.lm_head.weight": (16, 256),
            "llm.model.layers.0.self_attn.q_proj.weight": (16, 256),
            "llm.model.layers.0.mlp.gate_proj.weight": (16, 256),
            "llm.model.norm.weight": (256,), "vte.weight": (8, 256),
            "visual_tokenizer.head.0.weight": (8, 256), "visual_tokenizer.head.1.weight": (8,),
        }
        writer = GGUFWriter(str(oxr_source), "oxr")
        writer.add_name("oxr-override-fixture")
        for name, shape in oxr_tensors.items():
            writer.add_tensor(name, rng.normal(size=shape).astype(np.float32))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

        def run_oxr(output, *rules):
            return subprocess.run([quantizer, str(oxr_source), str(output), "q8_0", *rules],
                                  capture_output=True, text=True,
                                  env={**os.environ, "CRISPEMBED_QUANTIZE_OXR_LARGE": "mix"})

        p = run_oxr(oxr_default)
        assert p.returncode == 0, p.stderr
        default_types = {t.name: t.tensor_type.name for t in GGUFReader(oxr_default).tensors}
        assert default_types["llm.lm_head.weight"] == "Q8_0", default_types
        assert default_types["visual_tokenizer.head.0.weight"] == "Q4_K", default_types
        p = run_oxr(oxr_mixed, "--tensor-type", "llm.lm_head.weight=f16",
                    "--tensor-type", "llm.model.embed_tokens.weight=f16")
        assert p.returncode == 0, p.stderr
        mixed_types = {t.name: t.tensor_type.name for t in GGUFReader(oxr_mixed).tensors}
        assert mixed_types["llm.lm_head.weight"] == "F16", mixed_types
        assert mixed_types["llm.model.embed_tokens.weight"] == "F16", mixed_types
        assert mixed_types["visual_tokenizer.head.0.weight"] == "Q4_K", mixed_types
        assert mixed_types["vte.weight"] == "Q8_0", mixed_types
        assert mixed_types["llm.model.layers.0.self_attn.q_proj.weight"] == "Q8_0", mixed_types
        assert mixed_types["llm.model.norm.weight"] == "F32", mixed_types

        # A typo must fail before truncating a destination, rather than silently
        # producing the wrong precision mix. Invalid types fail at parsing.
        protected = root / "protected.gguf"
        protected.write_bytes(b"existing-output")
        for spec, message in [("missing.*=f16", "matches no tensor"), ("*=invalid", "Invalid tensor override")]:
            p = run(protected, "--tensor-type", spec)
            assert p.returncode != 0 and message in p.stderr
            assert protected.read_bytes() == b"existing-output"
        print("PASS: stored matrix types, wildcard/precedence, norm/conv preservation, "
              "F16/F32 values, Q6 fallback, 4-bit targets, qwen2vl policy guard and rejected overrides without "
              "output truncation")


if __name__ == "__main__":
    main()
