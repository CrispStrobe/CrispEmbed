#!/usr/bin/env python3
"""Model-free checks for the InternVL2-1B quantization recipes.

Builds a tiny InternVL2 GGUF whose row widths exercise the real geometry:
1024-wide vision blocks (K-quant capable), 896-wide decoder matrices (Q4_K/Q6_K
must fall back to 32-wide legacy blocks), 4864-wide ffn_down (Q4_K capable), and
a 4096-wide projector fc1 plus 896-wide fc2. Verifies the built-in InternVL2
guards and the research recipe overrides used by internvl2_fresh_compare.py.
"""
import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from gguf import GGUFReader, GGUFWriter


def fixture(path):
    shapes = {
        "v.patch_embed.weight": (588, 16),
        "v.patch_embed.bias": (1024,),
        "v.class_embedding": (1024,),
        "v.position_embedding": (1024, 16),
        "v.blk.0.attn_qkv.weight": (1024, 32),
        "v.blk.0.attn_proj.weight": (1024, 32),
        "v.blk.0.ffn_fc1.weight": (1024, 32),
        "v.blk.0.ffn_fc2.weight": (4096, 16),
        "v.blk.0.norm1.weight": (1024,),
        "v.proj.norm.weight": (4096,),
        "v.proj.fc1.weight": (4096, 16),
        "v.proj.fc2.weight": (896, 16),
        "l.embed_tokens.weight": (896, 32),
        "l.lm_head.weight": (896, 32),
        "l.blk.0.attn_norm.weight": (896,),
        "l.blk.0.attn_q.weight": (896, 32),
        "l.blk.0.attn_k.weight": (896, 8),
        "l.blk.0.attn_v.weight": (896, 8),
        "l.blk.0.attn_o.weight": (896, 32),
        "l.blk.0.attn_q.bias": (896,),
        "l.blk.0.ffn_norm.weight": (896,),
        "l.blk.0.ffn_gate.weight": (896, 32),
        "l.blk.0.ffn_up.weight": (896, 32),
        "l.blk.0.ffn_down.weight": (4864, 16),
    }
    rng = np.random.default_rng(7)
    writer = GGUFWriter(str(path), "internvl2")
    writer.add_name("internvl2-quant-fixture")
    for name, shape in shapes.items():
        # GGUFWriter reverses numpy dimensions; pass (ne1, ne0) so the loaded
        # ggml tensor has ne[0] = shape[0] (the contracted row width).
        writer.add_tensor(name, rng.normal(size=shape[::-1]).astype(np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def types_of(path):
    return {t.name: t.tensor_type.name for t in GGUFReader(str(path)).tensors}


def run(quantizer, source, output, base, *rules, env=None):
    cmd = [quantizer, str(source), str(output), base]
    for rule in rules:
        cmd += ["--tensor-type", rule]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr
    return types_of(output)


def metadata_has(path, key):
    fields = GGUFReader(str(path)).fields
    return key in fields


def run_policy(quantizer, source, output, base, name):
    env = {**os.environ, "CRISPEMBED_QUANTIZE_INTERNVL2_POLICY": name}
    types = run(quantizer, source, output, base, env=env)
    assert metadata_has(output, "internvl2.quantization.policy"), "policy metadata missing"
    return types


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quantizer", default="build/crispembed-quantize")
    args = ap.parse_args()
    quantizer = str(Path(args.quantizer).resolve())
    with tempfile.TemporaryDirectory(prefix="crispembed-internvl2-quant-") as directory:
        root = Path(directory)
        source = root / "source.gguf"
        fixture(source)
        q8 = run(quantizer, source, root / "q8.gguf", "q8_0")
        for name in ("v.blk.0.attn_qkv.weight", "v.blk.0.attn_proj.weight",
                     "v.blk.0.ffn_fc1.weight", "v.blk.0.ffn_fc2.weight",
                     "v.proj.fc1.weight", "v.proj.fc2.weight"):
            assert q8[name] == "F16", (name, q8[name])
        for name in ("l.embed_tokens.weight", "l.lm_head.weight", "l.blk.0.attn_q.weight",
                     "l.blk.0.ffn_gate.weight", "l.blk.0.ffn_down.weight"):
            assert q8[name] == "Q8_0", (name, q8[name])
        assert q8["v.position_embedding"] == "F32"
        assert q8["l.blk.0.attn_norm.weight"] == "F32"

        q4_default = run(quantizer, source, root / "q4-default.gguf", "q4_k")
        for name in ("l.blk.0.attn_q.weight", "l.blk.0.attn_k.weight", "l.blk.0.attn_v.weight",
                     "l.blk.0.attn_o.weight", "l.embed_tokens.weight", "l.lm_head.weight",
                     "v.blk.0.attn_qkv.weight", "v.proj.fc1.weight"):
            assert q4_default[name] == "Q8_0", (name, q4_default[name])
        assert q4_default["l.blk.0.ffn_down.weight"] == "Q4_K"
        # 896 is not divisible by 256: Q4_K falls back to Q4_0.
        assert q4_default["l.blk.0.ffn_gate.weight"] == "Q4_0"
        assert q4_default["l.blk.0.ffn_up.weight"] == "Q4_0"

        q4_iq4 = run(quantizer, source, root / "q4-iq4.gguf", "q4_k",
                     "v.*=f16",
                     "l.blk.*.ffn_gate.weight=iq4_nl",
                     "l.blk.*.ffn_up.weight=iq4_nl")
        assert q4_iq4["v.blk.0.attn_qkv.weight"] == "F16"
        assert q4_iq4["v.proj.fc2.weight"] == "F16"
        assert q4_iq4["l.blk.0.ffn_gate.weight"] == "IQ4_NL"
        assert q4_iq4["l.blk.0.ffn_up.weight"] == "IQ4_NL"
        assert q4_iq4["l.blk.0.ffn_down.weight"] == "Q4_K"

        q4_q5 = run(quantizer, source, root / "q4-q5.gguf", "q4_k",
                    "v.*=f16",
                    "l.blk.*.ffn_gate.weight=q5_0",
                    "l.blk.*.ffn_up.weight=q5_0")
        assert q4_q5["l.blk.0.ffn_gate.weight"] == "Q5_0"
        assert q4_q5["l.blk.0.ffn_up.weight"] == "Q5_0"
        assert q4_q5["v.blk.0.ffn_fc1.weight"] == "F16"

        q4_vis_q6 = run(quantizer, source, root / "q4-vis-q6.gguf", "q4_k",
                        "v.*=q6_k",
                        "l.blk.*.ffn_gate.weight=iq4_nl",
                        "l.blk.*.ffn_up.weight=iq4_nl")
        assert q4_vis_q6["v.blk.0.attn_qkv.weight"] == "Q6_K"
        assert q4_vis_q6["v.blk.0.ffn_fc2.weight"] == "Q6_K"
        assert q4_vis_q6["v.proj.fc1.weight"] == "Q6_K"
        # 896-wide projector fc2 cannot hold Q6_K; its chain falls back to Q8_0.
        assert q4_vis_q6["v.proj.fc2.weight"] == "Q8_0"
        assert q4_vis_q6["l.blk.0.ffn_gate.weight"] == "IQ4_NL"

        q8_policy = run_policy(quantizer, source, root / "q8-policy.gguf", "q8_0", "internvl2_q8_v1")
        assert q8_policy == q8, "internvl2_q8_v1 must equal the measured Q8_0 recipe"
        q8_lmhead = run_policy(quantizer, source, root / "q8-lmhead-policy.gguf", "q8_0", "internvl2_q8_lmhead_v1")
        assert q8_lmhead["l.lm_head.weight"] == "F16"
        for name, expected in q8.items():
            if name != "l.lm_head.weight":
                assert q8_lmhead[name] == expected, (name, q8_lmhead[name], expected)
        compact = run_policy(quantizer, source, root / "compact-policy.gguf", "q4_k", "internvl2_compact_v1")
        for name, expected in {
            "v.blk.0.attn_qkv.weight": "F16", "v.proj.fc2.weight": "F16",
            "l.embed_tokens.weight": "Q8_0", "l.lm_head.weight": "Q8_0",
            "l.blk.0.attn_q.weight": "Q8_0", "l.blk.0.attn_o.weight": "Q8_0",
            "l.blk.0.ffn_gate.weight": "Q8_0", "l.blk.0.ffn_up.weight": "Q8_0",
            "l.blk.0.ffn_down.weight": "Q6_K",
        }.items():
            assert compact[name] == expected, (name, compact[name])
        # Wrong base type and unknown policy must fail before writing output.
        p = subprocess.run([quantizer, str(source), str(root / "bad.gguf"), "q8_0"], capture_output=True, text=True,
                           env={**os.environ, "CRISPEMBED_QUANTIZE_INTERNVL2_POLICY": "internvl2_compact_v1"})
        assert p.returncode != 0 and "needs an internvl2 source and the q4_k base type" in p.stderr, p.stderr
        p = subprocess.run([quantizer, str(source), str(root / "bad.gguf"), "q8_0"], capture_output=True, text=True,
                           env={**os.environ, "CRISPEMBED_QUANTIZE_INTERNVL2_POLICY": "nope"})
        assert p.returncode != 0 and "unknown or conflicting" in p.stderr, p.stderr
        print("PASS: InternVL2 Q8_0/Q4_K vision, attention, head, 896-wide fallback and named policies")


if __name__ == "__main__":
    main()
