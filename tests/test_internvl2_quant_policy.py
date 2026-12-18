#!/usr/bin/env python3
"""The named InternVL2 quantizer policies equal their measured recipes (no weights).

tools/quantize.cpp (CRISPEMBED_QUANTIZE_INTERNVL2_POLICY) and
tools/internvl2_quant_recipes.json must agree: the C++ rule table equals the
JSON `policy_rules`, and those rules resolve every tensor class to the same
type as the measured recipe they stand for.
"""
from fnmatch import fnmatchcase
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]

NAMES = [
    "v.patch_embed.weight",
    "v.blk.0.attn_qkv.weight",
    "v.blk.23.attn_proj.weight",
    "v.blk.0.ffn_fc1.weight",
    "v.blk.0.ffn_fc2.weight",
    "v.proj.fc1.weight",
    "v.proj.fc2.weight",
    "l.embed_tokens.weight",
    "l.lm_head.weight",
    "l.blk.0.attn_q.weight",
    "l.blk.0.attn_k.weight",
    "l.blk.0.attn_v.weight",
    "l.blk.0.attn_o.weight",
    "l.blk.0.ffn_gate.weight",
    "l.blk.0.ffn_up.weight",
    "l.blk.0.ffn_down.weight",
    "l.blk.23.attn_q.weight",
    "l.blk.23.ffn_down.weight",
]


def resolve(rules, name, base):
    out = base
    for rule in rules:
        pattern, _, kind = rule.rpartition("=")
        if fnmatchcase(name, pattern):
            out = kind
    return out


def cpp_policies():
    src = (ROOT / "tools/quantize.cpp").read_text()
    table = src[src.index("internvl2_policies() {"):src.index("static const Internvl2Policy")]
    out = {}
    heads = list(re.finditer(r'\{\s*"(internvl2_\w+)",\s*GGML_FTYPE_MOSTLY_(\w+),', table))
    for i, m in enumerate(heads):
        body = table[m.end():heads[i + 1].start() if i + 1 < len(heads) else len(table)]
        rules = [f"{p}={t.lower()}" for p, t in re.findall(r'\{\s*"([^"]+)",\s*GGML_TYPE_(\w+)\s*\}', body)]
        out[m.group(1)] = (m.group(2).lower(), rules)
    return out


def main():
    recipes = json.loads((ROOT / "tools/internvl2_quant_recipes.json").read_text())
    cpp = cpp_policies()
    assert set(cpp) == {"internvl2_q8_lmhead_v1", "internvl2_q8_v1", "internvl2_compact_v1"}, cpp
    assert recipes["selection"]["q8"] == "internvl2_q8_lmhead_v1"
    for name, (base, rules) in cpp.items():
        entry = recipes["policies"][name]
        assert entry["env"] == {"CRISPEMBED_QUANTIZE_INTERNVL2_POLICY": name}, entry
        assert entry["policy_rules"] == rules, (name, rules, entry["policy_rules"])
        assert base == entry["type"]
        if name in ("internvl2_q8_v1", "internvl2_q8_lmhead_v1"):
            for tensor in NAMES:
                got = resolve(rules, tensor, "q8_0")
                if tensor.startswith("v.") or (name == "internvl2_q8_lmhead_v1" and tensor == "l.lm_head.weight"):
                    expected = "f16"
                else:
                    expected = "q8_0"
                assert got == expected, (name, tensor, got)
        else:
            for tensor in NAMES:
                got = resolve(rules, tensor, "q4_k")
                if tensor.startswith("v."):
                    expected = "f16"
                elif tensor.endswith("ffn_down.weight"):
                    expected = "q6_k"
                elif tensor == "l.embed_tokens.weight" or tensor == "l.lm_head.weight":
                    expected = "q8_0"
                elif any(k in tensor for k in (".attn_q.", ".attn_k.", ".attn_v.", ".attn_o.",
                                               ".ffn_gate.", ".ffn_up.")):
                    expected = "q8_0"
                else:
                    expected = "q4_k"
                assert got == expected, (name, tensor, got, expected)
    print("PASS: internvl2 quantizer policies equal their measured recipes")


if __name__ == "__main__":
    main()
