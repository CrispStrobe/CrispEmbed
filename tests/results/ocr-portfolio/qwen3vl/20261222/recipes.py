"""Bounded tensor-protection arms for Qwen3-VL 2B. Standard library only.

An arm is an ordered list of (pattern, source) rules over GGUF tensor names. The last match
wins and unmatched tensors stay original. Sources are orig, q8_0 and q4_k: the tensors of the
published files. `act` says which activations are rounded the way ggml's CPU kernels round
them before a quantized matrix product: "kernel" follows each weight type, "none" rounds
nothing, and a list of (pattern, type) rules rounds inputs even where weights are original.
"""
import re

V_BLOCK = r"v\.blk\.\d+\."
V_ALL = r"v\.(blk|deepstack|pos_embed)\."
POS = r"v\.pos_embed\."
DS = r"v\.deepstack\."
EMBED = r"l\.embed_tokens\."
DEC = r"l\.blk\."
OPS = dict(q="attn_q", k="attn_k", v="attn_v", o="attn_o", gate="ffn_gate", up="ffn_up", down="ffn_down")


def layers(prefix, first, last):
    return rf"{prefix}\.blk\.({'|'.join(map(str, range(first, last + 1)))})\."


Q8 = [(".", "q8_0")]
Q4 = [(".", "q8_0"), (DEC, "q4_k")]
ATTN = DEC + r"\d+\.attn_"
FFN = DEC + r"\d+\.ffn_"

# Vision with an original decoder. These fill the split missing from the native 15-arm replay.
VISION = {
    "v-pos": [(POS, "q8_0")],
    "v-blocks": [(V_BLOCK, "q8_0")],
    "v-deepstack": [(DS, "q8_0")],
    "v-all": [(V_ALL, "q8_0")],
    **{f"v-all-keep-{op}": [(V_ALL, "q8_0"), (V_BLOCK + op, "orig")]
       for op in ("attn_qkv", "attn_proj", "ffn_fc1", "ffn_fc2")},
    "v-all-keep-pos-0-9": [(V_ALL, "q8_0"), (POS, "orig"), (layers("v", 0, 9), "orig")],
    "v-all-keep-pos-0-10": [(V_ALL, "q8_0"), (POS, "orig"), (layers("v", 0, 10), "orig")],
    "v-all-keep-pos-10-23": [(V_ALL, "q8_0"), (POS, "orig"), (layers("v", 10, 23), "orig")],
    **{f"v-only-{i}": [(layers("v", i, i), "q8_0")] for i in range(24)},
}
# Decoder with original vision, so the image features are exact. The unprotected case is q4_k-vision.
DECODER = {
    "d-q4-blocks": [(DEC, "q4_k")],
    **{f"d-q4-{n}-q8": [(DEC, "q4_k"), (EMBED, "q8_0"), (DEC + r"\d+\." + op + r"\.", "q8_0")]
       for n, op in OPS.items()},
    "d-q4-attn-q8": [(DEC, "q4_k"), (EMBED, "q8_0"), (ATTN, "q8_0")],
    "d-q4-ffn-q8": [(DEC, "q4_k"), (EMBED, "q8_0"), (FFN, "q8_0")],
    **{f"d-q4-layers-{a}-{b}-q8": [(DEC, "q4_k"), (EMBED, "q8_0"), (layers("l", a, b), "q8_0")]
       for a, b in ((0, 2), (3, 9), (10, 18), (19, 27))},
}
# Same recipes as the native replay, for a direct comparison with its receipts.
NATIVE = {f"{q}{g}": base + keep for q, base in (("q8_0", Q8), ("q4_k", Q4)) for g, keep in (
    ("", []), ("-pos", [(POS, "orig")]), ("-ds", [(DS, "orig")]),
    ("-tower", [(V_BLOCK, "orig"), (POS, "orig")]), ("-vision", [(V_ALL, "orig")]),
    ("-embed", [(EMBED, "orig")]), ("-both", [(V_ALL, "orig"), (EMBED, "orig")]))}
VISION_ORIG = [(V_ALL, "orig")]
POS_0_9 = [(POS, "orig"), (layers("v", 0, 9), "orig")]
CANDIDATES = {
    "mix-vision": Q4 + VISION_ORIG,
    "mix-vision-attn": Q4 + VISION_ORIG + [(ATTN, "q8_0")],
    "mix-vision-down": Q4 + VISION_ORIG + [(FFN + "down", "q8_0")],
    "mix-vision-attn-down": Q4 + VISION_ORIG + [(ATTN, "q8_0"), (FFN + "down", "q8_0")],
    "mix-vision-layers-0-2": Q4 + VISION_ORIG + [(layers("l", 0, 2), "q8_0")],
    "mix-down": Q4 + [(FFN + "down", "q8_0")],
    "mix-pos-down": Q4 + [(POS, "orig"), (FFN + "down", "q8_0")],
    "mix-pos-down-0-2": Q4 + [(POS, "orig"), (layers("l", 0, 2) + "ffn_down", "q8_0")],
    "mix-vision-q8": Q8 + VISION_ORIG,
    "mix-pos-0-9": Q4 + POS_0_9,
    "mix-pos-0-9-down": Q4 + POS_0_9 + [(FFN + "down", "q8_0")],
}
# Rounding alone, with every weight original.
ROUNDING = {
    "v-round-only": ([], [(V_BLOCK, "q8_0"), (DS, "q8_0")]),
    "v-round-block-10": ([], [(layers("v", 10, 10), "q8_0")]),
    "d-round-only-q8k": ([], [(DEC, "q8_k"), (EMBED, "q8_0")]),
}


def pick(rules, name, default="orig"):
    found = default
    for pattern, source in rules:
        if re.match(pattern, name):
            found = source
    return found


def assign(rules, names):
    """Source per quantizable tensor. Every rule must match something."""
    for pattern, _ in rules:
        if not any(re.match(pattern, n) for n in names):
            raise ValueError(f"rule matches no tensor: {pattern}")
    return {n: pick(rules, n) for n in names}


def expand(storage):
    """Full names and per-tensor bytes of every tensor that is quantized in a published file."""
    out = {}
    for name, row in storage["tensors"].items():
        if not row["q4_k"]["types"][0].startswith("Q"):
            continue
        for i in range(row["count"]):
            out[name.replace(".N.", f".{i}.")] = {q: row[q]["bytes"] // row["count"] for q in ("f16", "q8_0", "q4_k")}
    return out


def file_bytes(rules, storage):
    """File size of a recipe that starts from the published Q4_K file."""
    table = expand(storage)
    key = dict(orig="f16", q8_0="q8_0", q4_k="q4_k")
    return storage["files"]["q4_k"] + sum(
        table[n][key[s]] - table[n]["q4_k"] for n, s in assign(rules, table).items())


def fox_arms():
    """(name, rules, act) in priority order."""
    out = [(n, NATIVE[n], act) for n in ("q8_0", "q4_k", "q8_0-pos", "q4_k-pos", "q8_0-tower", "q4_k-tower",
                                         "q8_0-vision", "q4_k-vision", "q8_0-both", "q4_k-both",
                                         "q8_0-ds", "q4_k-ds", "q8_0-embed", "q4_k-embed") for act in ("kernel", "none")]
    out += [(n, r, a) for n, (r, a) in ROUNDING.items()]
    out += [(n, r, act) for n, r in VISION.items() if not n.startswith("v-only") for act in ("kernel", "none")]
    out += [(n, r, act) for n, r in DECODER.items() for act in ("kernel", "none")]
    out += [(n, r, "kernel") for n, r in VISION.items() if n.startswith("v-only")]
    return out


# Page replay. A run without every required row is rejected. Extra arms only use up spare time.
PAGE_ARMS = dict(q4_k=Q4, q8_0=Q8, **CANDIDATES, **{"q4_k-pos": NATIVE["q4_k-pos"]})
PAGE_REQUIRED = ("q4_k", "mix-pos-0-9-down", "q8_0", "mix-pos-0-9", "mix-down")
PAGE_TEXT = ("q4_k", "mix-pos-0-9-down", "q8_0")
PAGE_EXTRA = ("mix-pos-down", "mix-vision-down", "mix-pos-down-0-2", "q4_k-pos")
