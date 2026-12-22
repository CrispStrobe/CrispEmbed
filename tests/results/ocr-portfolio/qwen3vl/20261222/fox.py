"""Reduce and read the matched-logit fox batch. Standard library only.

    python fox.py --reduce RUN.log BUNDLE.py > fox.json   keep the batch rows in compact form
    python fox.py                                         print the tables used in HANDOFF.md

Arms are simulated in PyTorch by replay.py with weights from the published files. They are
compared here with the native replay of the same recipes.
"""
import hashlib
import json
from pathlib import Path
import statistics
import sys

import recipes

HERE = Path(__file__).resolve().parent
COLUMNS = ["cos", "below", "worst", "ref_norm", "norm", "max_abs"]
VISION = ("vis_layer_0", "vis_layer_9", "vis_layer_10", "vis_layer_22", "vis_merger_output")


def reduce(log, bundle):
    raw = Path(log).read_bytes()
    lines = raw.decode(errors="replace").splitlines()
    rows = [json.loads(line[4:]) for line in lines if line.startswith("ROW ")]
    out = dict(schema="crispembed.qwen3vl-fox-replay.v1", code_commit="42b7e817bd2078f4375aec550083f71d8425afed",
               log_sha256=hashlib.sha256(raw).hexdigest(), bundle_sha256=hashlib.sha256(Path(bundle).read_bytes()).hexdigest())
    for row in rows:
        kind = row.pop("kind")
        if kind != "fox":
            out[kind] = row
    out["ended_with"] = next((line for line in reversed(lines) if "Error" in line and not line.startswith("ROW ")), None)
    out["stage_columns"] = COLUMNS
    out["arms"] = [dict(row, stages={k: [s["cos"], s["below"], s["worst"], *s["norms"], s["max_abs"]] for k, s in row["stages"].items()})
                   for row in rows if "arm" in row and "stages" in row]
    return out


def write(data):
    """One line per arm, so that a changed arm is a changed line."""
    arms = ",\n".join("  " + json.dumps(a, separators=(",", ":")) for a in data["arms"])
    head = json.dumps({k: v for k, v in data.items() if k != "arms"}, indent=1)
    return head[:-2] + ',\n "arms": [\n' + arms + "\n ]\n}\n"


def load():
    read = lambda p: json.loads(p.read_text())
    data = read(HERE / "fox.json")
    return data, {(a["arm"], a["act"]): a for a in data["arms"]}, read(HERE.parent.parent / "qwen3vl-mixed.json"), read(HERE / "storage.json")


def native_gap(arms, native, act):
    """Median and largest worst-row cosine difference from the native arms, per part."""
    gaps = {"vision blocks": [], "decoder layers": [], "first logits": []}
    for name in recipes.NATIVE:
        for stage, row in native[name]["stages"].items():
            part = {"vis_layer": "vision blocks", "llm_layer": "decoder layers"}.get(stage[:9])
            if part:
                gaps[part].append(abs(arms[name, act]["stages"][stage][0] - row["cos"]))
        gaps["first logits"].append(abs(arms[name, act]["logits"]["cos_first"] - native[name]["stages"]["last_logits"]["cos"]))
    return {k: (statistics.median(v), max(v)) for k, v in gaps.items()}


def table(head, rows):
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [head, ["---"] * len(head), *rows])


def tables():
    data, arms, native, storage = load()
    gaps = {act: native_gap(arms, native, act) for act in ("kernel", "none")}
    agree = table(["Part", "Activations rounded, median", "largest", "Not rounded, median", "largest"], [
        [part, *(f"{x:.4f}" for act in ("kernel", "none") for x in gaps[act][part])] for part in gaps["kernel"]])
    vision = table(["Quantized", "Activations", "Block 0", "Block 9", "Block 10", "Block 22", "Merger", "First logits", "Margin"], [
        [label, act, *(f"{arms[a, act]['stages'][s][0]:.4f}" for s in VISION),
         f"{arms[a, act]['logits']['cos_first']:.4f}", f"{arms[a, act]['margin']:.2f}"] for label, a, act in (
            ("Position table only", "v-pos", "none"), ("All blocks", "v-blocks", "none"), ("All blocks", "v-blocks", "kernel"),
            ("Nothing, rounding only", "v-round-only", "rules"), ("All vision", "v-all", "kernel"),
            ("Blocks 11–23, DeepStack", "v-all-keep-pos-0-10", "kernel"))])
    decoder = table(["Decoder tensors at Q8_0, rest Q4_K", "File bytes", "First logits", "Lowest of 17", "Changed choices", "Margin"], [
        [label, f"{recipes.file_bytes(recipes.CANDIDATES['mix-vision'] + extra, storage):,}", f"{r['logits']['cos_first']:.4f}",
         f"{r['logits']['cos_min']:.4f}", r["logits"]["flips"], f"{r['margin']:.2f}"] for label, extra, r in (
            ("None", [], arms["q4_k-vision", "kernel"]),
            *((label, [recipes.DECODER[a][-1]], arms[a, "kernel"]) for label, a in (
                ("`ffn_down`", "d-q4-down-q8"), ("`ffn_up`", "d-q4-up-q8"), ("`ffn_gate`", "d-q4-gate-q8"), ("All FFN", "d-q4-ffn-q8"),
                ("All attention", "d-q4-attn-q8"), ("Layers 0–2", "d-q4-layers-0-2-q8"), ("Layers 3–9", "d-q4-layers-3-9-q8"),
                ("Layers 10–18", "d-q4-layers-10-18-q8"), ("Layers 19–27", "d-q4-layers-19-27-q8"))))])
    return agree, vision, decoder


if __name__ == "__main__":
    if sys.argv[1:2] == ["--reduce"]:
        sys.stdout.write(write(reduce(*sys.argv[2:4])))
    else:
        print("\n\n".join(tables()))
