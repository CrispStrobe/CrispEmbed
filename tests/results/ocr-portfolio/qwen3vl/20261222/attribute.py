"""Attribute the archived Qwen3-VL 2B prefill drift by component. No weights needed.

Usage: python attribute.py [--check]
Reads the two committed 58-tap receipts plus logs.json and storage.json here.
Every tap cosine is the worst row, so ratios below describe one row per stage.
"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
LIMIT = 0.999
BLOCKS = [f"vis_layer_{i}" for i in range(24)]
VISION = BLOCKS + ["vis_merger_output"]
LAYERS = [f"llm_layer_{i}" for i in range(28)]
# Execution order. DeepStack is added after decoder layers 0, 1 and 2.
ORDER = VISION + ["llm_embed"] + [x for i in range(3) for x in (LAYERS[i], f"llm_post_ds_{i}")] + LAYERS[3:] + ["last_logits"]
QUANTS = ("q8_0", "q4_k")
GROUPS = ("pos", "ds", "tower", "vision", "embed", "both")


def loss(arm, stage):
    return 1 - arm["stages"][stage]["cos"]


def first(arm, names, limit=LIMIT):
    return next((n for n in names if arm["stages"][n]["cos"] < limit), None)


def first_split(a, b, names):
    """First tap where two arms print different numbers."""
    return next((n for n in names if a["stages"][n] != b["stages"][n]), None)


def validate(arms, logs):
    wanted = {"f16", *QUANTS, *(f"{q}-{g}" for q in QUANTS for g in GROUPS)}
    if set(arms) != wanted or set(logs["arms"]) != wanted:
        raise ValueError("arm list differs from the 15-arm replay")
    for name, arm in arms.items():
        if set(arm["stages"]) != set(ORDER):
            raise ValueError(f"{name}: tap list differs")
        for stage, row in arm["stages"].items():
            if (row["cos"] >= LIMIT) != (row["status"] == "PASS"):
                raise ValueError(f"{name}: {stage} verdict contradicts its cosine")
        log = logs["arms"][name]
        if len(log["tokens"]) != arm["token_count"] or (log["tokens"] == logs["reference_tokens"]) != arm["exact"]:
            raise ValueError(f"{name}: tokens contradict the receipt")


def jumps(arm, names, count=3):
    """Largest growth in worst-row loss between neighbouring blocks."""
    rows = [(loss(arm, b) / max(loss(arm, a), 1e-6), a, b) for a, b in zip(names, names[1:])]
    return [dict(before=a, after=b, ratio=round(r, 1), loss=[round(loss(arm, a), 6), round(loss(arm, b), 6)])
            for r, a, b in sorted(rows, reverse=True)[:count]]


def analyse(arms, logs, storage):
    validate(arms, logs)
    gold = logs["reference_tokens"]
    out = dict(schema="crispembed.qwen3vl-attribution.v1", model="Qwen3-VL-2B-Instruct", fixture="fox.png",
               run=logs["run"], limit=LIMIT, metric="worst-row cosine", stage_order=ORDER)

    out["vision_same_in_q8_and_q4"] = {
        g or "plain": first_split(arms[f"q8_0{g and '-' + g}"], arms[f"q4_k{g and '-' + g}"], VISION + ["llm_embed"]) is None
        for g in ("", *GROUPS)}
    out["position"] = dict(
        restored_bytes=storage["tensors"]["v.pos_embed.weight"]["f16"]["bytes"]
        - storage["tensors"]["v.pos_embed.weight"]["q8_0"]["bytes"],
        loss={s: {a: round(loss(arms[a], s), 6) for a in ("f16", "q8_0", "q8_0-pos", "q8_0-tower")}
              for s in ("vis_layer_0", "vis_layer_3", "vis_layer_9", "vis_layer_10", "vis_layer_17", "vis_layer_19",
                        "vis_layer_22", "vis_merger_output")},
        first_below_limit={a: first(arms[a], ORDER) for a in ("f16", "q8_0", "q8_0-pos", "q8_0-tower")},
        merger_rows_below_limit={a: logs["arms"][a]["merger_rows_below_0999"]
                                 for a in ("f16", "q8_0", "q8_0-pos", "q8_0-tower")})
    out["block_growth"] = {a: jumps(arms[a], BLOCKS) for a in ("f16", "q8_0", "q8_0-pos")}
    merger = [k for k in storage["tensors"] if k.startswith("v.merger.")]
    out["merger"] = dict(
        weights_same_type_everywhere=all(
            storage["tensors"][k][q]["types"] == storage["tensors"][k]["f16"]["types"] for k in merger for q in QUANTS),
        equals_f16_when_tower_restored=all(
            arms[f"{q}-tower"]["stages"]["vis_merger_output"] == arms["f16"]["stages"]["vis_merger_output"] for q in QUANTS))
    out["deepstack"] = {q: dict(
        first_change_from_plain=first_split(arms[q], arms[f"{q}-ds"], ORDER),
        first_change_with_clean_tower=first_split(arms[f"{q}-tower"], arms[f"{q}-vision"], ORDER),
        logits_with_clean_tower=[arms[f"{q}-{g}"]["stages"]["last_logits"]["cos"] for g in ("tower", "vision")],
        tokens_changed=logs["arms"][q]["tokens"] != logs["arms"][f"{q}-ds"]["tokens"]) for q in QUANTS}
    out["decoder"] = {q: dict(
        input_equals_f16=first_split(arms["f16"], arms[f"{q}-vision"], VISION + ["llm_embed"]) is None,
        first_below_limit=first(arms[f"{q}-vision"], ORDER[len(VISION):]),
        layer_0=arms[f"{q}-vision"]["stages"]["llm_layer_0"]["cos"],
        last_logits=arms[f"{q}-vision"]["stages"]["last_logits"]["cos"],
        last_logits_with_f32_embedding=arms[f"{q}-both"]["stages"]["last_logits"]["cos"],
        exact_tokens=arms[f"{q}-vision"]["exact"]) for q in QUANTS}
    out["kv"] = dict(
        prefill_reads_graph_tensors="src/qwen2vl_ocr.cpp builds prefill attention from K and V in the graph. "
                                    "The cache receives copies.",
        taps_identical_with_and_without_cache_writes=all(
            a["prefill_passes"] == 2 and not a["taps_changed_between_passes"] for a in logs["arms"].values()),
        can_affect_first_token=False, later_tokens_measured=False)

    preambles = {n: a["tokens"][:len(a["tokens"]) - len(gold)] for n, a in logs["arms"].items() if a["tokens"] != gold}
    out["preamble"] = dict(
        arms=sorted(preambles), ids=next(iter(preambles.values())),
        same_ids_everywhere=len({tuple(p) for p in preambles.values()}) == 1,
        suffix_equals_reference=all(logs["arms"][n]["tokens"][-len(gold):] == gold for n in preambles),
        first_choice=[gold[0], next(iter(preambles.values()))[0]],
        q4_exact_arms=sorted(n for n in arms if n.startswith("q4_k") and arms[n]["exact"]),
        logits_cosine={n: arms[n]["stages"]["last_logits"]["cos"] for n in sorted(arms) if n.startswith("q4_k")})
    out["missing"] = dict(
        reference_taps_never_compared=sorted({t for a in logs["arms"].values() for t in a["reference_only"]}),
        reference_taps_never_captured=["patch embedding before position", "learned position", "vis_layer_10 attention and FFN",
                                       "DeepStack merger outputs", "logits after the first generated token"])
    return out


def load():
    read = lambda p: json.loads(p.read_text())
    arms = read(ROOT / "qwen3vl-mixed.json")
    base = read(ROOT / "qwen3vl.json")
    if any(base[k]["stages"] != arms[k]["stages"] for k in base):
        raise ValueError("the two receipts disagree")
    return arms, read(HERE / "logs.json"), read(HERE / "storage.json")


if __name__ == "__main__":
    text = json.dumps(analyse(*load()), indent=1) + "\n"
    target = HERE / "attribution.json"
    if "--check" in sys.argv:
        raise SystemExit(target.read_text() != text)
    target.write_text(text)
