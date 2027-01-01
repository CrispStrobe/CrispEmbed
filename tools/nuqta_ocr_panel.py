#!/usr/bin/env python3
"""Check file-to-text runs against original captures, the tokenizer and printed text."""
import argparse
import json
from pathlib import Path
import unicodedata

from nuqta_ocr_dump import SOURCE, check, digest
from nuqta_ocr_report import summarize

TESTS = Path(__file__).resolve().parents[1] / "tests"
PANEL = TESTS / "results/ocr-portfolio/nuqta/08b"
BASELINES = ("f32", "f16", "q8_0", "q4_k", "attn")


def score(truth, text):
    ref, hyp = (unicodedata.normalize("NFC", s) for s in (truth, text))
    row = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        next_row = [i]
        for j, b in enumerate(hyp, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (a != b)))
        row = next_row

    def equal_subset(predicate):
        parts = ["".join(filter(predicate, s)) for s in (ref, hyp)]
        return parts[0] == parts[1] if any(parts) else None

    return dict(nfc_characters=len(ref), edits=row[-1], digits_equal=equal_subset(str.isdecimal),
                combining_marks_equal=equal_subset(unicodedata.combining))


def compare(log, variant, capture, tokenizer, truth):
    precision = {"attn": "q4_k", "cascade": "f32"}.get(variant, variant)
    expected = capture["f32"]["ids"]
    run = summarize(log, expected, precision)
    ids = run["different_ids"] or expected
    text = tokenizer.decode(ids, skip_special_tokens=True)
    if run["native"] != dict(prompt_tokens=capture["prompt_tokens"], decoded=text):
        raise ValueError(f"Native prompt or decoded text mismatch in {log}")
    out = {k: run[k] for k in ("comparisons", "strict_failures", "calibrated_failures", "greedy_ids_equal",
                               "stop", "max_score_abs", "logit_gate_this_case", "log_sha256")}
    out["min_score_cos"] = run["worst_score"]["global_cos"]
    out["worst_step"] = run["decision"]["index"]
    out["first_strict"] = (run["first_failure"] or {}).get("name")
    for suffix in ("row", "global"):
        stage = run["lowest_intermediate_" + suffix]
        out["lowest_" + suffix] = [stage["name"], stage["min_cos" if suffix == "row" else "global_cos"]]
    if not run["greedy_ids_equal"]:
        out.update(text=text, ids=ids, first_difference=run["first_difference"], score=score(truth, text))
    return out, ids, text


def panel(root, model):
    import tokenizers
    check(model, {"tokenizer.json": SOURCE["tokenizer.json"]})
    if tokenizers.__version__ != "0.22.2":
        raise ValueError("Requires tokenizers 0.22.2")
    tokenizer = tokenizers.Tokenizer.from_file(str(model / "tokenizer.json"))
    anchor = json.loads((PANEL / "invoice-capture.json").read_text())
    storage = json.loads((PANEL / "invoice-diff.json").read_text())["variants"]
    hashes = dict(line.split()[::-1] for line in (root / "weights.sha256").read_text().splitlines())
    if hashes != {v + ".gguf": storage[v]["sha256"] for v in BASELINES}:
        raise ValueError("Weights differ from invoice experiment")
    result = {}
    labels = json.loads((PANEL / "panel-truth.json").read_text())
    if set(labels) != {"printed", "marks", "digits", "invoice"} or not all(labels.values()):
        raise ValueError("Incomplete panel labels")
    for name, truth in labels.items():
        path = root / name
        capture = json.loads((path / "capture.json").read_text())
        image = TESTS / "regression/images/cc0/arabic_printed_line.png" if name == "printed" else PANEL / (name + ".png")
        fields = ("source", "revision", "upstream", "source_hashes", "upstream_hashes", "versions", "threads",
                  "max_new_tokens", "stops", "enable_thinking", "rendered_prompt")
        if digest(image) != capture["image_sha256"] or any(capture[k] != anchor[k] for k in fields):
            raise ValueError(f"Unexpected image or capture settings for {name}")
        for key in ("bf16", "f32"):
            if tokenizer.decode(capture[key]["ids"]) != capture[key]["text"]:
                raise ValueError(f"Original decoding mismatch for {name}")
        if name == "invoice" and (capture["f32"] != anchor["f32"]
                                  or capture["artifacts"]["official-delta.gguf"] != anchor["artifacts"]["official-delta.gguf"]):
            raise ValueError("Invoice anchor changed")
        logs = root / "log"
        runs = {}
        variants = ("attn",) if name == "invoice" else BASELINES
        for variant in (*variants, "cascade"):
            log = logs / f"{name}-{variant}.diff"
            runs[variant], ids, text = compare(log, variant, capture, tokenizer, truth)
            if variant == "attn":
                status = f"prompt={capture['prompt_tokens']} generated={len(ids)} eos={ids[-1]}\n"
                if ((logs / f"{name}.txt").read_bytes() != text.encode()
                        or (logs / f"{name}.stderr").read_text() != status):
                    raise ValueError(f"Independent reading mismatch for {name}")
        info = {k: capture[k] for k in ("image_sha256", "size", "prompt_tokens", "grid", "npz_stages", "f32")}
        if capture["bf16"] != capture["f32"]:
            info["bf16"] = capture["bf16"]
        result[name] = dict(info, bf16_equal=capture["bf16"] == capture["f32"],
                            reference_sha256=capture["artifacts"]["official-delta.gguf"],
                            taps_sha256=digest(path / "taps.json"), truth=truth,
                            score=score(truth, capture["f32"]["text"]), independent_attn_equal=True, runs=runs)
    return dict(weights=hashes, cases=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    print(json.dumps(panel(args.root, args.model), indent=2, ensure_ascii=False))
