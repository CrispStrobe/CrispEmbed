"""Cross-check saved receipts and write a human-readable model table."""

import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "docs" / "validation"
BASE = ROOT / "nlp"
LANGUAGES = {
    "ar": "Arabic",
    "grc": "Ancient Greek",
    "he": "Hebrew",
    "fa": "Persian",
    "la": "Latin",
}
THRESHOLDS = {"f32": 0.99, "f16": 0.98, "q8_0": 0.97, "q4_0": 0.94}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pct(n):
    return "—" if n is None else f"{100 * n:.2f}%"


def generate():
    lines = [
        "# Multilingual GGUF results",
        "",
        "Each row uses pretokenized surface forms from the indicated UD test split. POS accuracy and attachment scores have task-specific denominators. LAS uses the reduced relation inventory. Entity F1 is token-level. A dash means the test set supplied no corresponding labels.",
        "",
        "The panel agreement column counts tokens on a separate precision panel for which POS, relation, head and entity label all match the PyTorch F32 prediction. The UD change count measures tokens with any decoded difference against native F32 of the same size. The last column lists projections kept in F16 during quantization. Biases and distance scores use their recorded storage types. See the [verification checklist](../../nlp-tasklist.md) for limitations.",
        "",
    ]
    checked = read(BASE / "complete.json")
    expected = set()
    for lang, label in LANGUAGES.items():
        here = BASE / lang
        scores = read(here / "gold.json")
        source = read(here / f"{lang}-eval.jsonl.receipt.json")
        path = (
            here / "precision.json"
            if lang != "ar"
            else ROOT / "crisparabic/v2/precision.json"
        )
        precision = read(path)
        names = set()
        inputs = source["counts"]["test"]
        changes = read(here / "changes.json")
        if changes["tokens"] != inputs["emitted_tokens"]:
            raise ValueError(f"{lang}: changed token denominator")
        lines.extend(
            [
                f"## {label}",
                "",
                f"[{source['source']}]({lang}/{lang}-eval.jsonl.receipt.json) · {inputs['emitted_sentences']:,} sentences · {inputs['emitted_tokens']:,} tokens · [scores]({lang}/gold.json) · [changes]({lang}/changes.json) · [precision]({path.relative_to(BASE) if lang != 'ar' else '../crisparabic/v2/precision.json'})",
                "",
                "| GGUF | MiB | POS | UAS | LAS | Entity F1 | Panel agreement | Changed vs F32 on UD | F16 projections |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for size, kind in itertools.product(("sm", "md", "lg"), THRESHOLDS):
            stem = f"{lang}_v2_{size}-{kind}"
            name = stem + ".gguf"
            names.add(name)
            trial = precision["trials"][stem][precision["published"][stem]]
            run = checked[name]
            metrics = scores[name]["total"]
            if not (
                run["sha256"] == trial["sha256"]
                and run["mismatch_rejected"]
                and run["cli_and_http"]
                and trial["minimum"] >= THRESHOLDS[kind]
                and trial["types"]["encoder.weight"] == kind.upper()
                and (kind != "f32" or trial["strict"])
                and metrics["tokens"] == inputs["emitted_tokens"]
                and metrics["sentences"] == inputs["emitted_sentences"]
            ):
                raise ValueError(f"{name} failed qualification")
            values = " | ".join(
                pct(metrics[k]) for k in ("pos", "uas", "las", "ner_f1")
            )
            changed = (
                "—" if kind == "f32" else f"{changes['changed'][name]['tokens']:,}"
            )
            keep = ", ".join(t.removesuffix(".weight") for t in trial["keep"]) or "—"
            lines.append(
                f"| {name} | {trial['bytes'] / 2**20:.2f} | {values} | {trial['exact_tokens']}/{precision['tokens']} | {changed} | {keep} |"
            )
        if set(scores) != names:
            raise ValueError(f"Incomplete evaluation for {lang}")
        if lang in ("grc", "la", "fa") and set(read(here / "held.json")) != names:
            raise ValueError(f"Incomplete domain checks for {lang}")
        expected.update(names)
        lines.append("")
    if set(checked) != expected:
        raise ValueError("Unexpected deployment matrix")
    return "\n".join(lines)


if __name__ == "__main__":
    (BASE / "README.md").write_text(generate(), encoding="utf-8")
