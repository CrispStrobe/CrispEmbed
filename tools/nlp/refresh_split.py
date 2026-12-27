"""Refit the production splitter on permitted rows. Keep POS weights frozen."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from context_pos import load_parent
from refine_pos import digest, projected
from train_pos import batches
from train_split import load


def project_file(source, target):
    counts = Counter()
    with source.open(encoding="utf-8") as src, target.open("w", encoding="utf-8") as out:
        for line in src:
            row = json.loads(line)
            if row[0] == "test":
                continue
            if row[0] not in ("train", "dev") or len(row) < 6:
                raise ValueError("unexpected training row")
            print(json.dumps(row[:6], ensure_ascii=False), file=out)
            counts[row[0]] += len(row[2])
    if not counts["train"] or not counts["dev"]:
        raise ValueError("both permitted partitions are required")
    return counts


@torch.inference_mode()
def score(model, vocab, dev, split):
    expand = load(split)
    rows = [projected(forms, tags, expand) for forms, tags in dev]
    rows.sort(key=lambda row: -len(row[0]))
    hits = total = invalid = 0
    model.eval()
    for inputs, y in batches(rows, vocab, "cuda"):
        logits = model(*inputs)
        pred = logits[..., 4:].argmax(-1) + 4
        hits += int((pred == y).sum())
        total += int((y >= 0).sum())
        invalid += int(((logits.argmax(-1) < 4) & (y >= 0)).sum())
    return dict(correct=hits, total=total, masked_specials=invalid)


def choose(scores):
    if not scores or not scores[0]["total"] or len({s["total"] for s in scores}) != 1:
        raise ValueError("incomparable development splits")
    return max(range(len(scores)), key=lambda i: scores[i]["correct"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=["ar", "fa", "he"])
    parser.add_argument("--reuse", action="store_true", help="reuse both locally trained splitters")
    args = parser.parse_args()
    lang = args.language
    torch.set_num_threads(1)
    source, old, base, state, model = load_parent(lang)
    data = Path(f"{lang}.refresh.jsonl")
    counts = project_file(source, data)
    data_hash = digest(data)
    dev = []
    with data.open(encoding="utf-8") as f:
        for line in f:
            part, _, forms, _, _, tags = json.loads(line)
            if part == "dev":
                dev.append((forms, tags))
    splits = [old, Path(f"{lang}.refresh.pt"), Path(f"{lang}.affix.pt")]
    scores = []
    for i, path in enumerate(splits):
        if i and not args.reuse:
            cmd = [sys.executable, str(Path(__file__).with_name("train_split.py")), str(data), str(path)]
            subprocess.run(cmd + (["--affix"] if i == 2 else []), check=True)
        weights = torch.load(path, map_location="cpu", weights_only=True)
        if i:
            split_report = json.loads(path.with_suffix(".json").read_text())
            if (split_report["data_sha256"] != data_hash or
                    any(split_report[k] != weights[k] for k in ("dev", "margin", "epoch"))):
                raise ValueError("splitter training report mismatch")
        result = score(model, state["vocab"], dev, path)
        scores.append(dict(result, sha256=digest(path), name=path.name, split_dev=weights["dev"],
                           margin=weights["margin"], epoch=weights["epoch"]))
        print(lang, path, result, flush=True)
    selected = choose(scores)
    out = Path("context", lang)
    out.mkdir(parents=True)
    record = dict(language=lang, input=digest(source), parent=digest(base),
                  projected=data_hash, counts=counts, selected=selected, candidates=scores,
                  dev=[x["correct"] for x in scores], total=scores[0]["total"],
                  splitter=digest(splits[selected]), weights=digest(base))
    shutil.copyfile(splits[selected], out / "split.pt")
    if selected:
        shutil.copyfile(base, out / "best.pt")
    (out / "dev.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
