"""Cross-check explicit nominal and finite-verb descriptions in Tafsir Center verses."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

from augment_ar import plain
from paired_pos import compare
from report_refinement import check, digest, read
from sequence_pos import decode, native_logits
from train_pos import SPECIAL
from transfer_pos import overlaps

ALIGNED_SHA = "20a911c689d2b7379a087a22d34c37ac9fead988bd51858f124c83a1d3d0e9be"
HEAD = re.compile(r"\{[^{}]+\}:\s*([^،.:]+)")
NOMINAL = {"ADJ", "NOUN", "NUM", "PROPN"}
VERBAL = {"AUX", "VERB"}


def coarse_gold(description):
    fields = list(HEAD.finditer(description))
    if len(fields) != 1 or fields[0].start() != 0:
        return None
    head = "".join(
        c for c in unicodedata.normalize("NFC", fields[0][1].strip())
        if not unicodedata.category(c).startswith("M")
    )
    if head == "اسم":
        return "nominal"
    if re.fullmatch(r"فعل (?:ماض|مضارع|أمر) ل\S+", head):
        return "finite-verb"
    return None


def coarse_prediction(tag):
    if tag in NOMINAL:
        return "nominal"
    if tag in VERBAL:
        return "finite-verb"
    return "other"


def paired_by_surah(rows, gold, before, after, scope):
    groups = defaultdict(lambda: ([], [], []))
    for i, ((surah, _), y, old, new) in enumerate(zip(rows, gold, before, after, strict=True)):
        if i not in scope:
            continue
        dy, db, da = groups[surah]
        dy.extend(y)
        db.extend(old)
        da.extend(new)
    result = compare(*zip(*groups.values(), strict=True))
    result["scored_surahs"] = result.pop("scored_sentences")
    result["surah_percentile_95"] = result.pop("sentence_percentile_95")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("aligned", "fitted", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    model = Path("baseline/ar.gguf")
    source = Path("ar.soft.jsonl")
    fit = read(args.fitted)
    check(fit["language"] == "ar" and digest(model) == fit["baseline_sha256"], "unexpected Arabic Q8")
    check(digest(source) == fit["train_sha256"], "unexpected permitted labels")
    check(digest(args.aligned) == ALIGNED_SHA, "use the pinned Tafsir Center alignment")
    rows, gold = [], []
    with args.aligned.open(encoding="utf-8") as lines:
        for line in lines:
            entry = json.loads(line)
            forms = [w["form"] for w in entry["words"]]
            labels = [coarse_gold(w["morphology"]) for w in entry["words"]]
            check(bool(forms) and all(f.split() == [f] for f in forms), "invalid surface")
            rows.append((int(entry["ref"].split(".")[0]), forms))
            gold.append(labels)
    with source.open(encoding="utf-8") as lines:
        matches = overlaps((row[1] for row in rows), lines)
    full = set(range(len(rows)))
    clean = full - (matches["sentence"] | matches["phrase"])
    tags = fit["tags"]
    bias = np.asarray(fit["bias"])
    transition = np.asarray(fit["transition"])
    report = {
        "aligned_sha256": ALIGNED_SHA,
        "baseline_sha256": fit["baseline_sha256"],
        "train_sha256": fit["train_sha256"],
        "verses": len(rows),
        "surahs": len({row[0] for row in rows}),
        "coverage": dict(Counter(y or "unscored" for row in gold for y in row)),
        "training_overlap": {kind: len(indices) for kind, indices in matches.items()},
        "modes": {},
    }
    for mode in ("pointed", "without-vowels"):
        forms = [words if mode == "pointed" else [plain(w) for w in words] for _, words in rows]
        payload = "".join(" ".join(words) + "\n" for words in forms).encode()
        raw = native_logits(
            Path("build/eval-crisp-ar"), model, "ar", payload, list(map(len, forms)),
            len(tags) + len(SPECIAL),
        )
        before = [[coarse_prediction(tags[i]) for i in s.argmax(axis=1)] for s in raw]
        candidates = {}
        for arm in ("control", "sequence"):
            selected = fit[f"selected_{arm}"]
            after = [
                [coarse_prediction(tags[i]) for i in decode(
                    emissions, bias, transition, selected["bias"], selected["transition"],
                )]
                for emissions in raw
            ]
            candidates[arm] = {
                "all": paired_by_surah(rows, gold, before, after, full),
                "screened": paired_by_surah(rows, gold, before, after, clean),
            }
        print(mode, candidates["sequence"]["all"]["baseline_correct"],
              candidates["sequence"]["all"]["candidate_correct"], flush=True)
        report["modes"][mode] = candidates
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
