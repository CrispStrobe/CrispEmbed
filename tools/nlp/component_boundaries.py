"""Score native raw spans with or without literal clitic splits, using the same texts."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

from eval_spans import dataset, parse_spans, ratio
from prepare_ud import MANIFEST, read_pinned
from report_context import baseline
from report_refinement import check, digest, read
from transfer_pos import SOURCES


def measurements(counts):
    n, m = counts["gold"], counts["predicted"]
    return dict(counts, boundary_f1=ratio(2 * counts["boundaries"], n + m),
                joint_f1=ratio(2 * counts["correct"], n + m))


def score(gold, masked, pred):
    scored = {(a, b, t) for a, b, t in pred if not any(x <= a < b <= y for x, y in masked)}
    boundary = {(a, b) for a, b, _ in gold} & {(a, b) for a, b, _ in scored}
    return Counter(gold=len(gold), predicted=len(scored), correct=len(gold & scored),
                   boundaries=len(boundary), ignored=len(pred) - len(scored))


def evaluate(binary, lang, model, sentences):
    aligned = [s for s in sentences if s.spans is not None]
    payload = "".join(s.text + "\n" for s in aligned).encode()
    report = dict(sentences=len(aligned))
    for mode in ("spans", "component-spans"):
        process = subprocess.run([binary, model, lang, "--" + mode], input=payload,
                                 stdout=subprocess.PIPE, check=True)
        counts = Counter()
        for row, line in zip(aligned, process.stdout.decode().splitlines(), strict=True):
            pred = parse_spans(line, row.text)
            gold, masked = set(), []
            for (start, end), tag in zip(row.spans, row.tags, strict=True):
                if tag is None:
                    masked.append((start, end))
                else:
                    gold.add((start, end, tag))
            counts.update(score(gold, masked, pred))
        report[mode] = measurements(counts)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    primary, extra = read(MANIFEST), read(SOURCES)
    transfer = read(Path("transfer.json"))
    results = {}
    for name in ("ar_pud", "padt", "he_htb", "iahlt-knesset", "fa_seraji", "perdt"):
        source = (primary if name in primary else extra)[name]
        lang = source["language"]
        model = Path(f"baseline/{lang}.gguf")
        release = baseline(lang)
        check(digest(model) == release["paired"]["sha256"]["candidate"], "wrong model")
        pins = source["splits"]["test"]
        rows, _ = dataset(read_pinned(Path("data"), pins)[".conllu"])
        report = evaluate(args.binary, lang, model, rows)
        ref = release["span_pos"] if name in primary else transfer[name]["full_upos"]["span_pos"]
        for field in ("correct", "predicted", "gold"):
            check(report["spans"][field] == ref[field], f"{name} changed default {field}")
        results[name] = dict(report, model=digest(model), test=pins)
        print(name, report["spans"]["joint_f1"], report["component-spans"]["joint_f1"], flush=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
