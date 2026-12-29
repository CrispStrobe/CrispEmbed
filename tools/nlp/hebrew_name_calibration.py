"""Measure a proper-name logit offset chosen solely on Ruth."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

import gguf
import numpy as np

from eval_v3 import predict
from hebrew_biblical_source import SOURCE, exclusions
from hebrew_library_source import BOOKS, UNUSED, chapters
from hebrew_oov_check import retained
from paired_pos import compare
from report_refinement import check, digest, read
from transfer_pos import ROOT, keys


def panel(binary, model, rows, col, names, vocabulary):
    words = [r[col] for r in rows]
    labels = [r[3] for r in rows]
    payload = "".join(" ".join(sentence) + "\n" for sentence in words).encode()
    native = predict(binary, model, "he", payload, labels)[0]
    logits = subprocess.check_output([binary, model, "he", "--logits"], input=payload)
    z = np.fromstring(logits.decode(), sep=" ").reshape(-1, len(names))
    lengths = [len(row) for row in words]
    check(len(z) == sum(lengths), "invalid logits count")
    z[:, :4] = -np.inf
    expected = names[z.argmax(axis=1)].tolist()
    check(expected == [tag for line in native for tag in line], "logits disagree with native tags")
    flat = [w for sentence in words for w in sentence]
    seen = np.asarray([w in vocabulary for w in flat])
    gold = np.asarray([tag or "" for sentence in labels for tag in sentence])
    return z, seen, gold, labels, native, lengths


def calibrate(z, seen, names, seen_offset, novel_offset):
    scores = z.copy()
    scores[:, np.flatnonzero(names == "PROPN")[0]] += np.where(seen, seen_offset, novel_offset)
    return names[scores.argmax(axis=1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-only", action="store_true")
    args = parser.parse_args()
    baseline = Path("baseline/library.gguf")
    pin = read(ROOT / "examples/wasm-nlp/variants.json")["he-biblical-library"]
    check(digest(baseline) == pin["sha256"], "unexpected library release")
    names = np.asarray(gguf.GGUFReader(baseline).get_field("pos.upos").contents())
    binary = Path("build/eval-crisp-ar")
    source = read(Path("he.library-source.json"))
    partitions = {key: retained(Path(f"he.library-{key}.jsonl"), sha)
                  for key, sha in source["sha256"].items()}
    training = Counter(word for row in partitions["train"] for col in (1, 2) for word in row[col])
    dev = [panel(binary, baseline, partitions["dev"], col, names, training) for col in (1, 2)]
    offsets = (0, 0.25, 0.5, 1, 1.5, 2, 3, 4)
    results = []
    for seen in offsets:
        for novel in offsets:
            correct = sum(int(np.sum(calibrate(z, have, names, seen, novel) == gold))
                          for z, have, gold, *_ in dev)
            results.append((correct, seen, novel))
    hits, seen, novel = max(results, key=lambda x: (x[0], -x[1]-x[2], -x[1]))
    report = dict(released=pin["sha256"], grid=results, offsets=dict(seen=seen, novel=novel),
                  ruth_correct=hits, ruth_baseline=results[0][0], books={})
    print(report["offsets"], report["ruth_baseline"], hits, flush=True)
    if not args.development_only and (seen or novel):
        other = {k for forms in exclusions() for k in keys(forms)}
        other.update(k for rows in partitions.values() for row in rows for k in keys(row[1]))
        frozen = chapters(read(SOURCE), only_unused=True)
        for group, part in zip(sorted(UNUSED), ("judges", "malachi"), strict=True):
            partitions[part] = [row for name, rows in frozen.items() if int(name[:2]) == group
                                for row in rows if other.isdisjoint(keys(row[1]))]
        for part in (*BOOKS.values(), "judges", "malachi"):
            for col, style in ((1, "bare"), (2, "pointed")):
                z, have, gold, labels, native, lengths = panel(binary, baseline, partitions[part],
                                                               col, names, training)
                adjusted = calibrate(z, have, names, seen, novel).tolist()
                changed = np.split(adjusted, np.cumsum(lengths)[:-1])
                proper = [[t if t == "PROPN" else None for t in tags] for tags in labels]
                measure = compare(labels, native, changed)
                measure["proper"] = compare(proper, native, changed)
                report["books"][f"{part}-{style}"] = measure
                print(part, style, measure["baseline_correct"], measure["candidate_correct"],
                      measure["tokens"], flush=True)
    Path("hebrew-name-calibration.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
