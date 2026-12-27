"""Cross-check test counts and identify vocabulary, label and segmentation gaps."""

import argparse
from collections import Counter
import json
from pathlib import Path

from eval_spans import invoke
from paired_pos import compare
from pos_audit import inputs
from prepare_ud import MANIFEST
from report_context import baseline
from report_refinement import check, digest, read
from transfer_pos import SOURCES


def vocabularies(model):
    from gguf import GGUFReader

    reader = GGUFReader(str(model))

    def strings(key):
        field = reader.get_field(key)
        return [bytes(field.parts[i]).decode() for i in field.data]

    return set(strings("pos.upos")[4:]), set(strings("pos.word")[4:])


def score(rows, predictions, tags, vocab):
    counts = Counter()
    gold, predicted, hits = Counter(), Counter(), Counter()
    for (words, labels, _), guesses in zip(rows, predictions, strict=True):
        for word, (target, multi), guess in zip(words, labels, guesses, strict=True):
            if target is None:
                continue
            gold[target] += 1
            predicted[guess] += 1
            hits[target] += target == guess
            groups = ["all", "multi" if multi else "single"]
            if target != "PUNCT" and not multi:
                key = "".join(c.lower() for c in word)
                groups.append("known" if key in vocab else "unknown")
            for group in groups:
                counts[group] += 1
                counts[group + "_correct"] += target == guess
    missing = {tag: n for tag, n in gold.items() if tag not in tags}
    return dict(counts=counts, missing=missing, gold=gold, predicted=predicted, hits=hits)


def with_entity_hint(lines):
    baseline_tags, candidate = [], []
    for line in lines:
        original, revised = [], []
        for field in line.split():
            tag, _, entity, _ = field.split("/")
            check(entity in ("O", "PER", "LOC", "ORG"), "unexpected entity")
            original.append(tag)
            revised.append("PROPN" if entity != "O" and tag in ("X", "NOUN") else tag)
        baseline_tags.append(original)
        candidate.append(revised)
    return baseline_tags, candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    checks = read(Path("transfer.json"))
    sources = read(MANIFEST)
    report = {}
    for name, source in {**sources, **read(SOURCES)}.items():
        lang = source["language"]
        model = Path(f"baseline/{lang}.gguf")
        ref = baseline(lang)["paired"]
        check(digest(model) == ref["sha256"]["candidate"], "wrong release")
        rows = list(inputs(source, Path("data")))
        lines = invoke(args.binary, model, lang, [" ".join(row[0]) for row in rows])
        pred, revised = with_entity_hint(lines)
        result = score(rows, pred, *vocabularies(model))
        gold = [[tag for tag, _ in row[1]] for row in rows]
        result["entity_hint"] = compare(gold, pred, revised)
        check(result["entity_hint"]["baseline_correct"] == result["counts"]["all_correct"],
              "paired count mismatch")
        if name in sources:
            count, correct = ref["tokens"], ref["candidate_correct"]
        else:
            check(checks[name]["test"] == source["splits"]["test"] and
                  checks[name]["model"] == digest(model), "unexpected cross-check")
            count, correct = (checks[name]["all"][k] for k in ("tokens", "correct"))
        c = result["counts"]
        check((c["all"], c["all_correct"]) == (count, correct), f"score drift on {name}")
        print(name, count, correct, result["missing"], flush=True)
        report[name] = result
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
