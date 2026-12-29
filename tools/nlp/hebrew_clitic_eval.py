"""Measure word POS, literal morpheme boundaries and joint morpheme POS."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

from eval_spans import parse_spans, ratio
from eval_v3 import predict
from report_refinement import check, digest, read

BINARY = Path("build/eval-crisp-ar")
BOOKS = ("dev", "esther", "jonah", "song", "amos", "nehemiah", "judges", "malachi")


def report(counts):
    return dict(
        counts,
        word_accuracy=ratio(counts["word_correct"], counts["word_total"]),
        exact_split_accuracy=ratio(counts["exact"], counts["aligned"]),
        split_precision=ratio(counts["cut_correct"], counts["cut_predicted"]),
        split_recall=ratio(counts["cut_correct"], counts["cut_gold"]),
        split_f1=ratio(
            2 * counts["cut_correct"], counts["cut_predicted"] + counts["cut_gold"]
        ),
        component_pos_f1=ratio(
            2 * counts["component_correct"],
            counts["component_predicted"] + counts["component_gold"],
        ),
    )


def compare(rows, model, style):
    offset = int(style == "pointed")
    sentences = [" ".join(row[1 + offset]) for row in rows]
    payload = ("\n".join(sentences) + "\n").encode()
    full_tags = [row[4] for row in rows]
    predictions, _ = predict(BINARY, model, "he", payload, full_tags)
    raw = (
        subprocess.check_output(
            [BINARY, model, "he", "--component-spans"], input=payload
        )
        .decode()
        .splitlines()
    )
    counts = Counter()
    for row, sentence, guess, line in zip(
        rows, sentences, predictions, raw, strict=True
    ):
        spans = iter(sorted(parse_spans(line, sentence)))
        current = next(spans, None)
        start = 0
        for word, tag, predicted, components in zip(
            row[1 + offset], row[4], guess, row[5], strict=True
        ):
            end = start + len(word.encode())
            native = set()
            while current and current[0] < end:
                check(
                    start <= current[0] < current[1] <= end,
                    "component crosses written word",
                )
                native.add(current)
                current = next(spans, None)
            covered = start
            for a, b, _ in sorted(native):
                check(a == covered, "native spans skipped part of a word")
                covered = b
            check(covered == end, "native spans skipped the end of a word")
            if tag:
                counts["word_correct"] += predicted == tag
                counts["word_total"] += 1
            if components:
                forms = components[offset]
                check("".join(forms) == word, "nonliteral gold")
                gold = set()
                left = start
                for form, label in zip(forms, components[2], strict=True):
                    right = left + len(form.encode())
                    gold.add((left, right, label))
                    left = right
                gold_cuts = {b for _, b, _ in gold if b < end}
                native_cuts = {b for _, b, _ in native if b < end}
                counts["aligned"] += 1
                counts["exact"] += gold_cuts == native_cuts
                counts["cut_gold"] += len(gold_cuts)
                counts["cut_predicted"] += len(native_cuts)
                counts["cut_correct"] += len(gold_cuts & native_cuts)
                if all(components[2]):
                    counts["component_gold"] += len(gold)
                    counts["component_predicted"] += len(native)
                    counts["component_correct"] += len(gold & native)
            start = end + 1
        check(current is None, "native spans extended past the verse")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dev-only", action="store_true")
    args = parser.parse_args()
    source = read(Path("he.clitics-source.json"))
    books = ("dev",) if args.dev_only else BOOKS
    panels = {}
    decoded = {}
    for book in books:
        path = Path(f"he.clitics-{book}.jsonl")
        check(
            digest(path) == source["partitions"][book]["sha256"], f"{book}: wrong input"
        )
        decoded[book] = [json.loads(line) for line in path.read_text().splitlines()]
    for style in ("pointed", "bare"):
        counts = {}
        for book in books:
            counts[book] = compare(decoded[book], args.model, style)
            panels[f"{book}-{style}"] = report(counts[book])
        for name, members in (("heldout", BOOKS[1:6]), ("screened", BOOKS[6:])):
            if not args.dev_only:
                panels[f"{name}-{style}"] = report(
                    sum((counts[book] for book in members), Counter())
                )
    for name, score in panels.items():
        print(
            name,
            *(
                round(score[k] * 100, 2) if score[k] is not None else None
                for k in ("word_accuracy", "split_f1", "component_pos_f1")
            ),
        )
    args.output.write_text(
        json.dumps(
            dict(model=str(args.model), sha256=digest(args.model), panels=panels),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
