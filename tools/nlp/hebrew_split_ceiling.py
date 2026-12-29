"""Measure the effect of supplying annotated splits to the frozen Hebrew POS tagger."""

from collections import Counter
import json
from pathlib import Path

import torch

from eval_v3 import predict
from hebrew_clitic_fit import expansion
from hebrew_clitic_prior import prepare
from hebrew_historical_transfer import original
from hebrew_specialist_ablation import replace_split
from hebrew_specialist_source import sentence
from paired_pos import compare
from prepare_ud import MANIFEST, blocks, read_pinned
from report_refinement import V3, check, digest, read

DOCS = V3.parent / "hebrew-clitics"
BINARY = Path("build/eval-crisp-ar")


def oracle_panels():
    source = read(Path("he.specialist-source.json"))["partitions"]
    panels = {
        label: prepare(Path(f"he.specialist-{part}.jsonl"), source[part])
        for label, part in (("ha-chinuch-dev", "dev"), ("rashi-maharil", "test"))
    }
    transfer = read(Path("he.transfer-source.json"))["panels"]["misc"]
    tested = prepare(Path("he.transfer-misc.jsonl"), transfer)
    originals = {row[0]: row for work, row, _ in original() if work == "MiscCollection"}
    misc = [originals[row[0]] for row in tested]
    check(
        all(
            expected == [r[0], r[1], r[4]]
            for expected, r in zip(tested, misc, strict=True)
        ),
        "MiscCollection annotation differs from the frozen audit",
    )
    panels["postrab-misc"] = misc

    manifest = read(MANIFEST)["iahlt-knesset"]
    text = read_pinned(Path("data"), manifest["splits"]["test"])[".conllu"]
    panels["modern-knesset"] = [
        row
        for i, rows in enumerate(blocks(text))
        if (row := sentence(rows, str(i))) is not None
    ]
    return panels


def overlap_representative(original_parts, index, corrected_parts):
    start = sum(map(len, original_parts[:index]))
    end = start + len(original_parts[index])
    overlaps, p = [], 0
    for part in corrected_parts:
        q = p + len(part)
        overlaps.append(max(0, min(q, end) - max(p, start)))
        p = q
    # Prefer the later component if it overlaps the old representative equally.
    return max(range(len(corrected_parts)), key=lambda i: (overlaps[i], i))


def make_views(word, predicted, known):
    parts, index = predicted
    if not known:
        return predicted, predicted, "unresolved-annotation"
    gold_parts, _, _, gold_index = known
    check("".join(gold_parts) == word, "nonliteral annotated split")
    if "".join(parts) != word:
        return predicted, (gold_parts, gold_index), "nonliteral-prediction"
    mapped = overlap_representative(parts, index, gold_parts)
    if parts != gold_parts:
        kind = "different-boundaries"
    elif index != gold_index:
        kind = "different-representative"
    else:
        kind = "exact-split-and-representative"
    return (gold_parts, mapped), (gold_parts, gold_index), kind


def payload(sentences):
    return "".join(" ".join(row) + "\n" for row in sentences).encode()


def predict_parts(groups, unsplit):
    sentences, indices = [], []
    for row in groups:
        components, heads = [], []
        for parts, index in row:
            heads.append(len(components) + index)
            components.extend(parts)
        check(len(components) <= 512, "expanded oracle input exceeds native limit")
        sentences.append(components)
        indices.append(heads)
    predictions = predict(BINARY, unsplit, "he", payload(sentences), sentences)[0]
    return [
        [tags[i] for i in heads]
        for tags, heads in zip(predictions, indices, strict=True)
    ]


def evaluate(rows, splitter, base, unsplit):
    words = [r[1] for r in rows]
    labels = [r[4] for r in rows]
    baseline = predict(BINARY, base, "he", payload(words), labels)[0]
    split = [splitter(row) for row in words]
    replay = predict_parts(split, unsplit)
    check(
        replay == baseline, "expanded-input predictions differ from the native splitter"
    )

    boundary, gold, kinds = [], [], []
    for r, predicted in zip(rows, split, strict=True):
        views = [
            make_views(w, p, k) for w, p, k in zip(r[1], predicted, r[5], strict=True)
        ]
        edges, parts, types = zip(*views, strict=True)
        boundary.append(edges)
        gold.append(parts)
        kinds.append(types)
    no_split = predict(BINARY, unsplit, "he", payload(words), labels)[0]
    variants = {
        "no-split": no_split,
        "annotated-boundaries": predict_parts(boundary, unsplit),
        "annotated-boundaries-and-representatives": predict_parts(gold, unsplit),
    }
    annotations = [
        [t if k else None for t, k in zip(r[4], r[5], strict=True)] for r in rows
    ]
    counts = {}
    for sentence, before, after, groups in zip(
        labels,
        baseline,
        variants["annotated-boundaries-and-representatives"],
        kinds,
        strict=True,
    ):
        for tag, old, new, kind in zip(sentence, before, after, groups, strict=True):
            if tag is None:
                continue
            c = counts.setdefault(kind, Counter())
            c.update(
                tokens=1,
                baseline_errors=int(tag != old),
                oracle_errors=int(tag != new),
                fixed=int(old != tag and new == tag),
                lost=int(old == tag and new != tag),
            )
    return dict(
        total={k: compare(labels, baseline, v) for k, v in variants.items()},
        annotated={k: compare(annotations, baseline, v) for k, v in variants.items()},
        by_split=counts,
    )


def main():
    torch.set_num_threads(2)
    base, split = Path("modern.gguf"), Path("he.split.pt")
    release = read(V3.parents[3] / "examples/wasm-nlp/models.json")["he"]
    reference = read(V3.parent / "distilled/distillation.json")["he"]
    check(digest(base) == release["sha256"], "wrong published general Hebrew model")
    check(digest(split) == reference["splitter"], "wrong reference splitter")
    unsplit = Path("modern-no-split.gguf")
    export = replace_split(base, None, unsplit)
    splitter = expansion(split)
    report = dict(
        base=release["sha256"],
        splitter=reference["splitter"],
        export=export,
        exact_native_split_replay=True,
        historical_transfer_source=digest(Path("he.transfer-source.json")),
        specialist_source=digest(Path("he.specialist-source.json")),
        panels={},
    )
    for name, rows in oracle_panels().items():
        result = evaluate(rows, splitter, base, unsplit)
        report["panels"][name] = result
        print(
            name,
            {k: v["candidate_correct"] for k, v in result["total"].items()},
            flush=True,
        )
    path = Path("he.split-ceiling.json")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
