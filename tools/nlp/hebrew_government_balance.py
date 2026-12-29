"""Fit class-weighted Hebrew POS projections with the original document split."""

import argparse
import json
from pathlib import Path

import torch

from hebrew_clitic_fit import expansion
from hebrew_clitic_prior import prepare
from hebrew_government_fit import cache, fit, government_partitions, knesset_dev
from hebrew_historical_source import exclusions, fingerprints
from hebrew_historical_transfer import original
from hebrew_expanded_source import write_partition
from report_refinement import V3, check, digest, read
from train_pos import Model

DOCS = V3.parent / "hebrew-government"


def reserve_fresh(original_path, fresh_path):
    original_source = read(original_path.with_suffix(".json"))
    fresh_source = read(fresh_path.with_suffix(".json"))
    manifest = read(DOCS / "sources.json")
    check(
        original_source["complete_snapshot"]
        and fresh_source["complete_snapshot"]
        and digest(original_path) == original_source["output_sha256"]
        and digest(fresh_path) == fresh_source["output_sha256"]
        and original_source["annotation_page_sha256"]
        == fresh_source["annotation_page_sha256"]
        and original_source["metadata_sha256"] == fresh_source["metadata_sha256"]
        and set(fresh_source["reserved_sources"])
        == set(manifest["reservation_sources"]),
        "the reservation must come from separate publishers in the same pinned snapshot",
    )
    prior = [json.loads(line) for line in original_path.read_text().splitlines()]
    fresh = [json.loads(line) for line in fresh_path.read_text().splitlines()]
    doc = lambda r: r[0].partition(".")[0]
    past_docs = {doc(r) for r in prior}
    fresh_docs = {doc(r) for r in fresh}
    check(
        past_docs.isdisjoint(fresh_docs),
        "documents overlap the original source selection",
    )

    forbidden = {key for forms in exclusions() for key in fingerprints(forms)}
    for _, _, keys in original():
        forbidden.update(keys)
    for row in prior:
        forbidden.update(fingerprints(row[1]))

    retained, seen = [], set()
    for row in fresh:
        keys = tuple(fingerprints(row[1]))
        if keys and keys[0] not in seen and forbidden.isdisjoint(keys):
            retained.append(row)
            seen.add(keys[0])
    check(len(retained) >= 80, "too few disjoint evaluation sentences")
    path = Path("he.government-fresh-test.jsonl")
    report = dict(
        projection=fresh_source["output_sha256"],
        previous_projection=original_source["output_sha256"],
        sources=fresh_source["reserved_sources"],
        candidate_documents=len(fresh_docs),
        candidate_sentences=len(fresh),
        documents=len({doc(r) for r in retained}),
        sentences=len(retained),
        tags=sum(sum(t is not None for t in r[4]) for r in retained),
        sha256=write_partition(path, retained),
    )
    Path("he.government-reservation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    print("reservation", report, flush=True)


def weighting(data, labels):
    features, tags, weights = data
    counts = torch.bincount(tags - 4, weights=weights, minlength=len(labels))
    factors = counts.clamp_min(1).rsqrt()
    factors = (factors / ((factors * counts).sum() / counts.sum())).clamp(0.55, 2.50)
    return (features, tags, weights * factors[tags - 4]), dict(
        zip(labels, factors.tolist(), strict=True)
    )


def macro_scorer(dev, classes):
    labels = dev[1] - 4
    selected = torch.bincount(labels, minlength=classes) >= 30
    check(selected.sum().item() >= 5, "too few government development classes")

    @torch.no_grad()
    def score(head, data):
        features, tags, _ = data
        gold = tags - 4
        predicted = head(features)[:, 4:].argmax(-1)
        correct = gold == predicted
        tp = torch.bincount(gold[correct], minlength=classes)
        total = torch.bincount(gold, minlength=classes)
        guessed = torch.bincount(predicted, minlength=classes)
        f1 = (2 * tp / (total + guessed).clamp_min(1))[selected].mean().item()
        return dict(correct=int(correct.sum()), total=len(gold), macro_f1=f1)

    return score, selected.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(291247)
    path = Path("he.government.jsonl")
    folds, source = government_partitions(path)
    earlier = read(DOCS / "validation.json")
    check(
        source["partitions"] == earlier["partitions"]["partitions"],
        "original government split changed",
    )
    reserve_fresh(path, Path("he.government-fresh.jsonl"))

    original_inputs = read(V3.parent / "distilled/distillation.json")["he"]
    parent, split = Path("he.soft.pt"), Path("he.split.pt")
    check(
        digest(parent) == original_inputs["weights"]
        and digest(split) == original_inputs["splitter"],
        "unexpected general Hebrew training inputs",
    )
    header = torch.load(parent, map_location="cpu", weights_only=True)
    vocabulary, initial = header["vocab"], header["model"]
    model = Model(vocabulary).to(args.device)
    model.load_state_dict(initial)
    model.eval().requires_grad_(False)
    expand = expansion(split)
    replay_source = read(Path("he.specialist-source.json"))["partitions"]["modern"]
    replay = prepare(Path("he.specialist-modern.jsonl"), replay_source)
    library = cache(model, replay, vocabulary, expand, True)
    labelled = cache(model, folds["train"], vocabulary, expand, True)
    dev = {
        label: cache(model, rows, vocabulary, expand, False)
        for label, rows in (("government", folds["dev"]), ("modern", knesset_dev()))
    }
    model.cpu()
    labels = vocabulary["upos"][4:]
    balanced, factors = weighting(labelled, labels)
    scorer, included = macro_scorer(dev["government"], len(labels))
    selected = [label for label, keep in zip(labels, included, strict=True) if keep]
    provenance = dict(
        parent=original_inputs["weights"],
        splitter=original_inputs["splitter"],
        government=source["partitions"]["train"]["sha256"],
        government_dev=source["partitions"]["dev"]["sha256"],
        modern=replay_source["sha256"],
        dev_macro_tags=selected,
        feature_device=args.device,
    )
    for name, targets, weights in (
        ("unweighted-macro", labelled, None),
        ("balanced", balanced, factors),
    ):
        fit(
            name,
            model,
            initial,
            vocabulary,
            library,
            targets,
            dev,
            {**provenance, "government_class_weights": weights},
            government_score=scorer,
            criterion="macro_f1",
        )


if __name__ == "__main__":
    main()
