"""Measure whether permissive classical prose improves unpointed Tafsir POS."""

import argparse
import json
from pathlib import Path
import random

import gguf
import torch
from torch.nn import functional as F

from compact_gguf import model_from_gguf
from report_refinement import check, digest, read
from sequence_pos import ROOT
from tafsir_classical_source import MIN_SCORE, consensus, historical_rows
from tafsir_encoder_fit import modern_dev, observed, packed
from tafsir_grammar import (COARSE, GENERAL, GROUPS, PARENT, SEEDS, SOURCE, SPLITTER,
                            emit_mixed, load_verses, pins, precision_panel, q8_audit, views)
from tafsir_rare_forms import (OUT as PRIOR, STEPS, auxiliary_batches, benchmark, frequencies,
                               replay_pools, source_anchor, train, unseen)
from train_pos import Model, SPECIAL
from train_split import load
from transfer_pos import keys


PRIOR_REPORT = ROOT / "docs/validation/nlp/tafsir-rare-forms/fit.json"
PRIOR_SHA = "b99cdb25b82737c3598a14a46aa8f18502ad921ffed9262e73008690e3049d2e"
OUT = Path("tafsir-classical-replay")
SEAL = Path("ar.tafsir-classical-replay-fit.json")
CORPUS = Path("ar.tafsir-classical-corpus.json")


def prior_paths(expected):
    check(digest(PRIOR_REPORT) == PRIOR_SHA, "unexpected starting fit receipt")
    receipt = read(PRIOR_REPORT)
    check(receipt["inputs"] == expected, "starting fit has different source files")
    paths = {}
    for seed in SEEDS:
        folder = PRIOR / str(seed) / "rare"
        info = receipt["arms"][f"{seed}-rare"]
        check(digest(folder / "final.pt") == info["checkpoint"]
              and digest(folder / "ar-mixed.gguf") == info["export"]["model"],
              "starting checkpoint bytes changed")
        paths[seed] = folder
    return paths


def initial_model(folder, vocab, device):
    checkpoint = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    check(checkpoint["vocab"] == vocab, "starting vocabulary changed")
    model = Model(vocab)
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


def fit(aligned, archive, resume):
    device = "cuda"
    expected = pins(aligned)
    starting = prior_paths(expected)
    vocab, general = model_from_gguf(gguf.GGUFReader(GENERAL))
    general.to(device).eval()
    teachers = {seed: initial_model(folder, vocab, device) for seed, folder in starting.items()}
    expand = load(SPLITTER)
    tags = vocab["upos"][len(SPECIAL):]
    classes = torch.tensor([[tag in options for tag in tags] for options in GROUPS.values()],
                           dtype=torch.bool, device=device)
    weak = dict(vocab, upos=[*SPECIAL, *GROUPS])
    verses, held_dev, reserved, removed = load_verses(aligned)
    counts = frequencies(verses)
    classical, corpus = historical_rows(archive, verses, reserved)
    history, coverage, label_sha = consensus(classical, [general, *teachers.values()], counts,
                                             expand, weak, vocab, device)
    corpus.update(teacher_threshold=MIN_SCORE, label_sha256=label_sha, labels=coverage,
                  teachers={"general": digest(GENERAL), **{
                      str(seed): digest(folder / "final.pt") for seed, folder in starting.items()}},
                  training_scope="bare nominal and finite-verb agreement outside labelled Tafsir forms")
    CORPUS.write_text(json.dumps(corpus, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("classical consensus", coverage, flush=True)
    source = [batch for view in views(verses, weak, expand, device).values() for batch in view]
    dev = views(held_dev, weak, expand, device)
    dev.update({f"{name}-unseen": batch for name, batch in views(unseen(held_dev, counts), weak, expand, device).items()})
    dev["modern"] = packed(modern_dev(SOURCE, reserved), vocab, expand, device)
    precision = precision_panel(held_dev)
    replay_rows = []
    with SOURCE.open(encoding="utf-8") as lines:
        for line in lines:
            part, _, words, *_ = json.loads(line)
            if part == "train" and reserved.isdisjoint(keys(words)):
                replay_rows.append(line)
    report = {}
    for seed in SEEDS:
        rng = random.Random(seed + 300)
        chosen = [json.loads(line) for line in rng.sample(replay_rows, 8000)]
        replay = packed(((r[2], r[5]) for r in chosen), vocab, expand, device)
        with torch.no_grad():
            priors = [F.softmax(observed(general, x, y)[0] / 2, dim=-1) for x, y in replay]
        initial = teachers[seed]
        _, rare, _, _ = replay_pools(verses, counts, expand, weak, initial, classes, device)
        strata = {tag: [k for k in sorted(history) if k[0] == tag and k in rare] for tag in COARSE}
        check(all(strata.values()), "no matched classical and Tafsir strata")
        inventory = {f"{g}/{n}": dict(tafsir=len(rare[g, n]), classical=len(history[g, n]))
                     for buckets in strata.values() for g, n in buckets}
        anchor = source_anchor(initial, source, classes)
        schedule = [(rng.randrange(len(replay)), rng.randrange(len(source))) for _ in range(STEPS)]
        for arm, pool in (("tafsir", rare), ("classical", history)):
            folder = OUT / str(seed) / arm
            torch.manual_seed(seed + 300)
            metadata = dict(seed=seed, steps=STEPS, auxiliary_pool=inventory, torch=str(torch.__version__),
                            replay_batches=len(replay), quran_batches=len(source), alignment=expected[str(aligned)],
                            initial=digest(starting[seed] / "final.pt"), corpus_sha256=digest(CORPUS))
            if resume and (folder / "training.json").exists():
                result = read(folder / "training.json")
                check(all(result[name] == value for name, value in metadata.items())
                      and result["arm"] == arm and digest(folder / "final.pt") == result["checkpoint"],
                      "invalid saved checkpoint")
            else:
                auxiliary = auxiliary_batches(pool, strata, history, random.Random(seed + 301), weak, device)
                result = train(arm, initial, vocab, replay, priors, source, anchor, auxiliary,
                               schedule, dev, classes, metadata, output=OUT)
            report[f"{seed}-{arm}"] = dict(
                result, export=emit_mixed(folder, precision, extra_precision=("pos.char.weight",)),
            )
    receipt = dict(inputs=expected, prerequisite=PRIOR_SHA, corpus_sha256=digest(CORPUS),
                   training_verses=len(verses), development_verses=len(held_dev), removed=removed, arms=report)
    SEAL.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print("sealed", digest(SEAL), flush=True)


def score(aligned, expected_seal, archive):
    check(digest(SEAL) == expected_seal, "fit changed before evaluation")
    receipt = read(SEAL)
    expected = pins(aligned)
    starting = prior_paths(expected)
    check(receipt["inputs"] == expected and receipt["prerequisite"] == PRIOR_SHA
          and receipt["corpus_sha256"] == digest(CORPUS), "input changed")
    previous = read(PRIOR_REPORT.with_name("scores.json"))
    check(previous["seal"] == PRIOR_SHA, "wrong prerequisite evaluation")
    paths = {"general": GENERAL, "published": PARENT}
    refs = {}
    for seed, folder in starting.items():
        name = f"{seed}-prior"
        paths[name] = folder / "ar-mixed.gguf"
        refs[f"{seed}-classical"] = {"vs_prior": name, "vs_tafsir": f"{seed}-tafsir"}
    train_rows, dev, _, _ = load_verses(aligned)
    panels = precision_panel(dev)
    quantization = {}
    for name, value in receipt["arms"].items():
        folder = OUT / str(value["seed"]) / value["arm"]
        model = folder / "ar-mixed.gguf"
        check(digest(model) == value["export"]["model"]
              and digest(folder / "final.pt") == value["checkpoint"], "sealed checkpoint changed")
        paths[name] = model
        if value["arm"] == "classical":
            quantization[name] = q8_audit(folder, panels)
    report = dict(seal=expected_seal, quran={}, unseen={}, modern={}, raw={}, quantization=quantization)
    benchmark(aligned, train_rows, report, paths, refs, previous, "rare", archive)
    Path("ar.tafsir-classical-replay-scores.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aligned", type=Path)
    parser.add_argument("--audit-archive", required=True, type=Path)
    parser.add_argument("--evaluate-seal")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.evaluate_seal:
        score(args.aligned, args.evaluate_seal, args.audit_archive)
    else:
        fit(args.aligned, args.audit_archive, args.resume)


if __name__ == "__main__":
    main()
