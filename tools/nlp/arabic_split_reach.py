"""Audit Arabic splitter rule coverage and calibrate compatible-rule decoding."""

import argparse
from bisect import bisect_right
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import re
import subprocess

import gguf

import arabic_literal_selection as literal
import arabic_paired_pos as paired
import arabic_span_budget as span_budget
from eval_spans import dataset
from prepare_ud import MANIFEST, read_pinned
from report_refinement import V3, check, digest, read
from train_split import apply, edit
from transfer_pos import SOURCES, summarize

ROOT = Path("ar-split-reach")
FIT = ROOT / "fit.json"
SCORES = ROOT / "scores.json"
PRIOR = V3.parent / "arabic-span-budget"
MODELS = ("released", "distilled")


def inventory(path):
    reader = gguf.GGUFReader(path)
    return tuple(tuple(value.split("\t")) for value in reader.fields["split.rules"].contents())


def rule_spans(inventory_rows):
    rules = [(*columns[:4], int(columns[4])) for columns in inventory_rows]

    @lru_cache(maxsize=16384)
    def candidates(form):
        width = len(form.encode())
        spans = {(0, width)}
        if len(form) <= 64 and width <= 256:
            for rule in rules:
                parts, _ = apply(form, rule)
                if len(parts) > 1 and "".join(parts) == form:
                    spans.update(literal.wiki.component_offsets(0, [(part, None) for part in parts]))
        return spans

    return candidates


def replay_extensions(parent):
    existing = {rule[:4] for rule in parent}
    support = Counter()
    with literal.native.TRAINING.open(encoding="utf-8") as membership:
        for record in membership:
            split, _, words, groups, reps, *_ = json.loads(record)
            if split != "train":
                continue
            for form, parts, index in zip(words, groups, reps, strict=True):
                if parts and len(parts) > 1 and "".join(parts) == form:
                    rule = edit(form, tuple(parts), index)
                    if rule is not None and rule[:4] not in existing:
                        support[rule[:4]] += 1
    ranked = sorted((rule for rule, count in support.items() if count >= 2),
                    key=lambda rule: (-support[rule], rule))
    added = ranked[:64]
    return [(*rule, 0) for rule in added], dict(available=len(ranked), selected=len(added),
                                               training_instances=sum(support[rule] for rule in added))


def compatible(path, texts, raw):
    flag = "--compatible-component-trace" if raw else "--compatible-supplied-component-trace"
    output = subprocess.run([literal.native.BINARY, path, "ar", flag], input="\n".join(texts) + "\n",
                            encoding="utf-8", capture_output=True, check=True)
    return [paired.parse_trace(line, text) for line, text in zip(output.stdout.split("\n")[:-1], texts, strict=True)]


def pins(paths):
    return dict(paired.pins(paths), coverage_scorer=digest(Path(__file__)), previous_scores=digest(PRIOR / "scores.json"),
                previous_fit=digest(PRIOR / "fit.json"), router=digest(Path(span_budget.__file__)))


def fit(paths):
    per_fold = {}
    for fold, (examples, overlap) in literal.partitions().items():
        texts = [" ".join(row.forms) for row, _ in examples]
        traces, _ = paired.paired(paths, texts, False)
        released, distilled = zip(*traces, strict=True)
        arms = dict(released=released, distilled=distilled)
        arms.update({f"{name}_compatible": compatible(paths[name], texts, False) for name in MODELS})
        per_fold[fold] = dict(scores={name: literal.calibration_counts(examples, texts, guess)
                                    for name, guess in arms.items()}, overlap=overlap)
    deltas = {key: [
        [d["scores"][key][metric] - d["scores"]["released"][metric] for metric in ("pos_correct", "boundary_correct")]
        for d in per_fold.values()] for key in ("released_compatible", "distilled_compatible")}
    eligible = [arm for arm, gains in deltas.items()
                if all(pos >= 0 and split >= 0 for pos, split in gains) and any(split > 0 for _, split in gains)]
    selected = max(eligible, key=lambda arm: (sum(split for _, split in deltas[arm]),
                                               sum(pos for pos, _ in deltas[arm])), default=None)
    receipt = dict(pins=pins(paths), deltas=deltas, calibration=per_fold, selected=selected)
    FIT.write_text(json.dumps(receipt, indent=2) + "\n")
    print("sealed", digest(FIT), "selected", selected, "calibration", deltas, flush=True)


def coverage(rows, groups, traces, candidates, omitted):
    counts, unreachable_shapes = Counter(), Counter()
    for i, (row, group, trace) in enumerate(zip(rows, groups, traces, strict=True)):
        if i in omitted:
            continue
        encoded = row.text.encode()
        surfaces = list(trace)
        starts = [a for a, _ in surfaces]
        proposed = set()
        for (start, end), item in trace.items():
            form = encoded[start:end].decode()
            parts = item.components if item.literal else [(form, item.tag)]
            spans = literal.wiki.component_offsets(0, parts)
            check(spans.keys() <= candidates(form), "native literal output is outside the GGUF rule inventory")
            proposed.update((start + a, start + b) for a, b in spans)
        for (start, _), target in zip(row.spans, group, strict=True):
            for a, b in literal.wiki.component_offsets(start, target):
                counts["gold"] += 1
                if (a, b) in proposed:
                    counts["emitted"] += 1
                    continue
                ix = bisect_right(starts, a) - 1
                if ix < 0 or b > surfaces[ix][1]:
                    counts["cannot_fit_one_native_surface"] += 1
                    continue
                parent_start, parent_end = surfaces[ix]
                form = encoded[parent_start:parent_end].decode()
                if (a - parent_start, b - parent_start) in candidates(form):
                    counts["reachable_by_rule_but_absent"] += 1
                else:
                    counts["requires_new_literal_rule"] += 1
                    unreachable_shapes["prefix" if a == parent_start else "suffix" if b == parent_end else "inside"] += 1
    counts["maximum_individually_reachable"] = counts["emitted"] + counts["reachable_by_rule_but_absent"]
    check(counts["gold"] == counts["maximum_individually_reachable"] + counts["cannot_fit_one_native_surface"]
          + counts["requires_new_literal_rule"], "incomplete span coverage")
    return dict(counts=counts, unreachable_shapes=unreachable_shapes)


def traces(paths, texts, raw):
    pair, _ = paired.paired(paths, texts, raw)
    base, distilled = zip(*pair, strict=True)
    result = dict(released=base, distilled=distilled)
    for name in MODELS:
        arm = compatible(paths[name], texts, raw)
        check(all(a.keys() == b.keys() for a, b in zip(result[name], arm, strict=True)),
              f"{name}: compatibility check changed native surface boundaries")
        result[f"{name}_compatible"] = arm
    return result


def same(left, right):
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def bank(paths, source, name, candidates, extended, prior):
    conllu = read_pinned(Path("data"), source["splits"]["test"])[".conllu"]
    rows, _ = dataset(conllu)
    groups = literal.ud_groups(conllu, rows)
    omitted, overlap = literal.native.screen(rows, {"train", "dev"})
    supplied = traces(paths, [" ".join(row.forms) for row in rows], False)
    scores = {scope: {arm: summarize(rows, [[item.tag for item in row.values()] for row in trace], skip)
                      for arm, trace in supplied.items()}
              for scope, skip in (("all", ()), ("screened", omitted))}
    for scope in scores:
        check(same(scores[scope]["released"], prior["supplied"][scope]), "archived written POS changed")
    ids, aligned, refs = zip(*[(i, row, group) for i, (row, group) in enumerate(zip(rows, groups, strict=True))
                               if row.spans is not None], strict=True)
    raw = traces(paths, [row.text for row in aligned], True)
    rule = read(PRIOR / "fit.json")["selected"]
    raw["routed"] = span_budget.routed(list(zip(raw["released"], raw["distilled"], strict=True)),
                                      [row.text for row in aligned], rule)

    screened = {i for i, original in enumerate(ids) if original in omitted}
    scopes = dict(raw=(), raw_screened=screened)
    if name == "ar_pud":
        registers = re.findall(r"^# sent_id = ([nw])[0-9]+$", conllu, re.MULTILINE)
        check(len(registers) == len(rows) and Counter(registers) == {"n": 500, "w": 500}, "PUD register IDs changed")
        for register, prefix in (("news_screened", "n"), ("wiki_screened", "w")):
            scopes[register] = screened | {i for i, original in enumerate(ids) if registers[original] != prefix}
    result = {}
    for scope, skip in scopes.items():
        metrics = {arm: literal.raw_ud(aligned, refs, predictions, skip) for arm, predictions in raw.items()}
        for arm in ("released", "distilled", "routed"):
            check(metrics[arm] == prior["panels"][scope][arm]["measured"], f"{name}/{scope}: archived raw scores changed")
        ceiling = coverage(aligned, refs, raw["routed"], candidates, skip)
        check(ceiling["counts"]["gold"] == metrics["routed"]["piece"]["gold"]
              and ceiling["counts"]["emitted"] == metrics["routed"]["piece"]["boundaries"],
              "coverage does not reconcile with the archived span scorer")
        expanded = coverage(aligned, refs, raw["routed"], extended, skip)
        gained = expanded["counts"]["maximum_individually_reachable"] - ceiling["counts"]["maximum_individually_reachable"]
        check(0 <= gained <= ceiling["counts"]["requires_new_literal_rule"], "invalid rule extension coverage")
        result[scope] = dict(coverage=ceiling, extended_coverage=expanded, additional_reachable=gained, scores=metrics)
    print(name, "coverage", result["raw"]["coverage"], "compatible F1",
          {arm: result["raw"]["scores"][arm]["piece"]["joint_f1"] for arm in raw}, flush=True)
    return dict(overlap=overlap, supplied=scores, raw=result)


def evaluate(paths, seal):
    check(digest(FIT) == seal and read(FIT)["pins"] == pins(paths), "split fit, scorer or model changed")
    rules = inventory(paths["released"])
    check(len(rules) > 0 and rules == inventory(paths["distilled"]), "the rule inventories differ")
    candidates = rule_spans(rules)
    added, extra = replay_extensions(rules)
    extended = rule_spans([*rules, *added])
    sources, prior = read(MANIFEST) | read(SOURCES), read(PRIOR / "scores.json")
    treebanks = {name: bank(paths, sources[name], name, candidates, extended, prior["treebanks"][name])
                 for name in ("padt", "ar_pud")}
    SCORES.write_text(json.dumps(dict(seal=seal, rules=len(rules), extension=extra, selected=read(FIT)["selected"],
                                      treebanks=treebanks), indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-seal")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    paths = paired.models()
    if args.evaluate_seal:
        evaluate(paths, args.evaluate_seal)
    else:
        fit(paths)


if __name__ == "__main__":
    main()
