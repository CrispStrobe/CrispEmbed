"""Calibrate Arabic split routing and attribute remaining raw span misses."""

import argparse
from collections import Counter
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import re

import arabic_literal_selection as literal
import arabic_paired_pos as paired
from eval_spans import Sentence, align, dataset
from prepare_ud import MANIFEST, read_pinned
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES, summarize

ROOT = Path("ar-span-budget")
FIT = ROOT / "fit.json"
SCORES = ROOT / "scores.json"
PRIOR = V3.parent / "arabic-paired-pos" / "scores.json"
RULES = [dict(direction=direction, agree=agree, affixes=affixes)
         for direction, agree, affixes in product(("any", "add", "remove"), (False, True), (False, True))]


def choose(form, base, distilled, rule):
    if rule is None:
        return base
    before, after = literal.expanded(form, base), literal.expanded(form, distilled)
    if before == after or (rule["agree"] and base.tag != distilled.tag):
        return base
    if rule["direction"] == "add" and len(after) <= len(before):
        return base
    if rule["direction"] == "remove" and len(after) >= len(before):
        return base
    if rule["affixes"] and (
        not distilled.literal or any(tag not in paired.FUNCTION for i, (_, tag) in enumerate(distilled.components)
                                     if i != distilled.representative)
    ):
        return base
    parts = distilled.components.copy()
    host = distilled.representative
    parts[host] = (parts[host][0], base.tag)
    return replace(distilled, tag=base.tag, components=parts)


def routed(pairs, texts, rule):
    traces = []
    for (base, distilled), text in zip(pairs, texts, strict=True):
        encoded = text.encode("utf-8")
        traces.append({span: choose(encoded[span[0]:span[1]].decode("utf-8"), value, distilled[span], rule)
                       for span, value in base.items()})
    return traces


def calibration(examples, texts, predictions):
    result = Counter()
    for (row, splits), text, spans in zip(examples, texts, predictions, strict=True):
        check(align(text, row.forms) == list(spans), "invalid supplied surface alignment")
        for form, gold, predicted in zip(row.forms, splits, spans.values(), strict=True):
            if gold:
                result["eligible"] += 1
                result["whole_correct"] += literal.expanded(form, predicted) == gold
                if len(gold) > 1:
                    result["split_gold"] += 1
                    result["split_correct"] += literal.expanded(form, predicted) == gold
    return dict(result)


def pins(paths):
    return dict(paired.pins(paths), span_scorer=digest(Path(__file__)), previous_scores=digest(PRIOR))


def fit(paths):
    receipts = {}
    for fold, (examples, overlap) in literal.partitions().items():
        texts = [" ".join(row.forms) for row, _ in examples]
        traces, _ = paired.paired(paths, texts, False)
        base = calibration(examples, texts, [first for first, _ in traces])
        candidates = [calibration(examples, texts, routed(traces, texts, rule)) for rule in RULES]
        distilled = calibration(examples, texts, [second for _, second in traces])
        receipts[fold] = dict(base=base, distilled=distilled, candidates=candidates, overlap=overlap)
    gains = [tuple(row["candidates"][index]["whole_correct"] - row["base"]["whole_correct"]
                   for row in receipts.values()) for index in range(len(RULES))]
    supported = [i for i, fold in enumerate(gains) if min(fold) >= 0 and sum(fold) > 0]
    best = max(supported, key=lambda i: (sum(gains[i]), min(gains[i]), -i), default=None)
    receipt = dict(pins=pins(paths), candidates=RULES, calibration=receipts,
                   deltas=gains, selected=RULES[best] if best is not None else None)
    FIT.write_text(json.dumps(receipt, indent=2) + "\n")
    print("sealed", digest(FIT), receipt["selected"], flush=True)


def parts_for(encoded, span, item):
    if item is None:
        return {}
    begin, end = span
    parts = item.components if item.literal else [(encoded[begin:end].decode(), item.tag)]
    return literal.wiki.component_offsets(begin, parts)


def error_budget(rows, groups, predictions, omitted):
    written, components, confusions = Counter(), Counter(), Counter()
    for i, (row, gold_groups, prediction) in enumerate(zip(rows, groups, predictions, strict=True)):
        if i in omitted:
            continue
        encoded = row.text.encode()
        for span, gold, gold_parts in zip(row.spans, row.tags, gold_groups, strict=True):
            pred = prediction.get(span)
            if gold is not None:
                written["gold"] += 1
                if pred is None:
                    written["missing_surface"] += 1
                elif pred.tag == gold:
                    written["correct"] += 1
                else:
                    written["wrong_tag_on_exact_surface"] += 1
                    confusions[f"{gold}/{pred.tag}"] += 1
            if not gold_parts:
                components["masked_words"] += 1
                continue
            labels = literal.wiki.component_offsets(span[0], gold_parts)
            spans = parts_for(encoded, span, pred)
            for interval, label in labels.items():
                components["gold"] += 1
                if pred is None:
                    components["missing_surface"] += 1
                elif interval not in spans:
                    components["missing_component_span"] += 1
                elif spans[interval] == label:
                    components["correct"] += 1
                else:
                    components["wrong_tag_on_exact_span"] += 1
    check(written["gold"] == written["missing_surface"] + written["correct"]
          + written["wrong_tag_on_exact_surface"], "incomplete written error budget")
    check(components["gold"] == components["missing_surface"] + components["missing_component_span"]
          + components["correct"] + components["wrong_tag_on_exact_span"], "incomplete component error budget")
    return dict(written=written, components=components, top_written_confusions=confusions.most_common(10))


def audit_bank(paths, name, entry, rule, archived):
    conllu = read_pinned(Path("data"), entry["splits"]["test"])[".conllu"]
    rows, _ = dataset(conllu)
    groups = literal.ud_groups(conllu, rows)
    omitted, overlap = literal.native.screen(rows, {"train", "dev"})
    texts = [" ".join(row.forms) for row in rows]
    supplied, _ = paired.paired(paths, texts, False)
    first, _ = zip(*supplied, strict=True)
    supplied_routed = routed(supplied, texts, rule)
    check([[item.tag for item in row.values()] for row in first] ==
          [[item.tag for item in row.values()] for row in supplied_routed], "routing changed written POS")
    supplied_scores = {key: summarize(rows, [[item.tag for item in row.values()] for row in first], skip)
                       for key, skip in (("all", ()), ("screened", omitted))}
    for key, score in supplied_scores.items():
        check(json.dumps(score, sort_keys=True) == json.dumps(archived["arms"]["released"][key], sort_keys=True),
              f"{name}: supplied regression")

    ids, aligned, groups = zip(*[(i, row, group) for i, (row, group) in enumerate(zip(rows, groups, strict=True))
                                if row.spans is not None], strict=True)
    texts = [row.text for row in aligned]
    paired_raw, work = paired.ensure_parity(paths, texts, True)
    released, distilled = zip(*paired_raw, strict=True)
    alternatives = dict(released=released, distilled=distilled,
                        preserve_written=paired.compose(paired_raw, texts, None),
                        routed=routed(paired_raw, texts, rule))
    screened = {i for i, original in enumerate(ids) if original in omitted}
    panels = {}
    scopes = {"raw": (), "raw_screened": screened}
    if name == "ar_pud":
        registers = re.findall(r"^# sent_id = ([nw])[0-9]+$", conllu, re.MULTILINE)
        check(len(registers) == len(rows) and Counter(registers) == {"n": 500, "w": 500},
              "PUD register annotations changed")
        for register, prefix in (("news_screened", "n"), ("wiki_screened", "w")):
            scopes[register] = screened | {i for i, original in enumerate(ids) if registers[original] != prefix}
    for scope, skip in scopes.items():
        report = panels[scope] = {}
        for arm, guesses in alternatives.items():
            measured = literal.raw_ud(aligned, groups, guesses, skip)
            report[arm] = dict(measured=measured, errors=error_budget(aligned, groups, guesses, skip))
            errors = report[arm]["errors"]["components"]
            check(errors["gold"] == measured["piece"]["gold"], "component denominators disagree")
            check(errors["correct"] <= measured["piece"]["correct"], "component matches exceed global hits")
            if arm in archived["arms"] and scope in archived["arms"][arm]:
                check(measured == archived["arms"][arm][scope], f"{name}/{scope}: archived metrics changed")
        check(report["released"]["measured"]["surface"] == report["routed"]["measured"]["surface"],
              "routing changed raw written POS")
    print(name, [(arm, round(stats["measured"]["piece"]["joint_f1"], 6))
                 for arm, stats in panels["raw"].items()], flush=True)
    return dict(overlap=overlap, supplied=supplied_scores, raw_work=work, panels=panels)


def audit_external(paths, groups, scorer, rule):
    texts = [" ".join(form for form, _ in group) for group in groups]
    rows = [Sentence([form for form, _ in group], [], None, None, None) for group in groups]
    skipped, overlap = literal.native.screen(rows, {"train", "dev"})
    pair, work = paired.ensure_parity(paths, texts, True)
    released, distilled = zip(*pair, strict=True)
    arms = dict(released=released, distilled=distilled,
                preserve_written=paired.compose(pair, texts, None), routed=routed(pair, texts, rule))
    return dict(overlap=overlap, work=work,
                arms={name: scorer(groups, texts, guesses, skipped) for name, guesses in arms.items()})


def evaluate(paths, seal):
    check(digest(FIT) == seal and read(FIT)["pins"] == pins(paths), "routing fit or pins changed")
    rule = read(FIT)["selected"]
    sources = read(MANIFEST) | read(SOURCES)
    old = read(PRIOR)
    treebanks = {name: audit_bank(paths, name, sources[name], rule, old["treebanks"][name])
                 for name in ("padt", "ar_pud")}
    news, _ = literal.wiki.load(Path("WikiNews.pos.ref"))
    words, _ = literal.noor.load(Path("NoorGhateh_wordsxml.xml"))
    groups = [words[i:i + literal.noor.CHUNK] for i in range(0, len(words), literal.noor.CHUNK)]
    wikinews = audit_external(paths, news, literal.wiki.evaluate, rule)
    noorghateh = audit_external(paths, groups, lambda g, _, t, e: literal.noor.score(g, t, e), rule)
    for name, panel in (("wikinews", wikinews), ("noorghateh", noorghateh)):
        for arm in ("released", "distilled", "preserve_written"):
            check(panel["arms"][arm] == old[name]["arms"][arm], f"{name}: archived metrics changed")
    improves = all(
        arms["routed"]["measured"]["piece"]["joint_f1"] > arms["released"]["measured"]["piece"]["joint_f1"]
        for bank in treebanks.values() for arms in (bank["panels"]["raw"], bank["panels"]["raw_screened"]))
    report = dict(seal=seal, rule=rule, improves_both_treebank_clitic_scores=improves, treebanks=treebanks,
                  wikinews=wikinews, noorghateh=noorghateh)
    SCORES.write_text(json.dumps(report, indent=2) + "\n")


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
