"""Calibrate Arabic literal clitic selection and audit annotation conventions."""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import product
import json
from pathlib import Path
from xml.etree import ElementTree

import gguf

import arabic_noorghateh_eval as noor
import arabic_split_choice as native
import arabic_wikinews_eval as wiki
from arabic_pos_evidence import with_margin
from cheikho_clitic_projection import trace_rows
from component_boundaries import measurements, score
from eval_spans import Sentence, align, dataset
from hebrew_specialist_ablation import replace_split
from prepare_ud import MANIFEST, POS, blocks, read_pinned, surface
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES, summarize

FIT = Path("ar.literal-selection-fit.json")
SCORES = Path("ar.literal-selection-scores.json")
PREVIOUS = V3.parent / "arabic-split-choice" / "fit.json"
RELEASED = "released"
MODES = ("add", "remove", "any")


def models():
    native.validate()
    paths = dict(native.MODELS)
    archived = read(PREVIOUS)
    for name, checkpoint in native.CHECKPOINTS.items():
        check(digest(checkpoint) == archived["preserved"][name]["splitter"], "wrong archived splitter checkpoint")
        replace_split(paths[RELEASED], checkpoint, paths[name])
    check({name: digest(path) for name, path in paths.items()} == archived["model_sha256"],
          "archived splitter export changed")
    old_margin = gguf.GGUFReader(paths[RELEASED]).fields["split.margin"].contents()
    if old_margin > 0:
        paths["zero-margin"] = Path("ar.zero-margin.gguf")
        with_margin(paths[RELEASED], paths["zero-margin"], -old_margin)
    return paths, old_margin


def partitions():
    pool = defaultdict(list)
    with native.TRAINING.open(encoding="utf-8") as stream:
        for line in stream:
            part, work, forms, pieces, _, tags, *_ = json.loads(line)
            if (part != "dev" and (work != "iahlt-ar" or part != "train")) or not 4 <= len(forms) <= 64:
                continue
            rank = hashlib.sha256(line.encode()).digest()
            row = Sentence(forms, tags, None, None, work)
            gold = [tuple(group) if group and "".join(group) == form else None
                    for group, form in zip(pieces, forms, strict=True)]
            pool[work if part == "dev" else "modern-replay"].append((rank, row, gold))
    check(len(pool) == 3 and "modern-replay" in pool, "unexpected permissive calibration sources")
    result = {}
    for work, values in sorted(pool.items()):
        selected, words = [], 0
        for _, row, gold in sorted(values, key=lambda value: value[0]):
            if words + len(row.forms) <= 9000:
                selected.append((row, gold))
                words += len(row.forms)
        excluded, overlap = (set(), {}) if work == "modern-replay" else native.screen([row for row, _ in selected],
                                                                                     {"train"})
        result[work] = ([example for i, example in enumerate(selected) if i not in excluded], overlap)
    return result


def expanded(form, item):
    return tuple(word for word, _ in item.components) if item.literal else (form,)


def traces(paths, texts, raw):
    result = {name: trace_rows(native.BINARY, model, texts, raw) for name, model in paths.items()}
    for name, group in result.items():
        check(all(ref.keys() == other.keys() for ref, other in zip(result[RELEASED], group, strict=True)),
              f"{name} changed written-token boundaries")
    return result


def combine(gate, source, texts):
    if gate is None:
        return source[RELEASED]
    result = []
    for i, (text, baseline, alternative) in enumerate(zip(texts, source[RELEASED], source[gate["arm"]], strict=True)):
        encoded = text.encode()
        patched = dict(baseline)
        for span, target in alternative.items():
            start, end = span
            form = encoded[start:end].decode()
            base = baseline[span]
            first, second = expanded(form, base), expanded(form, target)
            if first == second or (gate["same_pos"] and base.tag != target.tag):
                continue
            if gate["mode"] == "add" and not len(first) < len(second):
                continue
            if gate["mode"] == "remove" and not len(first) > len(second):
                continue
            votes = sum(expanded(form, group[i][span]) == second for group in source.values())
            if votes >= gate["votes"]:
                patched[span] = target
        result.append(patched)
    return result


def calibration_counts(examples, texts, panel):
    counts = Counter()
    for (row, splits), text, trace in zip(examples, texts, panel, strict=True):
        spans = align(text, row.forms)
        check(spans is not None and spans == list(trace), "supplied trace changed calibration spans")
        for form, tag, parts, item in zip(row.forms, row.tags, splits, trace.values(), strict=True):
            if tag in POS:
                counts["pos_gold"] += 1
                counts["pos_correct"] += item.tag == tag
            if parts is not None:
                counts["boundary_gold"] += 1
                counts["boundary_correct"] += expanded(form, item) == parts
    return dict(counts)


def fit(paths, pins):
    trials = [dict(arm=arm, mode=mode, same_pos=same, votes=votes)
              for arm, mode, same, votes in product(list(paths)[1:], MODES, (False, True), (1, 2))]
    results = {}
    for work, (examples, overlap) in partitions().items():
        texts = [" ".join(row.forms) for row, _ in examples]
        source = traces(paths, texts, False)
        base = calibration_counts(examples, texts, source[RELEASED])
        metrics = []
        for gate in trials:
            output = calibration_counts(examples, texts, combine(gate, source, texts))
            metrics.append({measure: output[measure] - base[measure]
                            for measure in ("pos_correct", "boundary_correct")})
        results[work] = dict(base=base, deltas=metrics, overlap=overlap)
        print("calibrated", work, base, flush=True)
    eligible = [(trial, fold) for trial, fold in zip(trials, zip(*(r["deltas"] for r in results.values()),
                                                                strict=True), strict=True)
                if all(delta["pos_correct"] >= 0 and delta["boundary_correct"] >= 0 for delta in fold)
                and any(delta["boundary_correct"] > 0 for delta in fold)]
    best = max(eligible, key=lambda item: (sum(delta["boundary_correct"] for delta in item[1]),
                                          sum(delta["pos_correct"] for delta in item[1]),
                                          item[0]["same_pos"], item[0]["votes"]), default=None)
    FIT.write_text(json.dumps(dict(pins=pins, trials=trials, calibration=results,
                                  gate=best[0] if best else None), indent=2) + "\n")
    print("sealed", digest(FIT), best, flush=True)


def variants(paths, gate, texts, raw):
    collection = traces(paths, texts, raw)
    return dict(collection, selected=combine(gate, collection, texts))


def ud_groups(text, rows):
    # The input was already parsed by the pinned surface-token reader.
    # Retain exact literal groups and mask words whose underlying spelling
    # requires normalizing an elision or a contraction.
    outputs = []
    for block in blocks(text):
        projected = surface(block, None, Counter())
        if projected is None:
            continue
        forms, _ = projected
        by_id = {int(row[0]): row for row in block if row[0].isdecimal()}
        components = []
        next_word = 0
        for row in block:
            token = row[0]
            if "-" in token:
                start, stop = map(int, token.split("-"))
                next_word = stop
                group = [by_id[i] for i in range(start, stop + 1)]
                pieces = [(part[1], part[3]) for part in group]
            elif token.isdecimal() and int(token) > next_word:
                pieces = [(row[1], row[3])]
            else:
                continue
            form = forms[len(components)]
            components.append(pieces if "".join(part for part, _ in pieces) == form else [])
        check(len(components) == len(forms), "UD clitic groups changed written-token count")
        outputs.append((forms, components))
    check([forms for forms, _ in outputs] == [row.forms for row in rows], "UD alignment changed")
    return [parts for _, parts in outputs]


def raw_ud(rows, components, predictions, excluded=()):
    counts = Counter()
    for i, (row, groups, trace) in enumerate(zip(rows, components, predictions, strict=True)):
        if i in excluded:
            continue
        encoded = row.text.encode()
        surface_gold, piece_gold, masked_surface, masked_pieces = set(), set(), [], []
        for span, components, tag in zip(row.spans, groups, row.tags, strict=True):
            start, end = span
            if tag is None:
                masked_surface.append(span)
            else:
                surface_gold.add((start, end, tag))
            if not components:
                masked_pieces.append(span)
            else:
                piece_gold.update((a, b, label) for (a, b), label in
                                  wiki.component_offsets(start, components).items())
        predicted_surface = set()
        predicted_pieces = set()
        for (start, end), item in trace.items():
            predicted_surface.add((start, end, item.tag))
            parts = item.components if item.literal else [(encoded[start:end].decode(), item.tag)]
            predicted_pieces.update((a, b, tag) for (a, b), tag in wiki.component_offsets(start, parts).items())
        for prefix, ref, masked, pred in (("surface_", surface_gold, masked_surface, predicted_surface),
                                           ("piece_", piece_gold, masked_pieces, predicted_pieces)):
            counts.update({prefix + key: val for key, val in score(ref, masked, pred).items()})
    return {prefix[:-1]: measurements(Counter({key.removeprefix(prefix): val
                                                for key, val in counts.items() if key.startswith(prefix)}))
            for prefix in ("surface_", "piece_")}


def evaluate_ud(paths, gate, source, name):
    text = read_pinned(Path("data"), source["splits"]["test"])[".conllu"]
    rows, _ = dataset(text)
    components = ud_groups(text, rows)
    omitted, coverage = native.screen(rows, {"train", "dev"})
    supplied = variants(paths, gate, [" ".join(row.forms) for row in rows], False)
    aligned = [(i, row, pieces) for i, (row, pieces) in enumerate(zip(rows, components, strict=True))
               if row.spans is not None]
    keys, raw_rows, raw_groups = zip(*aligned, strict=True)
    raw = variants(paths, gate, [row.text for row in raw_rows], True)
    omitted_raw = {i for i, key in enumerate(keys) if key in omitted}
    result = dict(overlap=coverage, arms={})
    for arm, panel in supplied.items():
        guesses = [[item.tag for item in trace.values()] for trace in panel]
        result["arms"][arm] = dict(
            all=summarize(rows, guesses, set()), screened=summarize(rows, guesses, omitted),
            raw=raw_ud(raw_rows, raw_groups, raw[arm]),
            raw_screened=raw_ud(raw_rows, raw_groups, raw[arm], omitted_raw))
    expected = {"padt": 22310, "ar_pud": 16430}
    check(result["arms"][RELEASED]["all"]["correct"] == expected[name], "released supplied POS changed")
    print(name, [(arm, row["all"]["correct"], row["raw"]["piece"]["joint_f1"])
                 for arm, row in result["arms"].items()], flush=True)
    return result


def attach_articles(pieces, is_article):
    result = []
    for (word, tag), attach in zip(pieces, is_article, strict=True):
        if result and result[-1][2]:
            result[-1] = (result[-1][0] + word, tag, False)
        else:
            result.append((word, tag, attach))
    return [(word, tag) for word, tag, _ in result]


def independent_panel(paths, gate, groups, attached, scorer, name):
    texts = [" ".join(form for form, _ in group) for group in groups]
    rows = [Sentence([form for form, _ in group], [], None, None, name) for group in groups]
    excluded, overlap = native.screen(rows, {"train", "dev"})
    outputs = variants(paths, gate, texts, True)
    result = dict(overlap=overlap, arms={name: {
        "published_gold": scorer(groups, traces, excluded),
        "attached_article": scorer(attached, traces, excluded)} for name, traces in outputs.items()})
    print(name, [(arm, row["published_gold"], row["attached_article"])
                 for arm, row in result["arms"].items() if arm in (RELEASED, "selected")], flush=True)
    return result


def evaluate(paths, pins, args):
    check(digest(FIT) == args.evaluate_seal and read(FIT)["pins"] == pins, "changed sealed clitic fit")
    gate = read(FIT)["gate"]
    manifest = read(MANIFEST) | read(SOURCES)
    report = dict(seal=args.evaluate_seal, treebanks={})
    for name in ("padt", "ar_pud"):
        report["treebanks"][name] = evaluate_ud(paths, gate, manifest[name], name)

    groups, _ = wiki.load(args.wikinews)
    attached = [[(form, attach_articles(pieces, [tag == "DET" and word in ("ال", "ل", "ٱل")
                                                for word, tag in pieces])) for form, pieces in group] for group in groups]
    report["wikinews"] = independent_panel(paths, gate, groups, attached,
        lambda groups, traces, skipped: wiki.evaluate(groups, [" ".join(f for f, _ in g) for g in groups],
                                                       traces, skipped), "wikinews")
    words, _ = noor.load(args.noorghateh)
    flags = [[part.attrib.get("Kol") == "تعريف" for part in item.findall("word")]
             for item in ElementTree.parse(args.noorghateh).getroot().findall("item")]
    groups = [words[i:i + noor.CHUNK] for i in range(0, len(words), noor.CHUNK)]
    attached_words = [(form, attach_articles(parts, flags_for_word) if parts else None)
                      for (form, parts), flags_for_word in zip(words, flags, strict=True)]
    attached = [attached_words[i:i + noor.CHUNK] for i in range(0, len(words), noor.CHUNK)]
    report["noorghateh"] = independent_panel(paths, gate, groups, attached, noor.score, "noorghateh")
    SCORES.write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-seal")
    parser.add_argument("--wikinews", type=Path)
    parser.add_argument("--noorghateh", type=Path)
    args = parser.parse_args()
    if any((args.evaluate_seal, args.wikinews, args.noorghateh)) and not all((args.evaluate_seal, args.wikinews,
                                                                             args.noorghateh)):
        parser.error("evaluation requires the sealed fit and both independent reference files")
    paths, margin = models()
    pins = dict(replay=digest(native.TRAINING), native=digest(native.BINARY), scorer=digest(Path(__file__)),
                earlier=digest(PREVIOUS), model_sha256={name: digest(path) for name, path in paths.items()},
                release_margin=margin)
    if args.evaluate_seal:
        evaluate(paths, pins, args)
    else:
        fit(paths, pins)


if __name__ == "__main__":
    main()
