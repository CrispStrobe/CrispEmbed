"""Measure exact native reuse for released and distilled Arabic clitic traces."""

import argparse
from dataclasses import replace
import hashlib
from itertools import product
import json
from pathlib import Path
from statistics import median
import subprocess
import time

import arabic_literal_selection as literal
from cheikho_clitic_projection import parse_trace
from eval_spans import dataset
from prepare_ud import MANIFEST, read_pinned
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES, summarize

ROOT = Path("ar-paired-pos")
FIT = ROOT / "fit.json"
SCORES = ROOT / "scores.json"
PRIOR = V3.parent / "arabic-single-pass"
DISTILLED = "distilled"
PROTECTED = {"X", "PROPN", "PUNCT", "SYM"}
CONTENT = {"NOUN", "VERB", "ADJ", "ADV", "NUM"}
FUNCTION = {"ADP", "AUX", "CCONJ", "DET", "PART", "PRON", "SCONJ"}
MODES = ("any", "same", "add", "remove", "different")
CATEGORIES = ("all", "content", "function")


def models():
    literal.native.validate()
    ROOT.mkdir(exist_ok=True)
    release = literal.native.MODELS[literal.RELEASED]
    splitter = Path("distilled-3.pt")
    receipt = read(PRIOR / "fit.json")["arms"][DISTILLED]
    chosen = str(receipt["chosen"])
    pins = receipt["epochs"][chosen]["export"]
    check(splitter.stem == f"distilled-{chosen}" and digest(splitter) == pins["splitter"], "wrong distilled splitter")
    path = ROOT / "distilled.gguf"
    exported = literal.replace_split(release, splitter, path)
    check(exported["sha256"] == pins["sha256"] and exported["preserved_tensors"] == 42,
          "distilled Q8 or its frozen tensors changed")
    return {literal.RELEASED: release, DISTILLED: path}


def pins(paths):
    return dict(models={name: digest(file) for name, file in paths.items()},
                native=digest(literal.native.BINARY), replay=digest(literal.native.TRAINING), scorer=digest(Path(__file__)))


def paired(paths, texts, raw, *, reuse=True):
    flag = "--paired-component-trace" if raw else "--paired-supplied-component-trace"
    check(all(text and not any(ch in text for ch in "\r\n\0") for text in texts), "invalid paired input")
    argv = [literal.native.BINARY, paths[literal.RELEASED], "ar", flag, paths[DISTILLED]]
    if not reuse:
        argv.append("--force-two-passes")
    output = subprocess.run(argv, input="\n".join(texts) + "\n", encoding="utf-8", capture_output=True)
    check(output.returncode == 0, output.stderr)
    results, counts = [], []
    for line, text in zip(output.stdout.split("\n")[:-1], texts, strict=True):
        count, released, distilled = line.split("\t")
        sentences, passes = map(int, count.split(":"))
        check(sentences <= passes <= 2 * sentences and (reuse or passes == 2 * sentences), "invalid pass accounting")
        base, alternative = parse_trace(released, text), parse_trace(distilled, text)
        check(base.keys() == alternative.keys(), "paired written byte spans changed")
        counts.append((sentences, passes))
        results.append((base, alternative))
    return results, counts


def ensure_parity(paths, texts, raw, *, independent=False):
    fast, counts = paired(paths, texts, raw)
    slow, _ = paired(paths, texts, raw, reuse=False)
    check(fast == slow, "routed results disagree with two exhaustive passes")
    if independent:
        references = literal.traces(paths, texts, raw)
        check(fast == list(zip(references[literal.RELEASED], references[DISTILLED], strict=True)),
              "paired traces differ from independent native contexts")
    sentences = sum(s for s, _ in counts)
    work = sum(n for _, n in counts)
    return fast, dict(lines=len(texts), sentences=sentences, contextual_passes=work,
                      reused=2 * sentences - work, exhaustive_passes=2 * sentences)


def written_tag(base, alternative, form, gate):
    if gate is None or base.tag == alternative.tag or base.tag in PROTECTED or alternative.tag in PROTECTED:
        return base.tag
    category = gate["category"]
    if category == "content" and alternative.tag not in CONTENT:
        return base.tag
    if category == "function" and alternative.tag not in FUNCTION:
        return base.tag
    old = literal.expanded(form, base)
    new = literal.expanded(form, alternative)
    mode = gate["mode"]
    accept = (mode == "any" or (mode == "same" and old == new) or (mode == "different" and old != new)
              or (mode == "add" and len(old) < len(new)) or (mode == "remove" and len(old) > len(new)))
    return alternative.tag if accept else base.tag


def compose(pairs, texts, gate):
    result = []
    for (base, distilled), text in zip(pairs, texts, strict=True):
        span_tags = {}
        original = text.encode()
        for span, trace in distilled.items():
            tag = written_tag(base[span], trace, original[span[0]:span[1]].decode(), gate)
            pieces = trace.components.copy()
            host = trace.representative
            pieces[host] = (pieces[host][0], tag)
            span_tags[span] = replace(trace, tag=tag, components=pieces)
        result.append(span_tags)
    return result


def written(rows, collection, excluded=()):
    return summarize(rows, [[item.tag for item in trace.values()] for trace in collection], excluded)


def fit(paths):
    checks, calibration = {}, {}
    trials = [dict(mode=mode, category=category) for mode, category in product(MODES, CATEGORIES)]
    for name, (examples, overlap) in literal.partitions().items():
        rows = [row for row, _ in examples]
        texts = [" ".join(row.forms) for row in rows]
        _, checks[name] = ensure_parity(paths, texts[:20], False, independent=True)
        pair, work = paired(paths, texts, False)
        released = written(rows, [first for first, _ in pair])["correct"]
        counts = [{"correct": written(rows, compose(pair, texts, gate))["correct"]} for gate in trials]
        for item in counts:
            item["delta"] = item["correct"] - released
        calibration[name] = dict(released=released, scores=counts, overlap=overlap)
        print("calibrated", name, "best gain", max(item["delta"] for item in counts),
              "passes", sum(n for _, n in work), flush=True)
    paired_gains = [tuple(row["scores"][i]["delta"] for row in calibration.values()) for i in range(len(trials))]
    valid = [i for i, gains in enumerate(paired_gains) if min(gains) >= 0 and sum(gains) > 0]
    best = max(valid, key=lambda i: (sum(paired_gains[i]), min(paired_gains[i]), -i), default=None)
    gate = None if best is None else trials[best]
    FIT.write_text(json.dumps(dict(pins=pins(paths), parity=checks, trials=trials, calibration=calibration, gate=gate),
                              indent=2) + "\n")
    print("sealed", digest(FIT), gate, flush=True)


def variants(pairs, texts, gate):
    return {literal.RELEASED: [base for base, _ in pairs], DISTILLED: [clitics for _, clitics in pairs],
            "preserve_written": compose(pairs, texts, None), "selected": compose(pairs, texts, gate)}


def treebank(paths, name, entry, gate, previous):
    text = read_pinned(Path("data"), entry["splits"]["test"])[".conllu"]
    rows, _ = dataset(text)
    components = literal.ud_groups(text, rows)
    omitted, coverage = literal.native.screen(rows, {"train", "dev"})
    texts = [" ".join(row.forms) for row in rows]
    sequences, supplied_cost = ensure_parity(paths, texts, False)
    aligned = [(i, row, groups) for i, (row, groups) in enumerate(zip(rows, components, strict=True)) if row.spans is not None]
    ids, raw_rows, raw_groups = zip(*aligned, strict=True)
    raw_texts = [row.text for row in raw_rows]
    raw, raw_cost = ensure_parity(paths, raw_texts, True)
    omitted_raw = {i for i, key in enumerate(ids) if key in omitted}
    result = dict(overlap=coverage, archived_pos=previous["archived_pos"], supplied_work=supplied_cost, raw_work=raw_cost)
    supplied, raw_traces = variants(sequences, texts, gate), variants(raw, raw_texts, gate)
    result["arms"] = {name: dict(all=written(rows, guesses), screened=written(rows, guesses, omitted),
                               raw=literal.raw_ud(raw_rows, raw_groups, raw_traces[name]),
                               raw_screened=literal.raw_ud(raw_rows, raw_groups, raw_traces[name], omitted_raw))
                      for name, guesses in supplied.items()}
    for arm in (literal.RELEASED, DISTILLED):
        check(json.dumps(result["arms"][arm], sort_keys=True) == json.dumps(previous["arms"][arm], sort_keys=True),
              f"{name}: independent archived scores changed")
    for scope in ("all", "screened"):
        check(result["arms"]["preserve_written"][scope] == result["arms"][literal.RELEASED][scope],
              f"{name}: released written decisions changed")
    print(name, [(arm, metrics["all"]["correct"], metrics["raw"]["piece"]["joint_f1"])
                 for arm, metrics in result["arms"].items()], supplied_cost, flush=True)
    return result


def external(paths, groups, scorer, gate, name):
    texts = [" ".join(form for form, _ in group) for group in groups]
    rows = [literal.Sentence([form for form, _ in group], [], None, None, name) for group in groups]
    exclude, overlap = literal.native.screen(rows, {"train", "dev"})
    traces, work = ensure_parity(paths, texts, True)
    return dict(overlap=overlap, work=work,
                arms={arm: scorer(groups, texts, rows, exclude)
                      for arm, rows in variants(traces, texts, gate).items()})


def evaluate(paths, seal):
    check(digest(FIT) == seal and read(FIT)["pins"] == pins(paths), "paired trace fit inputs changed")
    gate = read(FIT)["gate"]
    manifest = read(MANIFEST) | read(SOURCES)
    previous = read(PRIOR / "scores.json")["treebanks"]
    report = dict(seal=seal, gate=gate, treebanks={name: treebank(paths, name, manifest[name], gate, previous[name])
                                                 for name in ("padt", "ar_pud")})
    groups, _ = literal.wiki.load(Path("WikiNews.pos.ref"))
    report["wikinews"] = external(paths, groups, literal.wiki.evaluate, gate, "wikinews")
    words, _ = literal.noor.load(Path("NoorGhateh_wordsxml.xml"))
    groups = [words[i:i + literal.noor.CHUNK] for i in range(0, len(words), literal.noor.CHUNK)]
    report["noorghateh"] = external(paths, groups, lambda g, _, t, e: literal.noor.score(g, t, e), gate, "noorghateh")
    report["both_treebanks_written_and_clitic_improved"] = all(
        tree["arms"]["selected"][scope]["correct"] > tree["arms"][literal.RELEASED][scope]["correct"]
        and tree["arms"]["selected"][raw]["piece"]["joint_f1"] > tree["arms"][literal.RELEASED][raw]["piece"]["joint_f1"]
        for tree in report["treebanks"].values() for scope, raw in (("all", "raw"), ("screened", "raw_screened")))
    SCORES.write_text(json.dumps(report, indent=2) + "\n")


def timing(paths, seal):
    check(digest(FIT) == seal and read(FIT)["pins"] == pins(paths), "paired timing inputs changed")
    raw_groups, _ = literal.wiki.load(Path("WikiNews.pos.ref"))
    texts = [" ".join(form for form, _ in group) for group in raw_groups]
    texts = sorted(texts, key=lambda text: hashlib.sha256(text.encode()).digest())[:180]
    _, cost = ensure_parity(paths, texts, True, independent=True)
    arms = {"distilled": lambda: literal.trace_rows(literal.native.BINARY, paths[DISTILLED], texts, True),
            "exhaustive_pair": lambda: paired(paths, texts, True, reuse=False),
            "routed_pair": lambda: paired(paths, texts, True)}
    values = {name: [] for name in arms}
    names = list(arms)
    for i in range(6):
        offset = i % len(names)
        for name in names[offset:] + names[:offset]:
            start = time.perf_counter()
            arms[name]()
            elapsed = time.perf_counter() - start
            if i:
                values[name].append(elapsed)
            print("timing", name, round(elapsed, 4), flush=True)
    cpu = Path("/proc/cpuinfo")
    processor = next((line.split(":", 1)[1].strip() for line in cpu.read_text().splitlines()
                      if line.startswith("model name")), None) if cpu.exists() else None
    report = dict(seal=seal, cpu=processor, source_sha256=literal.wiki.SHA, words=sum(len(t.split()) for t in texts),
                  work=cost, times={name: dict(seconds=runs, median_seconds=median(runs)) for name, runs in values.items()})
    (ROOT / "timing.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group()
    args.add_argument("--evaluate-seal")
    args.add_argument("--timing-seal")
    options = parser.parse_args()
    paths = models()
    if options.evaluate_seal:
        evaluate(paths, options.evaluate_seal)
    elif options.timing_seal:
        timing(paths, options.timing_seal)
    else:
        fit(paths)


if __name__ == "__main__":
    main()
