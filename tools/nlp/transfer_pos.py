"""Measure the shipped Q8s on additional UD test sets, with training overlap counts."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import unicodedata

from eval_spans import dataset, evaluate, metrics, total
from eval_v3 import predict
from prepare_ud import MANIFEST, POS, read_pinned
from report_refinement import V3, check, digest, read

SOURCES = MANIFEST.with_name("transfer_sources.json")
ROOT = MANIFEST.parents[2]


def normalize(text):
    # Keep letters and numbers. Fold final sigma, compatibility ligatures and marks.
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold())
                   if c.isalnum() and c != "ـ")


def keys(words):
    lexical = tuple(filter(None, map(normalize, words)))
    if lexical:
        yield ("sentence", lexical)
    for i in range(len(lexical) - 4):
        yield ("phrase", lexical[i:i + 5])


def overlaps(sentences, training):
    index = defaultdict(set)
    for i, words in enumerate(sentences):
        for key in keys(words):
            index[key].add(i)
    marked = {"sentence": set(), "phrase": set()}
    for line in training:
        split, _, words, *_ = json.loads(line)
        check(split in ("train", "dev", "test"), "unknown partition")
        if split == "train":
            for key in keys(words):
                if key in index:
                    marked[key[0]].update(index.pop(key))
    return marked


def summarize(sentences, guesses, exclude):
    hits = count = punct = punct_hits = rows = 0
    errors = Counter()
    for i, (s, tags) in enumerate(zip(sentences, guesses, strict=True)):
        if i in exclude:
            continue
        rows += 1
        for gold, tag in zip(s.tags, tags, strict=True):
            if gold not in POS:
                continue
            count += 1
            hits += gold == tag
            punct += gold == "PUNCT"
            punct_hits += gold == tag == "PUNCT"
            if gold != tag:
                errors[gold, tag] += 1
    return dict(sentences=rows, correct=hits, tokens=count, pos=hits / count if count else None,
                nonpunct_tokens=count - punct, nonpunct_correct=hits - punct_hits,
                nonpunct_pos=(hits - punct_hits) / (count - punct) if count > punct else None,
                largest_errors=sorted(((n, a, b) for (a, b), n in errors.items()), reverse=True)[:8])


def inputs(source, data):
    check(set(source["splits"]) == {"test"}, "only pinned tests are allowed")
    pins = source["splits"]["test"]
    check(len(pins) == 1, "expected one CoNLL-U file")
    text = read_pinned(data, pins)[".conllu"]
    return dataset(text)


def run(binary, data, name, source, model, train):
    lang = source["language"]
    check(digest(model) == read(ROOT / "examples/wasm-nlp/models.json")[lang]["sha256"],
          "wrong shipped GGUF")
    check(digest(train) == read(V3.parent / "distilled/distillation.json")[lang]["input"],
          "wrong training input")
    sentences, counts = inputs(source, data)
    with train.open(encoding="utf-8") as stream:
        matches = overlaps((s.forms for s in sentences), stream)
    excluded = matches["sentence"] | matches["phrase"]
    payload = "".join(" ".join(s.forms) + "\n" for s in sentences).encode()
    guesses, _ = predict(binary, model, lang, payload, [s.tags for s in sentences])
    all_rows = summarize(sentences, guesses, set())
    clean = summarize(sentences, guesses, excluded)
    coverage = total(counts.values())
    spans = metrics(total(evaluate(binary, model, lang, sentences).values()), coverage)
    check(all_rows["tokens"] + sum(s.tags.count("INTJ") for s in sentences) ==
          spans["pretokenized"]["tokens"], "tag inventory mismatch")
    print(name, all_rows["correct"], all_rows["tokens"], clean["correct"], clean["tokens"], flush=True)
    return dict(language=lang, revision=source["revision"], test=source["splits"]["test"],
                model=digest(model), training=digest(train), license=source["license"],
                matched_sentences=len(matches["sentence"]), shared_five_grams_sentences=len(matches["phrase"]),
                excluded_sentences=len(excluded), all=all_rows, screened=clean, full_upos=spans)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    sources = read(SOURCES)
    check(not sources.keys() & read(MANIFEST).keys(), "colliding dataset IDs")
    report = {}
    for name, source in sources.items():
        lang = source["language"]
        report[name] = run(Path("build/eval-crisp-ar"), Path("data"), name, source,
                           Path(f"baseline/{lang}.gguf"), Path(f"{lang}.soft.jsonl"))
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
