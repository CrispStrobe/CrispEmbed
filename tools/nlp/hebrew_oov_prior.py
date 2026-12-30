"""Tune a lexical POS prior on Ruth after native Hebrew OOV embedding backoff."""

from collections import Counter
import json
from pathlib import Path
from unicodedata import normalize

import gguf
import numpy as np

from hebrew_clitic_eval import BOOKS
from hebrew_clitic_prior import evidence, native, prepare
from paired_pos import compare
from report_refinement import V3, check, digest, read

DOCS = V3.parent / "hebrew-clitics"
RELEASE = Path("released.gguf")
BACKOFF = Path("selected-oov-released.gguf")
SETTINGS = [
    (0.0, 0),
    (0.15, 2),
    (0.30, 2),
    (0.60, 2),
    (1.2, 2),
    (2.4, 2),
    (0.30, 8),
    (0.60, 8),
    (1.2, 8),
    (2.4, 8),
]


def lookup(panel, col, counts, bare, model, vocab):
    gold, native_tags, flat, logits, locked, exact = native(
        panel, col, model, vocab, counts
    )
    if col == 2:
        fallback = np.asarray(
            [
                [bare.get(normalize("NFC", word), {}).get(tag, 0) for tag in vocab]
                for row in panel
                for word in row[1]
            ]
        )
        unseen = exact.sum(axis=1) == 0
    else:
        fallback = np.zeros_like(exact)
        unseen = np.zeros(len(flat), dtype=bool)
    return gold, native_tags, flat, logits, locked, exact, fallback, unseen


def shifted(panel, vocabulary, exact_setting, bare_setting):
    gold, _, flat, logits, locked, exact, bare, unseen = panel
    a, n = exact_setting
    b, m = bare_setting
    prior = np.zeros_like(logits)
    exact_rows = (a > 0) & (exact.sum(1) >= n) & ~unseen
    bare_rows = (b > 0) & (bare.sum(1) >= m) & unseen
    prior[exact_rows] = a * np.log1p(exact[exact_rows])
    prior[bare_rows] = b * np.log1p(bare[bare_rows])
    choose = (exact_rows | bare_rows) & ~locked
    pred = np.where(choose, vocabulary[(logits + prior).argmax(1)], flat)
    return np.split(pred, np.cumsum([len(row) for row in gold])[:-1])


def main():
    source = read(DOCS / "source.json")["partitions"]
    check(digest(RELEASE) == read(DOCS / "pack.json")["sha256"], "wrong release")
    train = prepare(Path("he.clitics-train.jsonl"), source["train"])
    lex = {col: evidence(train, col) for col in (1, 2)}
    panels = {
        book: prepare(Path(f"he.clitics-{book}.jsonl"), source[book]) for book in BOOKS
    }
    reader = gguf.GGUFReader(BACKOFF)
    check(
        reader.get_field("pos.hebrew_bare_oov_weight").contents() == 1, "wrong weight"
    )
    vocabulary = np.asarray(reader.get_field("pos.upos").contents()[4:])
    report = {
        "incumbent_sha256": digest(RELEASE),
        "backoff_sha256": digest(BACKOFF),
        "spelling": {},
    }
    for col, style in ((1, "bare"), (2, "pointed")):
        dev = lookup(panels["dev"], col, lex[col], lex[1], BACKOFF, vocabulary)
        gold = np.asarray([t or "" for row in dev[0] for t in row])
        grid = []
        for exact in SETTINGS:
            for bare in SETTINGS if col == 2 else SETTINGS[:1]:
                pred = np.concatenate(shifted(dev, vocabulary, exact, bare))
                grid.append(
                    dict(
                        exact=exact,
                        bare=bare,
                        matches=int(np.count_nonzero(gold == pred)),
                    )
                )
        best = max(
            grid,
            key=lambda x: (
                x["matches"],
                -x["exact"][0],
                -x["bare"][0],
                -x["exact"][1],
                -x["bare"][1],
            ),
        )
        print(style, "Ruth", best, flush=True)
        detail = dict(ruth=grid, selected=best, panels={})
        for panel_name, members in (("heldout", BOOKS[1:6]), ("screened", BOOKS[6:])):
            rows = [r for book in members for r in panels[book]]
            baseline = lookup(rows, col, lex[col], lex[1], RELEASE, vocabulary)
            candidate = lookup(rows, col, lex[col], lex[1], BACKOFF, vocabulary)
            pred = shifted(candidate, vocabulary, best["exact"], best["bare"])
            scores = compare(baseline[0], baseline[1], pred)
            detail["panels"][panel_name] = scores
            print(
                style,
                panel_name,
                scores["baseline_correct"],
                scores["candidate_correct"],
                scores["tokens"],
                flush=True,
            )
        report["spelling"][style] = detail
    Path("combined-backoff.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
