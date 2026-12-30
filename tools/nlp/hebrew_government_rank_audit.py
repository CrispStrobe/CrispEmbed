"""Measure how often the frozen government POS heads rank the reference tag highly."""

import json
from pathlib import Path
import subprocess

import gguf
import numpy as np

from hebrew_clitic_prior import prepare
from hebrew_split_ceiling import BINARY, payload
from report_refinement import check, digest, read


def native_scores(model, sentences):
    vocabulary = gguf.GGUFReader(model).get_field("pos.upos").contents()
    lines = (
        subprocess.check_output(
            [BINARY, model, "he", "--logits"], input=payload(sentences)
        )
        .decode()
        .splitlines()
    )
    scores = []
    for words, line in zip(sentences, lines, strict=True):
        values = np.fromstring(line, sep=" ").reshape(len(words), len(vocabulary))[
            :, 4:
        ]
        check(np.isfinite(values).all(), "nonfinite POS scores")
        scores.append(values)
    return vocabulary[4:], scores


def ranks(model, sentences, gold, expected):
    vocabulary, scores = native_scores(model, sentences)
    known = {tag: i for i, tag in enumerate(vocabulary)}
    hits = np.zeros(3, dtype=np.int64)
    total = unavailable = 0
    for labels, values in zip(gold, scores, strict=True):
        ranked = np.argsort(-values, axis=1, kind="stable")[:, :3]
        for tag, best in zip(labels, ranked, strict=True):
            if tag is None:
                continue
            total += 1
            if tag in known:
                hits += np.cumsum(best == known[tag])
            else:
                unavailable += 1
    check(int(hits[0]) == expected, "rank audit disagrees with native POS decisions")
    return dict(
        tokens=total, correct_in_first_three=hits.tolist(), tag_unavailable=unavailable
    )


def main():
    report = read(Path("he.government-balance-native.json"))
    rows = prepare(Path("he.government-fresh-test.jsonl"), report["reservation"])
    sentences, gold = [r[1] for r in rows], [r[4] for r in rows]
    models = {
        "published": Path("modern.gguf"),
        "unweighted-macro": Path("government-head-unweighted-macro/he-q8.gguf"),
        "balanced": Path("government-head-balanced/he-q8.gguf"),
    }
    output = dict(
        reservation_sha256=report["reservation"]["sha256"],
        models={},
    )
    for name, path in models.items():
        check(digest(path) == report["models"][name], f"wrong audited model {name}")
        expected = report["panels"]["government-reservation"]["paired"][name][
            "candidate_correct"
        ]
        output["models"][name] = ranks(path, sentences, gold, expected)
    Path("he.government-rank-audit.json").write_text(
        json.dumps(output, indent=2) + "\n"
    )
    print(output, flush=True)


if __name__ == "__main__":
    main()
