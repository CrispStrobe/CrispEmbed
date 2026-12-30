"""Gate agreement labels on historical development before replaying a public-domain edition."""

from collections import Counter
import json
from pathlib import Path
import random
import re
import subprocess
from urllib.request import urlopen

import gguf
import numpy as np

from eval_v3 import predict
from hebrew_clitic_eval import BINARY
from hebrew_clitic_prior import prepare
from hebrew_expanded_source import write_partition
from hebrew_historical_source import bare, fingerprints, panel_screen
from report_refinement import V3, check, digest, read

URL = (
    "https://storage.googleapis.com/sefaria-export/json/Halakhah/"
    "Kitzur%20Shulchan%20Arukh/Hebrew/On%20Your%20Way.json"
)
SHA = "940e945e783e8febcd583294a90519044a35e009851300b0d21e0a71641018e8"
FOLIO = "e2b30fe21b478b0e78da64043c2ea4d805dbc104"
MARGINS = (0, 1, 2, 3, 4, 6, 8)
SEED = 291240


def labels(model, rows):
    vocabulary = np.asarray(gguf.GGUFReader(model).get_field("pos.upos").contents()[4:])
    gold = [row[4] for row in rows]
    payload = "".join(" ".join(row[1]) + "\n" for row in rows).encode("utf-8")
    decoded = np.asarray(
        [t for line in predict(BINARY, model, "he", payload, gold)[0] for t in line]
    )
    raw = subprocess.check_output([BINARY, model, "he", "--logits"], input=payload)
    scores = np.fromstring(raw.decode(), sep=" ").reshape(
        len(decoded), len(vocabulary) + 4
    )[:, 4:]
    check(np.isfinite(scores).all(), "non-finite teacher logits")
    top = np.argmax(scores, axis=1)
    pair = np.partition(scores, -2, axis=1)[:, -2:]
    gap = pair[:, 1] - pair[:, 0]
    return decoded, np.where(vocabulary[top] == decoded, gap, -1.0)


def consensus(models, rows):
    left, a = labels(models[0], rows)
    right, b = labels(models[1], rows)
    return left, np.where(left == right, np.minimum(a, b), -1.0)


def calibrate(models, dev):
    tags, confidence = consensus(models, dev)
    gold = np.asarray([t or "" for r in dev for t in r[4]])
    grid = []
    for threshold in MARGINS:
        chosen = (confidence >= threshold) & (gold != "")
        total = int(chosen.sum())
        hits = int((chosen & (tags == gold)).sum())
        grid.append(dict(margin=threshold, labeled=total, correct=hits))
    eligible = [
        r
        for r in grid
        if r["labeled"] >= 75 and r["correct"] * 100 >= 95 * r["labeled"]
    ]
    return grid, eligible[0]["margin"] if eligible else None


def load_edition():
    path = Path("kitzur.json")
    if not path.exists():
        with urlopen(URL, timeout=30) as f:
            path.write_bytes(f.read())
    check(digest(path) == SHA, "unexpected Kitzur edition digest")
    edition = read(path)
    check(
        (
            edition["title"],
            edition["versionTitle"],
            edition["language"],
            edition["license"],
        )
        == ("Kitzur Shulchan Arukh", "On Your Way", "he", "Public Domain"),
        "wrong Kitzur title or license",
    )
    return edition


def edition_rows(history):
    revision = read(V3.parent / "hebrew-clitics/source.json")["partitions"]["train"]
    biblical = prepare(Path("he.clitics-train.jsonl"), revision)
    forbidden, screen = panel_screen(biblical)
    forbidden.update(key for verse in history for key in fingerprints(verse[1]))
    seen, result, stats = set(), [], Counter()
    edition = load_edition()
    for chapter, passages in enumerate(edition["text"], 1):
        for i, passage in enumerate(passages, 1):
            passage = re.sub(
                r"<small\b[^>]*>.*?</small>|<[^>]+>|\([^)]*\)|\[[^]]*\]",
                " ",
                passage,
                flags=re.DOTALL | re.IGNORECASE,
            )
            words = re.findall(r"[\u05d0-\u05ea]+", bare(passage))
            stats["source_passages"] += 1
            if len(words) < 6 or len(words) > 90:
                stats["excluded_length"] += 1
                continue
            keys = list(fingerprints(words))
            if not forbidden.isdisjoint(keys):
                stats["excluded_overlap"] += 1
                continue
            if keys[0] in seen:
                stats["excluded_duplicate"] += 1
                continue
            seen.add(keys[0])
            empty = [None] * len(words)
            result.append([f"kitzur/{chapter}:{i}", words, words, empty, empty, empty])
    screen["historical_gold_all_works"] = len(history)
    stats["available_passages"] = len(result)
    sample = random.Random(SEED).sample(result, min(900, len(result)))
    return sample, dict(
        counts=stats, screening=screen, version_source=edition["versionSource"]
    )


def main():
    modern = Path("modern.gguf")
    biblical = Path("released.gguf")
    root = V3.parents[3]
    card = read(root / "examples/wasm-nlp/models.json")["he"]
    expected = read(V3.parent / "hebrew-clitics/pack.json")["sha256"]
    check(
        digest(modern) == card["sha256"] and digest(biblical) == expected,
        "wrong POS teachers",
    )
    models = (modern, biblical)
    pins = read(Path("he.specialist-source.json"))["partitions"]
    panels = {
        k: prepare(Path(f"he.specialist-{k}.jsonl"), pins[k])
        for k in ("train", "dev", "test")
    }
    grid, margin = calibrate(models, panels["dev"])
    report = dict(
        source=URL,
        corpus_sha256=SHA,
        license="Public Domain",
        crispfolio_revision=FOLIO,
        teachers={str(modern): card["sha256"], str(biblical): expected},
        gold_dev=pins["dev"]["sha256"],
        dev_grid=grid,
        selected_margin=margin,
    )
    if margin is not None:
        candidates, extraction = edition_rows(
            [r for rows in panels.values() for r in rows]
        )
        history, stats = [], Counter()
        tags, confidence = consensus(models, candidates)
        offset = 0
        for row in candidates:
            stop = offset + len(row[1])
            truth = [
                str(tag) if gap >= margin else None
                for tag, gap in zip(
                    tags[offset:stop], confidence[offset:stop], strict=True
                )
            ]
            offset = stop
            if sum(t is not None for t in truth) < 4:
                continue
            row[3] = row[4] = truth
            history.append(row)
            stats.update(t for t in truth if t is not None)
        check(len(history) >= 50, "too little confident Kitzur replay")
        report.update(
            output_sha256=write_partition(Path("he.specialist-silver.jsonl"), history),
            extraction=extraction,
            targets=dict(stats),
            passages=len(history),
        )
    Path("he.specialist-silver.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Kitzur teacher development gate", margin, grid, flush=True)


if __name__ == "__main__":
    main()
