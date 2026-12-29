"""Compare the three trained vowel-supervision arms with native Q8 predictions."""

from collections import Counter
import json
from pathlib import Path
from unicodedata import normalize

from eval_v3 import predict
from hebrew_clitic_eval import BINARY, BOOKS
from hebrew_clitic_prior import evidence, prepare
from paired_pos import compare
from report_refinement import V3, check, digest, read

ARMS = ("vowels-control", "vowels-macula", "vowels-mishnah")


def measured(base, candidate, gold, known):
    overall = compare(gold, base, candidate)
    counts = Counter()
    for before, after, targets, familiar in zip(
        base, candidate, gold, known, strict=True
    ):
        for a, b, t, seen in zip(before, after, targets, familiar, strict=True):
            if t:
                key = "seen" if seen else "unseen"
                counts[f"{key}_total"] += 1
                counts[f"{key}_baseline_correct"] += a == t
                counts[f"{key}_candidate_correct"] += b == t
    overall["surface_strata"] = dict(counts)
    return overall


def compare_models(arms, output, extra_pairs=()):
    docs = V3.parent / "hebrew-clitics"
    pins = read(docs / "source.json")["partitions"]
    rows = {k: prepare(Path(f"he.clitics-{k}.jsonl"), p) for k, p in pins.items()}
    models = {
        "released": Path("released.gguf"),
        **{a: Path(a, "release.gguf") for a in arms},
    }
    check(
        digest(models["released"]) == read(docs / "pack.json")["sha256"],
        "wrong release",
    )
    for a in arms:
        check(
            digest(models[a]) == read(Path(a, "pack.json"))["sha256"],
            f"wrong model {a}",
        )
    reports = {}
    for panel, members in (("heldout", BOOKS[1:6]), ("screened", BOOKS[6:])):
        verses = [row for book in members for row in rows[book]]
        gold = [r[4] for r in verses]
        for style, col in (("bare", 1), ("pointed", 2)):
            vocab = evidence(rows["train"], col)
            seen = [[normalize("NFC", w) in vocab for w in r[col]] for r in verses]
            payload = "".join(" ".join(row[col]) + "\n" for row in verses).encode(
                "utf-8"
            )
            guesses = {
                name: predict(BINARY, model, "he", payload, gold)[0]
                for name, model in models.items()
            }
            key = f"{panel}-{style}"
            pairs = [
                *(("released", a) for a in arms),
                *((arms[0], a) for a in arms[1:]),
                *extra_pairs,
            ]
            reports[key] = {}
            for ref, arm in pairs:
                result = measured(guesses[ref], guesses[arm], gold, seen)
                reports[key][f"{ref} → {arm}"] = result
                print(
                    key,
                    ref,
                    arm,
                    result["baseline_correct"],
                    result["candidate_correct"],
                    result["sentence_percentile_95"],
                    flush=True,
                )
    output.write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    compare_models(ARMS, Path("vowels-paired.json"))
