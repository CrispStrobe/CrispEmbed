"""Measure non-name lexical POS evidence on the released Biblical Hebrew model."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from urllib.request import urlopen

import gguf
import numpy as np

from eval_v3 import predict
from hebrew_name_calibration import panel
from hebrew_name_lexicon import STEP, SOURCE_SHA, WORD, LETTERS
from hebrew_oov_check import retained
from paired_pos import compare
from report_refinement import check, digest, read
from transfer_pos import ROOT

CODES = {
    "H:Adv": "ADV",
    "H:Prep": "ADP",
    "H:V": "VERB",
    "H:Art": "DET",
    "H:PerP": "PRON",
    "H:RelP": "PRON",
}
MARGINS = (0, 0.5, 1, 2, 4, 8)


def forms(data):
    pointed, bare = defaultdict(set), defaultdict(set)
    for line in data.decode("utf-8-sig").splitlines():
        fields = line.split("\t", 6)
        if len(fields) != 7 or not re.fullmatch(r"H[0-8][0-9]{3}[a-zA-Z]?", fields[0]):
            continue
        word = unicodedata.normalize("NFD", fields[3])
        if not WORD.fullmatch(word):
            continue
        plain = "".join(LETTERS.findall(word))
        if not plain:
            continue
        code = fields[5]
        if re.fullmatch(r"H:N(?:-[FM])?", code):
            tag = "NOUN"
        elif re.fullmatch(r"H:A(?:-[FM])?", code):
            tag = "ADJ"
        else:
            tag = CODES.get(code)
        # An alternative sense without a supported mapping prevents an override.
        pointed[word].add(tag)
        bare[plain].add(tag)

    def unambiguous(rows):
        return {
            word: next(iter(tags))
            for word, tags in rows.items()
            if len(tags) == 1 and None not in tags
        }

    return unambiguous(pointed), unambiguous(bare)


def predict_panel(binary, model, named_model, vocabulary, rows, col, lexicon):
    z, _, gold, _, _, lengths = panel(binary, model, rows, col, vocabulary, ())
    payload = "".join(" ".join(row[col]) + "\n" for row in rows).encode()
    prior = predict(binary, named_model, "he", payload, [row[4] for row in rows])[0]
    prior_flat = np.asarray([tag for row in prior for tag in row])
    pointed, bare = lexicon
    labels = [
        pointed.get(
            unicodedata.normalize("NFD", word), bare.get("".join(LETTERS.findall(word)))
        )
        for row in rows
        for word in row[col]
    ]
    class_ids = {tag: i for i, tag in enumerate(vocabulary)}
    indices = [class_ids.get(tag, 0) for tag in labels]
    evidence = (prior_flat != "PROPN") & (np.asarray(indices) > 3)
    gap = z.max(axis=1) - z[np.arange(len(z)), indices]
    alternatives = vocabulary[indices]
    guesses = [
        (
            np.where(evidence & (gap <= limit), alternatives, prior_flat)
            if limit
            else prior_flat
        )
        for limit in MARGINS
    ]
    return guesses, prior, lengths, int(evidence.sum())


def main():
    report = read(Path("he.expanded-source.json"))
    partitions = {
        key: retained(Path(f"he.expanded-{key}.jsonl"), spec["sha256"])
        for key, spec in report["partitions"].items()
        if key != "train"
    }
    catalog = read(ROOT / "examples/wasm-nlp/variants.json")
    base, named_model = Path("baseline/library.gguf"), Path("baseline/names.gguf")
    for path, key in (
        (base, "he-biblical-library"),
        (named_model, "he-biblical-library-names"),
    ):
        check(digest(path) == catalog[key]["sha256"], "unexpected release file")
    vocabulary = np.asarray(gguf.GGUFReader(base).get_field("pos.upos").contents())
    binary = Path("build/eval-crisp-ar")
    with urlopen(STEP, timeout=60) as response:
        data = response.read()
    check(hashlib.sha256(data).hexdigest() == SOURCE_SHA, "unexpected TBESH bytes")
    lexicon = forms(data)
    dev = []
    for col in (1, 2):
        predictions, *_ = predict_panel(
            binary, base, named_model, vocabulary, partitions["dev"], col, lexicon
        )
        gold = np.asarray([tag or "" for r in partitions["dev"] for tag in r[4]])
        dev.append([int(np.sum(gold == guess)) for guess in predictions])
    totals = [sum(t) for t in zip(*dev)]
    selected = totals.index(max(totals))
    result = dict(
        source=STEP,
        source_sha256=SOURCE_SHA,
        headwords=[len(x) for x in lexicon],
        released=digest(named_model),
        margins=MARGINS,
        dev_correct=totals,
        selected=selected,
        books={},
    )
    print("Ruth", totals, "selected", MARGINS[selected], flush=True)
    for book, rows in partitions.items():
        for col, style in ((1, "bare"), (2, "pointed")):
            predictions, base_tags, lengths, covered = predict_panel(
                binary, base, named_model, vocabulary, rows, col, lexicon
            )
            got = np.split(predictions[selected], np.cumsum(lengths)[:-1])
            r = {
                key: compare([row[tag] for row in rows], base_tags, got)
                for key, tag in (("expanded", 4), ("original", 3))
            }
            r["covered"] = covered
            result["books"][f"{book}-{style}"] = r
            print(
                book,
                style,
                r["expanded"]["baseline_correct"],
                r["expanded"]["candidate_correct"],
                r["expanded"]["tokens"],
                flush=True,
            )
    Path("hebrew-lexical-pos.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
