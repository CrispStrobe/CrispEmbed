"""Measure dictionary-assisted proper-name tagging with verse references excluded."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from urllib.request import urlopen

import gguf
import numpy as np

from eval_v3 import predict
from hebrew_biblical_source import SOURCE, exclusions
from hebrew_library_source import BOOKS, UNUSED, chapters
from hebrew_name_calibration import panel
from hebrew_oov_check import retained
from paired_pos import compare
from report_refinement import check, digest, read
from transfer_pos import ROOT, keys

STEP = ("https://raw.githubusercontent.com/STEPBible/STEPBible-Data/"
        "5de0a47f35f0fc13dfe1430d104e5db8a4285f9c/Lexicons/TBESH%20-%20Translators%20"
        "Brief%20lexicon%20of%20Extended%20Strongs%20for%20Hebrew%20-%20STEPBible.org%20CC%20BY.txt")
SOURCE_SHA = "848eef2ac16753a43694897dbb9e8f266725e7cc9da4809f367ee5b990f05dbb"
LETTERS = re.compile(r"[א-ת]+")
WORD = re.compile(r"[א-ת\u05b0-\u05bc\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7]+")
NAME = re.compile(r"N:N-(?:[FMNCGPS]*-)?[LP](?:-[FM])?")


def lexical_forms(data):
    check(hashlib.sha256(data).hexdigest() == SOURCE_SHA, "unexpected TBESH revision")
    marked, bare = {}, {}
    for line in data.decode("utf-8-sig").splitlines():
        # Keep only headwords and the morph field. The definitions and
        # verse references do not enter the derived dictionary.
        fields = line.split("\t", 6)
        if len(fields) != 7 or not re.fullmatch(r"H[0-8][0-9]{3}[a-zA-Z]?", fields[0]):
            continue
        word = unicodedata.normalize("NFD", fields[3])
        if not WORD.fullmatch(word):
            continue
        label = "proper" if NAME.fullmatch(fields[5]) else "other"
        plain = "".join(LETTERS.findall(word))
        if plain:
            marked.setdefault(word, set()).add(label)
            bare.setdefault(plain, set()).add(label)
    return ({word for word, tags in marked.items() if tags == {"proper"}},
            {word for word, tags in bare.items() if tags == {"proper"}})


def evaluate(rows, col, lexicon, model, names):
    binary = Path("build/eval-crisp-ar")
    scores, _, gold, labels, native, lengths = panel(binary, model, rows, col, names, ())
    proper_id = np.flatnonzero(names == "PROPN")[0]
    points, letters = lexicon
    eligible = np.asarray([
        unicodedata.normalize("NFD", word) in points or "".join(LETTERS.findall(word)) in letters
        for row in rows for word in row[col]
    ])
    gaps = scores.max(axis=1) - scores[:, proper_id]
    variants = []
    for margin in (0, 0.5, 1, 2, 4, 8, float("inf")):
        mask = eligible & (gaps <= margin)
        prediction = names[scores.argmax(axis=1)]
        prediction[mask] = "PROPN"
        variants.append((int(np.sum(prediction == gold)), prediction.tolist()))
    return dict(variants=variants, labels=labels, native=native, lengths=lengths,
                retained=int(eligible.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-model", type=Path)
    parser.add_argument("--rare-training-report", type=Path,
                        help="Measure the fixed released margin on the rare-word continuation")
    args = parser.parse_args()
    source = read(Path("he.library-source.json"))
    partitions = {key: retained(Path(f"he.library-{key}.jsonl"), sha)
                  for key, sha in source["sha256"].items()}
    baseline = Path("baseline/library.gguf")
    pin = read(ROOT / "examples/wasm-nlp/variants.json")["he-biblical-library"]
    expected = pin["sha256"]
    if args.rare_training_report:
        rare = read(args.rare_training_report)["training"]["rare"]["precision"]
        baseline = Path(rare["file"])
        expected = rare["sha256"]
    check(digest(baseline) == expected, "unexpected Hebrew model")
    names = np.asarray(gguf.GGUFReader(baseline).get_field("pos.upos").contents())
    with urlopen(STEP, timeout=60) as response:
        lexicon = lexical_forms(response.read())
    print("Lexicon", [len(forms) for forms in lexicon], flush=True)

    def test(part, col):
        return evaluate(partitions[part], col, lexicon, baseline, names)

    dev = [test("dev", col) for col in (1, 2)]
    grid = [sum(panel["variants"][i][0] for panel in dev) for i in range(7)]
    selected = 4 if args.rare_training_report else grid.index(max(grid))
    report = dict(released=expected, source=STEP, source_sha256=SOURCE_SHA,
                  headwords=[len(forms) for forms in lexicon],
                  grid=[0, 0.5, 1, 2, 4, 8, "all"], ruth_correct=grid,
                  selected_index=selected, books={})
    print("Ruth", grid, "selected", selected, flush=True)

    refs = {k for forms in exclusions() for k in keys(forms)}
    refs.update(k for rows in partitions.values() for row in rows for k in keys(row[1]))
    frozen = chapters(read(SOURCE), only_unused=True)
    for group, part in zip(sorted(UNUSED), ("judges", "malachi"), strict=True):
        partitions[part] = [row for name, rows in frozen.items() if int(name[:2]) == group
                            for row in rows if refs.isdisjoint(keys(row[1]))]
    parity = {}
    for part in (*BOOKS.values(), "judges", "malachi"):
        for col, style in ((1, "bare"), (2, "pointed")):
            got = test(part, col)
            rows = np.split(got["variants"][selected][1], np.cumsum(got["lengths"])[:-1])
            if args.native_model:
                payload = "".join(" ".join(row[col]) + "\n" for row in partitions[part]).encode()
                predicted = predict(Path("build/eval-crisp-ar"), args.native_model,
                                    "he", payload, got["labels"])[0]
                for original, ref, native in zip(partitions[part], rows, predicted, strict=True):
                    for word, gold, have in zip(original[col], ref, native, strict=True):
                        if gold != have:
                            print("DIFF", repr(word), [hex(ord(c)) for c in word], gold, have, flush=True)
                check(predicted == [row.tolist() for row in rows], f"native dictionary mismatch on {part}-{style}")
                parity[f"{part}-{style}"] = sum(len(row) for row in rows)
            measure = compare(got["labels"], got["native"], rows)
            proper = [[t if t == "PROPN" else None for t in tags] for tags in got["labels"]]
            measure["proper"] = compare(proper, got["native"], rows)
            measure["dictionary_hits"] = got["retained"]
            report["books"][f"{part}-{style}"] = measure
            print(part, style, measure["baseline_correct"], measure["candidate_correct"],
                  measure["tokens"], flush=True)
    if args.native_model:
        Path("hebrew-name-native.json").write_text(json.dumps(
            dict(model_sha256=digest(args.native_model), matched_tokens=parity), indent=2) + "\n")
        return
    stem = "hebrew-rare-names" if args.rare_training_report else "hebrew-names"
    receipt = "hebrew-rare-with-names.json" if args.rare_training_report else "hebrew-name-lexicon.json"
    report["lexicon_sha256"] = {}
    for spelling, forms in zip(("pointed", "bare"), lexicon, strict=True):
        path = Path(f"{stem}-{spelling}.txt")
        path.write_text("\n".join(sorted(forms)) + "\n")
        report["lexicon_sha256"][spelling] = digest(path)
    Path(receipt).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
