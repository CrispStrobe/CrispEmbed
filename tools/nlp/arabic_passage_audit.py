"""Audit frozen Arabic POS on independently annotated classical and modern passages."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from difflib import SequenceMatcher
from io import TextIOWrapper
import json
from pathlib import Path
import subprocess
import unicodedata
from zipfile import ZipFile

from arabic_morph_rerank import SEALED, capture, decisions
from arabic_split_choice import BINARY, MODELS, screen, split, validate, vocabulary
from eval_spans import Sentence, parse_spans
from hq_arabic import sentences
from report_refinement import check, digest, read


SHA = "5ebca568c08617afbf00ebdd0c5e5aa1e975db27557eb752bcdfe2cc75288bc4"
SOURCE = "https://doi.org/10.5281/zenodo.25401656"
ROOT = "arabic-seg-pos-lemma-eval-corpus/"
TAGS = dict(noun="NOUN", verb="VERB", conj="CONJ", part="PART", pron="PRON",
            punct="PUNCT", prep="ADP", x="X", adj="ADJ", noun_prop="PROPN",
            adv="ADV", det="DET", num="NUM")


def fold(text):
    """Match letters and punctuation while retaining original UTF-8 endpoints."""
    letters, spans = [], []
    offset = 0
    for char in text:
        end = offset + len(char.encode())
        if spans and unicodedata.category(char).startswith("M"):
            spans[-1] = (spans[-1][0], end)
        for c in unicodedata.normalize("NFKD", char):
            if (not c.isspace() and c not in "ـ\u200e\u200f"
                    and unicodedata.category(c)[0] != "M"):
                letters.append(c)
                spans.append((offset, end))
        offset = end
    return "".join(letters), spans


def matched(source, units):
    """Require the same monotonically matched offsets in both alignment orders."""
    forward = SequenceMatcher(None, source, units, autojunk=False)
    backward = SequenceMatcher(None, units, source, autojunk=False)
    positions = {}
    for a, b, n in forward.get_matching_blocks():
        if n >= 8:
            positions.update((b + i, a + i) for i in range(n))
    common = {}
    for b, a, n in backward.get_matching_blocks():
        if n >= 8:
            common.update((b + i, a + i) for i in range(n) if positions.get(b + i) == a + i)
    return common


def align_passages(text_id, passages, cases):
    source = "\n".join(passages)
    normalized, spans = fold(source)
    parts = [fold(row["surface"])[0] for row in cases]
    mapping = matched(normalized, "".join(parts))
    offset, starts = 0, []
    for line in passages:
        starts.append(offset)
        offset += len(line.encode()) + 1
    refs = defaultdict(dict)
    counts = Counter(cases=len(cases), passages=len(passages))
    offset = 0
    for spelling, case in zip(parts, cases, strict=True):
        end = offset + len(spelling)
        tag = TAGS.get(case["reference_canonical"])
        usable = bool(tag and case["evaluation"] in ("T", "F"))
        counts["label_eligible"] += usable
        indices = [mapping.get(i) for i in range(offset, end)]
        offset = end
        if not usable or not indices or any(i is None for i in indices):
            continue
        a, b = indices[0], indices[-1]
        if b - a + 1 != len(indices):
            continue
        left, right = spans[a][0], spans[b][1]
        passage = bisect_right(starts, left) - 1
        left -= starts[passage]
        right -= starts[passage]
        encoded = passages[passage].encode()
        if right > len(encoded):
            continue
        src = encoded[left:right].decode()
        if src.split() != [src] or fold(src)[0] != spelling:
            continue
        check((left, right) not in refs[passage], "duplicate aligned upstream span")
        refs[passage][left, right] = tag
        counts["aligned_reference"] += 1
    rows = []
    for i, passage in enumerate(passages):
        ref = refs[i]
        spans = list(ref)
        # Screen complete passages with the same lexical-token policy as training.
        forms = [w for words, _ in sentences(passage) for w in words]
        rows.append(Sentence(forms, list(ref.values()), passage, spans, text_id))
    return rows, counts


def source_rows(path):
    selected, rows, counts = defaultdict(list), [], {}
    with ZipFile(path) as archive:
        with archive.open(ROOT + "data/master/pos_cases.tsv") as binary:
            stream = TextIOWrapper(binary, encoding="utf-8-sig")
            for row in csv.DictReader(stream, delimiter="\t"):
                if row["system"] == "stanza":
                    selected[row["text_id"]].append(row)
        check(len(selected) == 10 and sum(map(len, selected.values())) == 14467,
              "changed publisher case inventory")
        for text, cases in sorted(selected.items()):
            prefix = "CB" if text.startswith("CB-") else "M"
            path = ROOT + f"source_texts/{prefix}/{text}-MetaData.txt"
            raw = archive.read(path).decode("utf-8-sig")
            excerpts = [line.strip() for line in raw.splitlines()
                        if line.strip() and not line.lstrip().startswith("@")]
            check(len(excerpts) == sum(line.lstrip().startswith("@") for line in raw.splitlines()),
                  f"{text}: unexpected passage structure")
            batch, counts[text] = align_passages(text, excerpts, cases)
            rows.extend(batch)
    return rows, counts


def score(rows, positions, guesses, pieces, exclude):
    results = defaultdict(Counter)
    predictions = {name: split(tags, positions) for name, tags in guesses.items()}
    reference_spans = 0
    for i, (row, spans) in enumerate(zip(rows, positions, strict=True)):
        if i in exclude:
            continue
        ref = dict(zip(row.spans, row.tags, strict=True))
        reference_spans += len(ref)
        scope = results[row.work]
        scope["passages"] += 1
        scope["aligned_reference"] += len(ref)
        for start, end, tag in pieces[i]:
            key = start, end
            if key not in ref:
                continue
            scope["component_matched"] += 1
            if tag in ("CCONJ", "SCONJ"):
                tag = "CONJ"
            scope["component_correct"] += tag == ref[key]
        for j, span in enumerate(spans):
            if span not in ref:
                continue
            scope["matched"] += 1
            if ref[span] != "PUNCT":
                scope["matched_nonpunct"] += 1
            for name, tags in predictions.items():
                tag = tags[i][j]
                if tag in ("CCONJ", "SCONJ"):
                    tag = "CONJ"
                if tag == ref[span]:
                    scope[name] += 1
                    if tag != "PUNCT":
                        scope[name + "_nonpunct"] += 1
    check(reference_spans > 0, "no aligned references")
    sections = {"all": Counter(), "classical": Counter(), "modern": Counter()}
    for key, counts in sorted(results.items()):
        sections["all"].update(counts)
        sections["classical" if key.startswith("CB-") else "modern"].update(counts)
    return dict(by_text=results, totals=sections)


def native_components(rows):
    lines = subprocess.check_output(
        [BINARY, MODELS["released"], "ar", "--component-spans"],
        input="\n".join(row.text for row in rows) + "\n", encoding="utf-8",
    ).splitlines()
    return [parse_spans(line, row.text) for line, row in zip(lines, rows, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--evaluate-seal", required=True)
    args = parser.parse_args()
    validate()
    check(digest(args.archive) == SHA, "wrong case archive")
    check(digest(SEALED) == args.evaluate_seal, "fit changed before evaluation")
    fitted = read(SEALED)
    check(fitted["model"] == digest(MODELS["released"]), "wrong native model")
    rows, counts = source_rows(args.archive)
    print("case inventory", dict(counts), flush=True)
    panels, _ = capture(rows, vocabulary(), raw=True)
    positions = panels["confidence"].positions
    guesses = decisions(panels, fitted)
    pieces = native_components(rows)
    exclude, overlap = screen(rows, {"train", "dev"})
    report = dict(source=SOURCE, archive_sha256=SHA, fit=args.evaluate_seal, inventory=counts,
                  overlap=overlap, all=score(rows, positions, guesses, pieces, set()),
                  screened=score(rows, positions, guesses, pieces, exclude))
    Path("ar.passage-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["all"]["totals"], report["screened"]["totals"], flush=True)


if __name__ == "__main__":
    main()
