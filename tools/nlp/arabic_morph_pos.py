"""Measure fixed Camel Morph POS constraints on the released Arabic GGUF."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unicodedata

import gguf
import numpy as np

from eval_v3 import predict
from paired_pos import compare
from prepare_ud import MANIFEST, POS
from transfer_pos import ROOT, SOURCES, inputs


# See tools/arabic_morph/disambig_train.py for the existing MSA mapping.
CAMEL_POS = {
    "noun": "NOUN", "noun_prop": "PROPN", "noun_num": "NUM", "noun_quant": "NOUN",
    "adj": "ADJ", "adj_comp": "ADJ", "adj_num": "ADJ", "verb": "VERB",
    "verb_pseudo": "VERB", "adv": "ADV", "adv_interrog": "ADV", "adv_rel": "ADV",
    "prep": "ADP", "conj": "CCONJ", "conj_sub": "SCONJ", "pron": "PRON",
    "pron_dem": "DET", "pron_rel": "PRON", "pron_interrog": "PRON",
    "part_neg": "PART", "part": "PART", "part_det": "DET", "part_fut": "AUX",
    "part_verb": "PART", "digit": "NUM", "punc": "PUNCT", "foreign": "X",
    "abbrev": "X", "interj": "INTJ",
}
RULES = ("x-consensus", "x-constrained", "all-constrained")
DB_SHA = "fc9d9109ddb5430da94def715df05b563cb37ffaec508f3514668ded19438909"
EXPECTED = {"padt": (22310, 23537), "ar_pud": (16430, 20747)}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lexical(form):
    return any(c.isalpha() and "ARABIC" in unicodedata.name(c, "") for c in form)


def candidates(binary, db, forms):
    words = sorted({word for row in forms for word in row if lexical(word)})
    with tempfile.TemporaryDirectory() as work:
        source = Path(work) / "words.jsonl"
        target = Path(work) / "analysis.jsonl"
        source.write_text("".join(json.dumps(word, ensure_ascii=False) + "\n" for word in words),
                          encoding="utf-8")
        subprocess.run(
            [binary, "--db", db, "--sha256", DB_SHA, "--backoff", "NONE",
             "--compact", "--dedup", "--jsonl", source, "--out", target],
            check=True,
        )
        with target.open(encoding="utf-8") as results:
            out = {}
            unknown = Counter()
            for index, (word, line) in enumerate(zip(words, results, strict=True)):
                record = json.loads(line)
                if record["i"] != index or not record["ok"]:
                    raise ValueError(f"morphology rejected or misaligned input at {index}")
                raw = {dict(a).get("pos", "") for a in record["analyses"]}
                unknown.update(raw - CAMEL_POS.keys())
                # Unmapped analyses make the set incomplete, so leave this form alone.
                out[word] = ({CAMEL_POS[pos] for pos in raw} if raw <= CAMEL_POS.keys() else set())
    return out, dict(sorted(unknown.items()))


def evaluate(binary, model, forms, gold, allowed, tags):
    payload = "".join(" ".join(row) + "\n" for row in forms).encode("utf-8")
    native, seconds = predict(binary, model, "ar", payload, gold)
    logits = subprocess.run([binary, model, "ar", "--logits"], input=payload,
                            capture_output=True, check=True).stdout.decode().splitlines()
    rules = {rule: [] for rule in RULES}
    coverage = Counter()
    edits = {rule: Counter() for rule in RULES}
    for words, labels, baseline, line in zip(forms, gold, native, logits, strict=True):
        scores = np.fromstring(line, sep=" ").reshape(len(words), len(tags) + 4)[:, 4:]
        if list(np.asarray(tags)[scores.argmax(axis=1)]) != baseline:
            raise ValueError("native logits do not reproduce the released decisions")
        current = {rule: [] for rule in RULES}
        for word, label, old, score in zip(words, labels, baseline, scores, strict=True):
            supported = allowed.get(word, set())
            # Nothing from morphology may alter punctuation or symbols.
            usable = supported if old not in ("PUNCT", "SYM") else set()
            preferred = max((i for i, t in enumerate(tags) if t in usable),
                            key=score.__getitem__, default=None)
            constrained = tags[preferred] if preferred is not None else old
            changed = {
                "x-consensus": constrained if old == "X" and len(usable) == 1 else old,
                "x-constrained": constrained if old == "X" else old,
                "all-constrained": constrained,
            }
            if label is not None:
                coverage["scored"] += 1
                coverage["mapped"] += bool(usable)
                coverage["gold_supported"] += label in usable
                coverage["baseline_errors"] += old != label
                coverage["recoverable_errors"] += old != label and label in usable
                coverage["baseline_x"] += old == "X"
                coverage["baseline_x_recoverable"] += old == "X" and old != label and label in usable
            for rule, tag in changed.items():
                current[rule].append(tag)
                if label is not None and tag != old:
                    edits[rule]["changed"] += 1
                    edits[rule]["x_changed"] += old == "X"
        for rule in RULES:
            rules[rule].append(current[rule])
    return dict(coverage=dict(coverage), native_seconds=seconds,
                rules={rule: dict(compare(gold, native, rows), **edits[rule])
                       for rule, rows in rules.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pos_cli", "morph_cli", "model", "db", "data", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    card = json.loads((ROOT / "examples/wasm-nlp/models.json").read_text())["ar"]
    if digest(args.model) != card["sha256"] or digest(args.db) != DB_SHA:
        raise ValueError("expected the released Arabic Q8 and pinned proofing database")
    field = gguf.GGUFReader(args.model).fields["pos.upos"]
    tags = field.contents()[4:]
    sources = json.loads(MANIFEST.read_text()) | json.loads(SOURCES.read_text())
    panels = {}
    for name, expected in EXPECTED.items():
        spec = sources[name]
        sentences, _ = inputs(spec, args.data)
        forms = [s.forms for s in sentences]
        gold = [[t if t in POS else None for t in s.tags] for s in sentences]
        lexicon, unknown = candidates(args.morph_cli, args.db, forms)
        result = evaluate(args.pos_cli, args.model, forms, gold, lexicon, tags)
        first = result["rules"][RULES[0]]
        if (first["baseline_correct"], first["tokens"]) != expected:
            raise ValueError(f"{name}: published control does not match")
        panels[name] = dict(result, source=spec, unmapped_morph_pos_types=unknown)
        print(name, {k: v["candidate_correct"] for k, v in result["rules"].items()}, flush=True)
    report = dict(model_sha256=card["sha256"], db_sha256=DB_SHA, benchmarks=panels)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
