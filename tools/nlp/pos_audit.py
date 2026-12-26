"""Evaluation only. Compare projected surface POS and gold word segmentation."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

from prepare_ud import MANIFEST, POS, blocks, read_pinned, surface

PACKS = {
    "padt": "padt",
    "iahlt-knesset": "iahltknesset",
    "ittb": "ittb",
    "perseus": "perseus",
    "perdt": "perdt",
}


def inputs(source, data):
    conllu = read_pinned(data, source["splits"]["test"])[".conllu"]
    for rows in blocks(conllu):
        item = surface(rows, None, Counter())
        if item is None:
            continue
        words, labels = item
        multi = set()
        index = 0
        stop = 0
        parts = []
        for row in rows:
            token = row[0]
            if "-" in token:
                stop = int(token.split("-")[1])
                multi.add(index)
                index += 1
            elif token.isdecimal():
                parts.append((row[1], row[3]))
                if int(token) > stop:
                    index += 1
        assert index == len(words)
        yield (
            words,
            [
                (POS[y[0]] if y[0] != -100 else None, i in multi)
                for i, y in enumerate(labels)
            ],
            parts,
        )


def score(labels, outputs):
    counts = Counter()
    errors = Counter()
    for gold, pred in zip(labels, outputs, strict=True):
        for (tag, compound), guess in zip(gold, pred, strict=True):
            if tag is None:
                continue
            for key in (
                "all",
                "multi" if compound else "single",
                "punct" if tag == "PUNCT" else "lexical",
            ):
                counts[key] += 1
                counts[key + "_hits"] += int(tag == guess)
            if tag != guess:
                errors[tag + "→" + guess] += 1
    return dict(
        counts=counts,
        accuracy={
            k: counts[k + "_hits"] / counts[k]
            for k in ("all", "single", "multi", "lexical")
            if counts[k]
        },
        errors=errors.most_common(10),
    )


def predict(pipe, batches):
    for i in range(0, len(batches), 64):
        batch = batches[i : i + 64]
        doc = pipe(list(batch))
        for words, s in zip(batch, doc.sentences, strict=True):
            if [w.text for w in s.words] != words:
                raise ValueError("token boundaries differ")
            yield [w.upos for w in s.words]


def run(args):
    sources = json.loads(MANIFEST.read_text())
    out = {}
    for name, pack in PACKS.items():
        source = sources[name]
        lang = source["language"]
        words, labels, parts = zip(*inputs(source, args.data))
        if args.native:
            (model,) = list(args.models.rglob(lang + "_v2_md-q8_0.gguf"))
            payload = "".join(" ".join(row) + "\n" for row in words)
            lines = subprocess.check_output(
                [args.native, model, lang], input=payload, text=True
            ).splitlines()
            result = {
                "surface": score(
                    labels,
                    ([w.partition("/")[0] for w in row.split()] for row in lines),
                )
            }
        else:
            import stanza

            proc = {
                "tokenize": "combined_nocharlm" if lang == "he" else pack,
                "pos": pack + "_nocharlm",
            }
            pipe = stanza.Pipeline(
                lang,
                package=None,
                processors=proc,
                tokenize_pretokenized=True,
                download_method=None,
                verbose=False,
            )
            result = {
                "processors": proc,
                "version": stanza.__version__,
                "surface": score(labels, predict(pipe, words)),
            }
            segmented = [[t for t, _ in row] for row in parts]
            tags = [[(p if p in POS else None, False) for _, p in row] for row in parts]
            result["gold_words"] = score(tags, predict(pipe, segmented))
        print(lang, result["surface"]["accuracy"], flush=True)
        out[lang] = result
        args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--models", type=Path, default=Path("models"))
    run(parser.parse_args())
