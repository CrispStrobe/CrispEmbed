"""Measure predicted multiword expansions on the same held-out surface POS task."""

import argparse
import json
from pathlib import Path
import stanza
from pos_audit import inputs, score, predict, PACKS, MANIFEST


def project(doc, words):
    # Assign all grammatical words within each original surface span by offset.
    groups = [[] for _ in words]
    ends = []
    offset = 0
    for word in words:
        ends.append(offset + len(word))
        offset = ends[-1] + 1
    i = 0
    if len(doc.sentences) != 1:
        return None
    for t in doc.sentences[0].tokens:
        while i < len(words) and t.start_char >= ends[i]:
            i += 1
        if i == len(words) or t.end_char > ends[i]:
            return None
        groups[i].extend(t.words)
    if not all(groups):
        return None
    result = []
    for group in groups:
        ids = {w.id for w in group}
        heads = [w for w in group if w.head not in ids]
        # Never use a gold governor to select a prediction.
        result.append((heads or group)[0].upos)
    return result


def run(args):
    sources = json.loads(MANIFEST.read_text())
    out = {}
    for name in ("padt", "iahlt-knesset", "perdt"):
        source = sources[name]
        lang = source["language"]
        stem = "combined" if lang == "he" else PACKS[name]
        proc = dict(
            tokenize=stem if lang != "he" else "combined_nocharlm",
            mwt=stem,
            pos=PACKS[name] + "_nocharlm",
            lemma=stem + "_nocharlm",
            depparse=stem + "_nocharlm",
        )
        pipe = stanza.Pipeline(
            lang,
            package=None,
            processors=proc,
            tokenize_no_ssplit=True,
            download_method=None,
            verbose=False,
        )
        words, labels, _ = zip(*inputs(source, args.data))
        guesses = []
        for i in range(0, len(words), 32):
            batch = words[i : i + 32]
            docs = pipe.bulk_process([" ".join(row) for row in batch])
            guesses.extend(project(d, row) for d, row in zip(docs, batch, strict=True))
        missing = [i for i, g in enumerate(guesses) if g is None]
        if missing:
            fallback = stanza.Pipeline(
                lang,
                package=None,
                processors={k: proc[k] for k in ("tokenize", "pos")},
                tokenize_pretokenized=True,
                download_method=None,
                verbose=False,
            )
            for i, g in zip(
                missing, predict(fallback, [words[i] for i in missing]), strict=True
            ):
                guesses[i] = g
        out[lang] = dict(
            processors=proc,
            version=stanza.__version__,
            fallback_sentences=len(missing),
            surface=score(labels, guesses),
        )
        print(lang, len(missing), out[lang]["surface"]["accuracy"], flush=True)
        args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    run(parser.parse_args())
