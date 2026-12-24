#!/usr/bin/env python3
"""Score diacritics against a panel of tools/diacritics/panels.py.

  python tools/diacritics/score.py PANEL.txt SYSTEM [SYSTEM ...] [--train TRAIN.txt] [--library LIB] [--json OUT]

A SYSTEM is
  file:PATH          a text with the lines of the panel, marked by any program
  engine:MODEL.gguf  CrispEmbed (--library names libcrispembed-diacritizer)
  lookup             most frequent form of the same letters in TRAIN
  previous           the same, given the word before
  known+MODEL.gguf   lookup, and the engine for words that TRAIN lacks

A word is right if all its marks are. "Marks wrong" counts the letters that
have a mark in the panel; for Hebrew every letter counts. "Without endings"
leaves out the last letter of each word. "Unknown" are words that TRAIN lacks,
"possible" is the share of words whose right form is in TRAIN. In Greek, case
is ignored and a grave counts as an acute. Lines whose letters differ from the
panel are counted as "lines_not_comparable" and not scored.
"""

import argparse
import hashlib
import json
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HEBREW = {*range(0x5B0, 0x5BD), 0x5C1, 0x5C2}
ARABIC = {*range(0x64B, 0x653)}
GREEK = {0x300, 0x301, 0x308, 0x313, 0x314, 0x342, 0x345}
SAME = {0x5BA: 0x5B9, 0x5C7: 0x5B8, 0x300: 0x301}
KEEP = {0x653, 0x654, 0x655}  # part of an Arabic letter
SILENT = {0x640, 0x200C, 0x200D}
UNSCORED = {0x670}  # the small alif, which only some editions write


def marks_of(panel: Path):
    return {"hebrew": HEBREW, "arabic": ARABIC, "greek": GREEK}[panel.stem.split("-")[0]]


def parse(word: str, marks) -> tuple:
    """Letters with their marks: (("a", "marks"), ...)."""
    out = []
    for c in unicodedata.normalize("NFD", word):
        code = SAME.get(ord(c), ord(c))
        if code in marks:
            if out:
                out[-1][1].add(chr(code))
        elif ord(c) in KEEP and out:
            out[-1][0] += c
        elif not unicodedata.combining(c) and code not in SILENT:
            out.append([c.lower() if marks is GREEK else c, set()])
    return tuple((a, "".join(sorted(m))) for a, m in out)


def bare(text: str, marks) -> str:
    drop = marks | {c for c, to in SAME.items() if to in marks} | (UNSCORED if marks is ARABIC else set())
    return unicodedata.normalize("NFC", "".join(c for c in unicodedata.normalize("NFD", text) if ord(c) not in drop))


def key(word: tuple) -> str:
    return "".join(a for a, _ in word)


class Lookup:
    def __init__(self, path: Path, marks) -> None:
        self.words, self.after = defaultdict(Counter), defaultdict(Counter)
        cache = {}
        with path.open(encoding="utf-8") as f:
            for line in f:
                previous = ""
                for w in line.split():
                    if w not in cache:
                        cache[w] = (parse(w, marks),)
                        cache[w] += (key(cache[w][0]),)
                    form, letters = cache[w]
                    self.words[letters][form] += 1
                    self.after[previous, letters][form] += 1
                    previous = letters

    def best(self, letters: str, previous: str | None = None):
        found = self.after.get((previous, letters)) if previous is not None else None
        found = found or self.words.get(letters)
        return found.most_common(1)[0][0] if found else None


def score(gold, system, marks, lookup) -> dict:
    n = Counter()
    for g, s in zip(gold, system, strict=True):
        if [key(w) for w in g] != [key(w) for w in s]:
            n["skipped"] += 1
            continue
        for a, b in zip(g, s):
            wrong = [x != y and (marks is not ARABIC or bool(x)) for (_, x), (_, y) in zip(a, b)]
            n["words"] += 1
            n["right"] += not any(wrong)
            n["inside"] += not any(wrong[:-1])
            n["letters"] += sum(marks is HEBREW and "\u05d0" <= c <= "\u05ea" or bool(x) for c, x in a)
            n["wrong"] += sum(wrong)
            if lookup:
                known = lookup.words.get(key(a))
                n["unknown"] += known is None
                n["unknown_right"] += known is None and not any(wrong)
                n["possible"] += known is not None and a in known
    percent = lambda a, b: round(100 * n[a] / n[b], 2) if n[b] else None  # noqa: E731
    out = {"words": n["words"], "words_right": percent("right", "words"), "words_right_without_endings": percent("inside", "words"),
           "marks_wrong": percent("wrong", "letters"), "lines_not_comparable": n["skipped"]}  # fmt: skip
    if lookup:
        out |= {"unknown": percent("unknown", "words"), "unknown_right": percent("unknown_right", "unknown"), "possible": percent("possible", "words")}
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("panel", type=Path)
    p.add_argument("system", nargs="+")
    p.add_argument("--train", type=Path)
    p.add_argument("--library")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--json", type=Path, help="add the results to this file")
    a = p.parse_args()
    marks = marks_of(a.panel)
    lines = a.panel.read_text(encoding="utf-8").splitlines()
    gold = [[parse(w, marks) for w in line.split()] for line in lines]
    lookup = Lookup(a.train, marks) if a.train else None
    results = {}
    for name in a.system:
        start = time.perf_counter()
        about = {}
        if name.startswith("file:"):
            path = Path(name[5:])
            out = [[parse(w, marks) for w in line.split()] for line in path.read_text(encoding="utf-8").splitlines()]
        elif name in ("lookup", "previous"):
            out = []
            for g in gold:
                keys = [key(w) for w in g]
                out.append([
                    lookup.best(k, (keys[i - 1] if i else "") if name == "previous" else None) or tuple((c, "") for c, _ in g[i])
                    for i, k in enumerate(keys)
                ])  # fmt: skip
        else:
            from engine import Diacritizer

            model = name.split(":" if name.startswith("engine:") else "+", 1)[1]
            about["model_sha256"] = hashlib.sha256(Path(model).read_bytes()).hexdigest()
            engine = Diacritizer(a.library, model, a.threads)
            out = []
            for line in lines:
                plain = bare(line, marks)
                marked = engine.restore(plain)
                assert bare(marked, marks) == plain, "the letters changed"
                out.append([parse(w, marks) for w in marked.split()])
            engine.close()
            if name.startswith("known+"):
                out = [[lookup.best(key(w)) or w for w in line] for line in out]
            name = name.replace(model, Path(model).stem)
        about |= score(gold, out, marks, lookup)
        about["seconds"] = round(time.perf_counter() - start, 1)
        results[Path(name).name if name.startswith("file:") else name] = about
        print(a.panel.stem, name, json.dumps(about), flush=True)
    if a.json:
        everything = json.loads(a.json.read_text()) if a.json.exists() else {}
        everything.setdefault(a.panel.stem, {}).update(results)
        a.json.write_text(json.dumps(everything, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
