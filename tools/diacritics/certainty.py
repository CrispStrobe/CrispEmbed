"""How often a word is right by how sure the model is of it (lane DIA-08).

    certainty.py --library libcrispembed.so --model ichkil-q8_0.gguf \\
        --fit arabic-wikinews.txt --test arabic-news.txt arabic-classical.txt

Takes two measures: the product over the letters of a word, and its least certain
letter. Both are turned into the share of right words with the texts to fit, and
tried on the others. Prints for each text

    ranked    how often a right word has a higher value than a wrong one
    shown     the share of the words below the limit, as the model says it (raw)
              and as it was measured (fitted)
    wrong     the share of wrong words among those shown
    caught    the share of all wrong words that are shown
    off       how far the values are from the share of right words, on average

A text is a file as panels.py writes it; its name begins with the language.
"""

import argparse
import json
import random
import re
from bisect import bisect_left, bisect_right
from pathlib import Path

import score
from engine import Diacritizer

WORD = re.compile(r"[^\s\u05be\-]+")


def words(engine: Diacritizer, path: Path, limit: int) -> list:
    """(product, least certain letter, wrong) of each word of some lines."""
    marks = score.marks_of(path)
    lines = [x for x in path.read_text(encoding="utf-8").splitlines() if len(x.split()) > 2]
    random.Random(7).shuffle(lines)
    out = []
    for line in lines:
        if len(out) >= limit:
            break
        text, letters = engine.read(score.bare(line, marks))
        gold, read = WORD.findall(line), list(WORD.finditer(text))
        if len(gold) != len(read):
            continue
        at = done = i = 0
        for g, m in zip(gold, read):
            done += len(text[at : m.end()].encode())
            at, product, weakest, some = m.end(), 1.0, 1.0, False
            while i < len(letters) and letters[i][0] < done:
                product, weakest, some = product * letters[i][1], min(weakest, letters[i][1]), True
                i += 1
            if some:
                a, b = score.parse(g, marks), score.parse(m[0], marks)
                wrong = len(a) != len(b) or any(x != y and (marks is not score.ARABIC or bool(x)) for (_, x), (_, y) in zip(a, b))
                out.append((product, weakest, wrong))
    return out


def fit(values: list, parts=(0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1)) -> list:
    """(value, share right) of parts of the words, both rising."""
    values, out = sorted(values), []
    for a, b in zip(parts, parts[1:]):
        some = values[round(a * len(values)) : round(b * len(values))]
        right = (sum(not w for _, w in some) + 0.5) / (len(some) + 1)
        x = sum(v for v, _ in some) / len(some)
        if not out or x > out[-1][0]:
            out.append((x, max(right, out[-1][1] if out else 0)))
    return out


def apply(knots: list, v: float) -> float:
    i = bisect_left(knots, (v,))
    if i in (0, len(knots)):
        return knots[min(i, len(knots) - 1)][1]
    (x, y), (x2, y2) = knots[i - 1], knots[i]
    return y + (y2 - y) * (v - x) / (x2 - x)


def ranked(values: list) -> float:
    right = sorted(v for v, w in values if not w)
    wrong = [v for v, w in values if w]
    above = sum(len(right) - (bisect_left(right, v) + bisect_right(right, v)) / 2 for v in wrong)
    return above / (len(right) * len(wrong))


def shown(values: list, limit: float) -> dict:
    some, errors = [w for v, w in values if v < limit], sum(w for _, w in values)
    bins: dict = {}
    for v, w in values:
        bins.setdefault(min(int(v * 10), 9), []).append(v - (not w))
    percent = lambda a, b: round(100 * a / b, 1) if b else None  # noqa: E731
    return {
        "shown": percent(len(some), len(values)),
        "wrong": percent(sum(some), len(some)),
        "caught": percent(sum(some), errors),
        "off": round(100 * sum(abs(sum(b)) for b in bins.values()) / len(values), 1),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--library", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--fit", type=Path, nargs="+", required=True)
    p.add_argument("--test", type=Path, nargs="+", required=True)
    p.add_argument("--words", type=int, default=9000, help="of each text (default: 9000)")
    p.add_argument("--limit", type=float, default=0.9)
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    engine = Diacritizer(a.library, a.model)
    seen = [w for path in a.fit for w in words(engine, path, a.words)]
    tests = {path.stem: words(engine, path, a.words) for path in a.test}
    result: dict = {"model": Path(a.model).name, "fitted_on": [x.stem for x in a.fit], "limit": a.limit}
    for k, name in enumerate(("product", "weakest")):
        knots = fit([(w[k], w[2]) for w in seen])
        result[name] = {"measured": [[round(x, 3), round(y, 2)] for x, y in knots]}
        for text, some in tests.items():
            raw = [(w[k], w[2]) for w in some]
            result[name][text] = {
                "words": len(raw),
                "right": round(100 * sum(not w for _, w in raw) / len(raw), 1),
                "ranked": round(ranked(raw), 3),
                "raw": shown(raw, a.limit),
                "fitted": shown([(apply(knots, v), w) for v, w in raw], a.limit),
            }
    text = json.dumps(result, indent=1)
    print(text)
    if a.json:
        a.json.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
