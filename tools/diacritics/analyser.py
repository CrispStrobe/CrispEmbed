"""Does the Arabic word analyser know which reading of a doubtful word is right? (lane DIA-08)

    analyser.py --library libcrispembed-diacritizer.so --model ichkil-q8_0.gguf \\
        --analyser libcrispembed-ar-morph.so --database camel_morph_msa_v1.0.proofing.cmorph \\
        --test arabic-news.txt arabic-classical.txt arabic-wikinews.txt

For the doubtful words of each text, prints how many are read wrong and

    switched  taking another reading of the model if the analyser knows that and not
              the first: words gained and lost
    first 2   wrong words whose right reading is among the first two others, in the
              order of the model, and with those first that the analyser knows
    kept      others that the analyser knows, and how many right ones are among them

The database: https://huggingface.co/cstr/camel-morph-msa-v1.0 (CC BY 4.0). It is
of today's Arabic. The results are in docs/diacritics.md.
"""

import argparse
import ctypes as C
import hashlib
import json
import random
import unicodedata
from collections import Counter
from pathlib import Path

import score
from certainty import WORD
from engine import Diacritizer

FATHA, DAMMA, KASRA, SHADDA, SUKUN = "\u064e", "\u064f", "\u0650", "\u0651", "\u0652"
FATHATAN, ENDINGS = "\u064b", set("\u064b\u064c\u064d\u064e\u064f\u0650")
SUN = "تثدذرزسشصضطظلن"
LONG = {"ا": FATHA, "ى": FATHA, "ي": KASRA, "و": DAMMA}


def plain(word: str, ending: bool = True) -> str:
    """Only the marks that tell words apart, as writers leave out others that follow from the letters."""
    out = []
    for c in unicodedata.normalize("NFD", word).replace("ٱ", "ا"):
        if c in SUKUN + "\u0670\u06e1\u0640":
            continue
        if ord(c) in score.ARABIC and out:
            out[-1][1].add(c)
        elif ord(c) in score.KEEP and out:
            out[-1][0] += c
        elif not unicodedata.combining(c):
            out.append([c, set()])
    for i, (c, m) in enumerate(out):
        after = out[i + 1] if i + 1 < len(out) else ("", set())
        if c == "ا":
            m.clear()
        if not after[1]:
            m.discard(LONG.get(after[0]))
        if after[0] == "ة":
            m.discard(FATHA)
        if c in SUN and i > 1 and out[i - 1][0] == "ل" and not out[i - 1][1] and out[i - 2][0] == "ا":
            m.discard(SHADDA)
        # The helping vowel of the article: الِاتحاد or الاِتحاد.
        if c == "ل" and after[0] == "ا" and 0 < i <= 2:
            m.discard(KASRA)
        if c == "ى" or after[0] == "ا" and i + 2 == len(out):
            m.discard(FATHATAN)
    if not ending and out:
        out[-2 if len(out) > 1 and out[-1][0] == "ا" else -1][1].difference_update(ENDINGS)
    return "".join(c + "".join(sorted(m)) for c, m in out)


class Analyser:
    def __init__(self, library: str, database: Path) -> None:
        lib = self.lib = C.CDLL(library)
        lib.crispembed_ar_morph_open_db.restype = C.c_void_p
        lib.crispembed_ar_morph_open_db.argtypes = [C.c_char_p, C.c_char_p, C.c_int, C.c_char_p, C.c_size_t]
        lib.crispembed_ar_morph_analyze.argtypes = [
            C.c_void_p, C.c_char_p, C.c_size_t, C.POINTER(C.c_void_p), C.POINTER(C.c_size_t), C.c_char_p, C.c_size_t,
        ]  # fmt: skip
        lib.crispembed_ar_morph_string_free.argtypes = [C.c_void_p]
        self.error, self.cache = C.create_string_buffer(300), {}
        digest = hashlib.sha256(database.read_bytes()).hexdigest().encode()
        self.data = lib.crispembed_ar_morph_open_db(str(database).encode(), digest, 0, self.error, 300)
        if not self.data:
            raise RuntimeError(self.error.value.decode())

    def stems(self, word: str) -> set:
        """What the analyser knows the letters of [word] to be, without endings."""
        if word not in self.cache:
            json_text, size, raw = C.c_void_p(), C.c_size_t(), word.encode()
            status = self.lib.crispembed_ar_morph_analyze(
                self.data, raw, len(raw), C.byref(json_text), C.byref(size), self.error, 300
            )
            found = []
            if not status:
                found = json.loads(C.string_at(json_text, size.value))
                self.lib.crispembed_ar_morph_string_free(json_text)
            self.cache[word] = {plain(a["diac"], False) for a in found}
        return self.cache[word]


def right(gold: str, read: str) -> bool:
    a, b = score.parse(gold, score.ARABIC), score.parse(read, score.ARABIC)
    return len(a) == len(b) and all(not x or x == y for (_, x), (_, y) in zip(a, b))


def compare(engine: Diacritizer, analyser: Analyser, path: Path, limit: int) -> Counter:
    lines = [x for x in path.read_text(encoding="utf-8").splitlines() if len(x.split()) > 2]
    random.Random(7).shuffle(lines)
    n = Counter()
    for line in lines:
        if n["words"] >= limit:
            break
        text = score.bare(line, score.ARABIC)
        words = {place: rest for place, *rest in engine.words(text, 0, 0.8, 4)[1]}
        gold, found = WORD.findall(line), list(WORD.finditer(text))
        if len(gold) != len(found):
            continue
        for g, m in zip(gold, found):
            place = len(text[: m.start()].encode()), len(text[: m.end()].encode())
            if place not in words:
                continue
            certainty, shown, others = words[place]
            ok = right(g, shown)
            n["words"] += 1
            n["right"] += ok
            if certainty >= 0.8:
                continue
            n["doubtful"] += 1
            n["doubtful, wrong"] += not ok
            known = analyser.stems(m[0])
            kept = [o for o in others if plain(o, False) in known]
            n["others"] += len(others)
            n["others kept"] += len(kept)
            if known and kept and plain(shown, False) not in known:
                n["switched, gained"] += not ok and right(g, kept[0])
                n["switched, lost"] += ok and not right(g, kept[0])
            if not ok:
                order = kept + [o for o in others if o not in kept]
                n["right among others"] += any(right(g, o) for o in others)
                n["right among kept"] += any(right(g, o) for o in kept)
                n["first 2, model"] += any(right(g, o) for o in others[:2])
                n["first 2, known first"] += any(right(g, o) for o in order[:2])
    return n


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--library", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--analyser", required=True)
    p.add_argument("--database", required=True, type=Path)
    p.add_argument("--test", required=True, nargs="+", type=Path)
    p.add_argument("--words", type=int, default=3000, help="words of each text (default: 3000)")
    a = p.parse_args()
    engine, analyser = Diacritizer(a.library, a.model), Analyser(a.analyser, a.database)
    for path in a.test:
        print(path.stem, json.dumps(compare(engine, analyser, path, a.words)), flush=True)
    engine.close()


if __name__ == "__main__":
    main()
