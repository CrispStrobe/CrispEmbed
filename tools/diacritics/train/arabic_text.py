"""Text and mark conventions shared by the Arabic training recipes."""
from pathlib import Path
import re

SOURCES = Path(__file__).with_name("arabic_sources.json")
EXTENSION = SOURCES.with_name("arabic_extension.json")
LETTERS = "ابتثجحخدذرزسشصضطظعغفقكلمنهوىيءآأؤإئة"
IDS = {c: i + 1 for i, c in enumerate(" " + LETTERS)}
VOWELS = ["", "َ", "ُ", "ِ", "ْ", "ً", "ٌ", "ٍ"]
LABELS = VOWELS + ["ّ" + d for d in VOWELS if d != "ْ"]
WORD = re.compile("[" + LETTERS + "ً-ْٰ]+")
LETTER = re.compile("([" + LETTERS + "])([ً-ْٰ]*)")
WINDOW = 128


def words(text):
    for w in WORD.findall(text.replace("ٱ", "ا")):
        chars = LETTER.findall(w)
        if not chars:
            continue
        def mark(d):
            v = d.replace("ّ", "").replace("ٰ", "")
            d = ("ّ" if "ّ" in d else "") + v
            return LABELS.index(d) if d in LABELS else -100
        yield "".join(c for c, _ in chars), [mark(d) for _, d in chars]


def keys(row):
    plain = " ".join(w for w, _ in row).translate(str.maketrans("أآإى", "اااي"))
    seq = plain.split()
    return {plain} | {" ".join(seq[i:i+8]) for i in range(len(seq)-7)}
