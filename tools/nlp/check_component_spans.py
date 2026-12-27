"""Cold-start the native span modes and compare every unchanged panel span."""

import argparse
from pathlib import Path
import subprocess

from eval_spans import parse_spans
from report_context import baseline
from report_refinement import check, digest


def compare(surface, pieces):
    starts = {a: (b, tag) for a, b, tag in pieces}
    unchanged = split = 0
    for start, stop, tag in surface:
        cursor = start
        while cursor < stop:
            check(cursor in starts, "component gap")
            end, predicted = starts.pop(cursor)
            check(cursor < end <= stop, "component outside surface")
            if cursor == start and end == stop:
                check(predicted == tag, "unchanged surface changed tag")
                unchanged += 1
            if cursor == start and end < stop:
                split += 1
            cursor = end
    check(not starts, "extra components")
    return unchanged, split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "arabic_nlp"
    for lang in ("ar", "he", "fa", "grc", "la"):
        model = Path(f"baseline/{lang}.gguf")
        check(digest(model) == baseline(lang)["paired"]["sha256"]["candidate"], "wrong release")
        panel = root / ("panel.txt" if lang == "ar" else f"panel-{lang}.txt")
        texts = [row for row in panel.read_text(encoding="utf-8").splitlines() if row.strip()]
        if lang == "ar":
            texts.insert(0, "وقال الفيلسوف إن العقل جوهر.")
        payload = ("\n".join(texts) + "\n").encode()
        # Separate processes catch uninitialized CPU lookup tables on the POS-only path.
        outputs = [subprocess.check_output([args.binary, model, lang, mode], input=payload)
                   .decode().splitlines() for mode in ("--spans", "--component-spans")]
        unchanged = split = 0
        for text, before, after in zip(texts, *outputs, strict=True):
            a, b = compare(parse_spans(before, text), parse_spans(after, text))
            unchanged += a
            split += b
        check(unchanged > 0 and (lang != "ar" or split > 0), "empty panel or missing splits")
        print(lang, unchanged, split, flush=True)


if __name__ == "__main__":
    main()
