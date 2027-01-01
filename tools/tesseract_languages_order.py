"""Measure visual vs logical order on frozen Hebrew and Persian line recognitions."""
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "tests/results/ocr-portfolio/tesseract/languages"
ALPHABETS = {"heb": "[א-ת]+", "fas": "[ء-غف-يپچژکگی]+"}
INTEGER = r"(?:[0-9]+|[۰-۹]+|[٠-٩]+)"
NUMBER = r"(?:[0-9]+(?:[.:/][0-9]+)?|[۰-۹]+(?:[.:/][۰-۹]+)?|[٠-٩]+(?:[.:/][٠-٩]+)?)"


def logical_candidate(visual, language, *, integers_only=False):
    """Only unmarked words, optionally one isolated number. Return None on ambiguity."""
    words = visual.split(" ")
    letters = ALPHABETS[language]
    numeric = 0
    logical = []
    for word in reversed(words):
        if re.fullmatch(letters, word):
            logical.append(word[::-1])
        elif re.fullmatch(INTEGER if integers_only else NUMBER, word):
            logical.append(word)
            numeric += 1
        else:
            return None
    if numeric > 1 or numeric == len(words):
        return None
    return " ".join(logical)


def native_candidate(visual, language, *, initial_prose=False):
    """Current opt-in behavior. Keep the earlier numeric oracle for frozen receipts."""
    allowed = r"[א-ת .,?]+" if initial_prose else r"[א-ת .,?!:;]+"
    if (language == "heb" and visual == visual.strip(" ")
            and re.fullmatch(allowed, visual) and re.search("[א-ת]", visual)):
        return visual[::-1]
    return logical_candidate(visual, language)


def compare(report):
    result = {}
    for language in ALPHABETS:
        lines = report["models"][language]["lines"]
        result[language] = {}
        for precision in ("f32", "f16"):
            readings = []
            for line in lines:
                raw = line["native"][precision]["text"]
                if not raw:
                    raise ValueError(f"Missing native {language} {precision} transcript")
                candidate = logical_candidate(raw, language)
                readings.append(dict(raw=raw, candidate=candidate, truth=line["truth"],
                                     exact_before=raw == line["truth"],
                                     exact_after=(raw if candidate is None else candidate) == line["truth"]))
            result[language][precision] = readings
    return result


if __name__ == "__main__":
    print(json.dumps(compare(json.loads((PANEL / "report.json").read_text())), ensure_ascii=False, indent=2))
