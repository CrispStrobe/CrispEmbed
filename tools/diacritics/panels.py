#!/usr/bin/env python3
"""Write the texts that diacritics are measured on, from pinned sources.

  python tools/diacritics/panels.py OUT [--sources FOLDER] [--only hebrew,arabic,van-dyck,greek] [--freeze]

One passage a line, with its marks. The texts are not in this repository; their
hashes are, in tests/results/diacritics/panels.json, and a panel with another
hash is an error. --freeze writes that file. Sources are cloned into FOLDER
(default OUT/sources) at the commit named below.

  hebrew-bible-{train,dev,test}   Leningrad Codex, qere read, no accents or meteg
  hebrew-mishnah-{train,dev,test} the edition after the Kaufmann manuscript, public domain
  hebrew-rashi, hebrew-yerushalmi commentary and Talmud, for tests only: no line of them is trained on
  hebrew-rashi-{train,dev}, hebrew-yerushalmi-{train,dev}  the other books and tractates of these editions
  hebrew-{aggadah,legends}-{train,dev}  pointed prose, only with --only ben-yehuda; needs pyarrow
  hebrew-{metsudah,prose}-{train,dev}  rabbinic and later prose and prayers, only with --only later
  arabic-{news,wikinews,classical,quran}
  arabic-vandyck                  Ruth, Proverbs, Jonah, Mark and Ephesians of 1865, public domain, not from Tashkeela
  greek-{train,test}              Perseus (CC BY-SA 4.0); the test authors are not in train
  greek-dev                       small authors in Perseus that are not in greek-test
  greek-text                      Perseus with punctuation, without the authors of both

Do not train on arabic-classical: it comes from Tashkeela (GPL-2.0).
"""

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

FROZEN = Path(__file__).resolve().parents[2] / "tests/results/diacritics/panels.json"

REPOSITORIES = {
    "morphhb": ("https://github.com/openscriptures/morphhb", "db6c5c9b46b8f39346f10915ddb1a70dcd429901"),
    "catt": ("https://github.com/abjadai/catt", "8d5330499feb85f6625e6af632141ed2ed6065fd"),
    "canonical-greekLit": ("https://github.com/PerseusDL/canonical-greekLit", "7d430e754771db61a4ae6dc3e79965bf937623e9"),
}
FILES = {
    "fadel_test.txt": ("https://raw.githubusercontent.com/AliOsm/arabic-text-diacritization/master/dataset/test.txt", "4e851ff836f0a178abb15d9f4a8bcf92748b77cc0d67030d9fae2fbe698baa12"),
    "quran.json": ("https://cdn.jsdelivr.net/npm/quran-json@3.1.2/dist/quran.json", "d8a8adff387f60ce3ff7dbe3238dd9b27120bfe29d8fcb07ad2e89cad37cefd4"),
}
HEBREW_TEST = ("Ruth", "Jonah", "Mal", "Eccl", "Isa")
HEBREW_DEV = ("Judg", "Hos", "Lam", "Ezra")
# One tractate of each order.
# eBible.org builds its archive anew from time to time, so each book has its hash.
VAN_DYCK = ("https://ebible.org/Scriptures/arb-vd_usfm.zip", {
    "09-RUTarb-vd.usfm": "d65cf85f07373c951ac42f61282cffd54fb90247133605d509ad08c25c24f42f",
    "21-PROarb-vd.usfm": "35b97766ecd7a7eba3c4e2ec27037fafbbc02c63ffe6d0d9e8c935c48bcb0a4c",
    "33-JONarb-vd.usfm": "8d401e2755fc1012895f9c0072e58ad4114bab222cf3e65dda7ef7f9cd57b9ad",
    "71-MRKarb-vd.usfm": "8246b899fcd2ec22de1211533a7a8d5308554fdec013e58ead30b52d69a7a4a6",
    "79-EPHarb-vd.usfm": "d9c8d418371e8fedca4529ad39b7b065415c27eaaea6bb21912dcf51873ac529",
})  # fmt: skip
MISHNAH = FROZEN.with_name("mishnah-sources.json")
RABBINIC = FROZEN.with_name("rabbinic-sources.json")
MISHNAH_TEST = ("Berakhot", "Sukkah", "Sotah", "Makkot", "Tamid", "Yadayim")
MISHNAH_DEV = ("Bikkurim", "Megillah", "Horayot", "Keritot")

nfc = lambda s: unicodedata.normalize("NFC", s)  # noqa: E731
nfd = lambda s: unicodedata.normalize("NFD", s)  # noqa: E731


def repository(folder: Path, name: str) -> Path:
    url, commit = REPOSITORIES[name]
    path = folder / name
    git = lambda *a: subprocess.run(["git", "-C", str(path), *a], check=True, capture_output=True, text=True).stdout  # noqa: E731
    if not path.exists():
        path.mkdir(parents=True)
        git("init", "-q")
        git("fetch", "-q", "--depth", "1", url, commit)
        git("checkout", "-q", "FETCH_HEAD")
    assert git("rev-parse", "HEAD").strip() == commit, f"{path} is at another commit"
    return path


def file(folder: Path, name: str) -> Path:
    url, sha256 = FILES[name]
    path = folder / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url) as r:
            path.write_bytes(r.read())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha256, f"{path} has another hash"
    return path


OSIS = "{http://www.bibletechnologies.net/2003/OSIS/namespace}"


def hebrew_word(w: str) -> str:
    w = re.sub("[\u0591-\u05af\u05bd-\u05c0\u05c3-\u05c6\u034f\u200c\u200d/]", "", nfd(w))
    return nfc(w.replace("\u05ba", "\u05b9").replace("\u05c7", "\u05b8"))


def hebrew(folder: Path):
    root = repository(folder, "morphhb") / "wlc"
    books = sorted(p.stem for p in root.glob("*.xml") if p.stem != "VerseMap")

    def verses(book):
        for verse in ET.parse(root / f"{book}.xml").iter(OSIS + "verse"):
            words = []
            for e in verse:
                if e.tag == OSIS + "w" and e.get("type") != "x-ketiv":
                    words.append("".join(e.itertext()))
                elif e.tag == OSIS + "note" and e.get("type") == "variant":
                    for reading in e.iter(OSIS + "rdg"):
                        if reading.get("type") == "x-qere":
                            words += ["".join(w.itertext()) for w in reading.iter(OSIS + "w")]
            words = [w for w in map(hebrew_word, words) if re.search("[\u05d0-\u05ea]", w)]
            if words:
                yield " ".join(words)

    held = {*HEBREW_TEST, *HEBREW_DEV}
    assert held < set(books)
    yield "hebrew-bible-test", [v for b in HEBREW_TEST for v in verses(b)]
    yield "hebrew-bible-dev", [v for b in HEBREW_DEV for v in verses(b)]
    yield "hebrew-bible-train", [v for b in books if b not in held for v in verses(b)]

    parts = {"test": [], "dev": [], "train": []}
    source = json.loads(MISHNAH.read_text(encoding="utf-8"))
    for name, md5 in source["md5"].items():
        tractate, order = name.split(" | ")
        path = folder / "mishnah" / f"{tractate}.json"
        sefaria(source["bucket"] + urllib.parse.quote(source["path"].format(order=order, tractate=tractate)), path, md5)
        short = tractate.removeprefix("Mishnah ")
        part = "test" if short in MISHNAH_TEST else "dev" if short in MISHNAH_DEV else "train"
        for chapter in json.loads(path.read_text(encoding="utf-8"))["text"]:
            for text in chapter:
                # Numbers, and the references to the Bible in brackets, are the editor's.
                text = re.sub(r"<small>.*?</small>|\([^)]*\)|<[^>]+>", " ", text, flags=re.S)
                words = [hebrew_word(w) for w in re.findall("[\u0591-\u05bd\u05bf-\u05c2\u05c4-\u05c7\u05d0-\u05ea]+", nfd(text))]
                # A few words are abbreviated or not pointed.
                words = [w for w in words if re.search("[\u05d0-\u05ea]", w)]
                if words:
                    parts[part].append(" ".join(words))
    for part, lines in parts.items():
        yield f"hebrew-mishnah-{part}", lines
    yield from rabbinic(folder)


def pointed_runs(folder: Path, source: dict, panel: str) -> dict[str, list[str]]:
    """The runs of three or more pointed words in each work of `panel`."""
    works = {}
    for name, md5 in source[panel]["md5"].items():
        path = folder / "rabbinic" / f"{name.split('/')[-3]}.json"
        sefaria(source["bucket"] + urllib.parse.quote(name), path, md5)
        runs = []
        for text in passages(json.loads(path.read_text(encoding="utf-8"))["text"]):
            # Rashi quotes the Bible in bold, and the Talmud the Mishnah.
            if panel.startswith("hebrew-yerushalmi") and re.match(r"\s*(<[^>]+>\s*)*משנה", text):
                continue
            text = re.sub(r"<b>.*?</b>|<sup.*?</sup>|<i class=.footnote.>.*?</i>|<small>.*?</small>", " ", text, flags=re.S)
            text = re.sub(r"\([^)]*\)|\[[^\]]*\]|<[^>]+>|&\w+;", " ", text, flags=re.S)
            for sentence in re.split(r"[.:?!;]\s", text):
                run = []
                for w in re.findall("[\u0591-\u05bd\u05bf-\u05c2\u05c4-\u05c7\u05d0-\u05ea\"'\u05f3\u05f4]+", nfd(sentence)):
                    w = hebrew_word(w)
                    # Abbreviations and words without points say nothing.
                    if re.search("[\"'\u05f3\u05f4]", w) or not re.search("[\u05b0-\u05bc]", w) and len(w) > 1:
                        runs.append(run)
                        run = []
                    elif re.search("[\u05d0-\u05ea]", w):
                        run.append(w)
                runs.append(run)
        works[name] = [" ".join(r) for r in runs if len(r) > 2]
    return works


def rabbinic(folder: Path):
    """About 6,000 words of each text to test, and to train on the other books
    and tractates, but for the last fiftieth of each, which chooses the epoch."""
    source = json.loads(RABBINIC.read_text(encoding="utf-8"))
    for panel in ("hebrew-rashi", "hebrew-yerushalmi"):
        runs = [r for work in pointed_runs(folder, source, panel).values() for r in work]
        random.Random(1).shuffle(runs)
        lines, words = [], 0
        while words < 6000:
            lines.append(runs[len(lines)])
            words += len(lines[-1].split())
        yield panel, lines
    for panel in ("hebrew-rashi", "hebrew-yerushalmi"):
        works = list(pointed_runs(folder, source, f"{panel}-train").values())
        yield f"{panel}-train", [r for w in works for r in w[: -(len(w) // 50)]]
        yield f"{panel}-dev", [r for w in works for r in w[-(len(w) // 50) :]]


BEN_YEHUDA = "https://huggingface.co/datasets/NHLOCAL/project-ben-yehuda/resolve/1cb2a55556ac26e9a8c5b71d7b569fdb50c41e7f/data/"
BEN_YEHUDA_FILES = {
    "pby_dataset-part-00004.parquet": "144eb36b4bec444a5eddb6d5f2ac29bf756298adc335c2d7e88154d4efe7d07f",
    "pby_dataset-part-00005.parquet": "93aa1772fc38b95f6d72867ff5043e98d191082167d17dcb02edca7f23127eb6",
    "pby_dataset-part-00009.parquet": "308b999660ce7602d393af82b976aa3764f1a676132976e4e40166a500b4323f",
    "pby_dataset-part-00010.parquet": "a4658beb7ccb67c3ae5aa672e0d07ffa44e63ef09010ffbcfa90441750e974d6",
}
# Numbers in the catalogue of Project Ben-Yehuda. Those who edited them are named and
# died more than seventy years ago.
BEN_YEHUDA_WORKS = {
    # Sefer HaAggadah by H. N. Bialik (1934) and Y. H. Ravnitzky (1944)
    "hebrew-aggadah": ("19690", "20104", "20266", "21166", "22661", "23825"),
    # All the legends of Israel by I. B. Levner (1916), Tales of old by Ze'ev Yavetz (1924),
    # When Israel went out of Egypt by S. Ben-Zion (1932), Children of Arabia 1-2 by
    # Yosef Meyuhas (1942), History of the people of Israel by A. S. Rabinovitz (1945)
    "hebrew-legends": (
        "21170", "22443", "50385", "11438", "11351", "11352",
        "57642", "57643", "57644", "57646", "57653", "57654", "57655", "57656", "57657", "57658",
    ),
}  # fmt: skip
ABBREVIATED = "[\"'\u05f3\u05f4]"


def fives(words) -> set[str]:
    """Each five words in a row, without points."""
    words = [re.sub("[\u0591-\u05c7]", "", nfd(w)) for w in words]
    return {" ".join(words[i : i + 5]) for i in range(len(words) - 4)}


def held_out(folder: Path) -> set[str]:
    """What texts to test or to choose the epoch have, so that no training text shares it."""
    held = set()
    for name, lines in hebrew(folder):
        if not name.endswith("-train"):
            for line in lines:
                held |= fives(line.split())
    source = json.loads(RABBINIC.read_text(encoding="utf-8"))
    for panel in ("hebrew-rashi", "hebrew-yerushalmi"):
        for runs in pointed_runs(folder, source, panel).values():
            for run in runs:
                held |= fives(run.split())
    return held


def printed_runs(text: str) -> list[list[str]]:
    """The runs of pointed words in a text of Project Ben-Yehuda."""
    # Digits stand for notes, and brackets have the sources.
    text = re.sub(r"\([^()]*\)|\[[^\[\]]*\]", " ", re.sub("[0-9]+", "", text), flags=re.S).replace("\u05be", " ")
    runs = []
    for sentence in re.split(r"[.:?!;]\s|\n|\u2013|\u2026", text):
        run = []
        for w in re.findall("[\u0591-\u05bd\u05bf-\u05c2\u05c4-\u05c7\u05d0-\u05ea\"'\u05f3\u05f4]+", nfd(sentence)):
            w = hebrew_word(w.strip('"\u05f4').lstrip("'"))
            if not w:
                continue
            # Abbreviations, words without points, and points without a letter.
            if re.search(ABBREVIATED, w) or not re.match("[\u05d0-\u05ea]", w) or not re.search("[\u05b0-\u05bc]", w) and len(w) > 1:
                runs.append(run)
                run = []
            else:
                run.append(w)
        runs.append(run)
    return runs


def ben_yehuda(folder: Path):
    """Pointed prose: rabbinic legends, and books that retell them or Jewish history.
    Runs that have five words in a row in common with a text to test or to choose the
    epoch are left out. `hebrew` has to be written into the same sources before."""
    import pyarrow.parquet as parquet

    held = held_out(folder)
    texts, wanted = {}, {w for works in BEN_YEHUDA_WORKS.values() for w in works}
    for name, digest in BEN_YEHUDA_FILES.items():
        path = folder / "ben-yehuda" / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(BEN_YEHUDA + name, path)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"{path} has another hash"
        for batch in parquet.ParquetFile(path).iter_batches(500):
            texts |= {w["metadata"]["pby_id"]: w["text"] for w in batch.to_pylist() if w["metadata"]["pby_id"] in wanted}
    for panel, numbers in BEN_YEHUDA_WORKS.items():
        works = []
        for work in numbers:
            runs = printed_runs(texts[work])
            works.append([" ".join(r) for r in runs if len(r) > 2 and not fives(r) & held])
        yield f"{panel}-train", [r for w in works for r in w[: -(len(w) // 50)]]
        yield f"{panel}-dev", [r for w in works for r in w[-(len(w) // 50) :]]


# A shin without its dot, two vowels on one letter, or one without a letter.
MISPRINTED = "(?:^| )[\u0591-\u05c2]|\u05e9(?![\u0591-\u05c0]*[\u05c1\u05c2])|[\u05b0-\u05bb][\u05bc\u05c1\u05c2]*[\u05b0-\u05bb]"


def later(folder: Path):
    """Rashi on other books, Kav HaYashar and prayer books, pointed and published by
    Metsudah; and the prose of Project Ben-Yehuda that is not in `ben_yehuda`. As there,
    nothing that shares five words in a row with a text to test."""
    held, source = held_out(folder), json.loads(RABBINIC.read_text(encoding="utf-8"))
    panels = {"metsudah": list(pointed_runs(folder, source, "hebrew-metsudah-train").values()), "prose": []}
    for work in source["hebrew-prose-train"]["works"]:
        path = folder / "ben-yehuda" / Path(work["path"]).name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(source["hebrew-prose-train"]["bucket"] + work["path"], path)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == work["sha256"], f"{path} has another hash"
        panels["prose"].append([" ".join(r) for r in printed_runs(path.read_text(encoding="utf-8")) if len(r) > 2])
    for panel, works in panels.items():
        parts, seen = {"train": [], "dev": []}, set()
        for runs in works:
            # Prayers stand in several books.
            runs = [r for r in dict.fromkeys(runs) if r not in seen and not re.search(MISPRINTED, nfd(r)) and not fives(r.split()) & held]
            seen.update(runs)
            cut = len(runs) - len(runs) // 50
            parts["train"] += runs[:cut]
            parts["dev"] += runs[cut:]
        for part, lines in parts.items():
            yield f"hebrew-{panel}-{part}", lines


def passages(text):
    """The passages of a work: a text, a list, or named parts."""
    if isinstance(text, str):
        yield text
    else:
        for part in text.values() if isinstance(text, dict) else text:
            yield from passages(part)


def sefaria(url: str, path: Path, md5: str):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url) as r:
            path.write_bytes(r.read())
    assert hashlib.md5(path.read_bytes()).hexdigest() == md5, f"{path} has another hash"


def arabic(folder: Path):
    clean = lambda s: " ".join(nfc(s).split())  # noqa: E731
    base = repository(folder, "catt") / "benchmarking"
    for name, panel in (("CATT", "arabic-news"), ("WikiNews", "arabic-wikinews")):
        text = (base / f"all_models_{name}_data/{name}_data_gt.txt").read_text(encoding="utf-8")
        yield panel, [clean(s) for s in text.splitlines()]
    yield "arabic-classical", [clean(s) for s in file(folder, "fadel_test.txt").read_text(encoding="utf-8").splitlines()[:600]]
    chapters = json.loads(file(folder, "quran.json").read_text(encoding="utf-8"))
    yield "arabic-quran", [clean(v["text"]) for c in chapters[::9] for v in c["verses"]][:500]


def van_dyck(folder: Path):
    url, books = VAN_DYCK
    path = folder / url.rpartition("/")[2]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url) as r:
            path.write_bytes(r.read())
    lines = []
    with zipfile.ZipFile(path) as archive:
        for name, sha256 in books.items():
            data = archive.read(name)
            assert hashlib.sha256(data).hexdigest() == sha256, f"{name} in {path} has another hash"
            # Verses, without headings. Prints without marks have a plain alif for one with wasla.
            for verse in re.findall(r"^\\v \S+ (.*?)(?=^\\(?!nb\b|p\b)|\Z)", data.decode("utf-8-sig"), re.M | re.S):
                text = re.sub(r"\\\w+", " ", verse).replace("\u0671", "\u0627")
                lines.append(" ".join(nfc(text).split()))
    yield "arabic-vandyck", lines


GREEK = re.compile("[\u0370-\u03ff\u1f00-\u1fff\u0300-\u0345]+[\u2019\u02bc'\u1fbd]?")
GREEK_TEXT = re.compile(GREEK.pattern + "[,.\u00b7\u0387;:]?")


def greek(folder: Path):
    files = sorted((repository(folder, "canonical-greekLit") / "data").glob("*/*/*grc[0-9].xml"))
    authors = sorted({f.parts[-3] for f in files})
    random.Random(1).shuffle(authors)
    held = set(authors[:12])
    small = [a for a in authors[12:] if sum(f.parts[-3] == a for f in files) <= 6]
    dev = set(small[:20])

    def passages(path, pattern=GREEK):
        text = path.read_text(encoding="utf-8", errors="ignore")
        text = text[max(0, text.find("<text")) :]
        text = re.sub(r"<(note|bibl|head|speaker|foreign)\b.*?</\1>", " ", text, flags=re.S)
        for part in re.split(r"</(?:p|div|l|sp|lg)>", text):
            words = [nfc(w) for w in pattern.findall(nfd(re.sub("<[^>]+>", "", part)))]
            if words:
                yield " ".join(words)

    test = []
    for f in files:
        if f.parts[-3] in held:
            left = 30000  # words of one work, so that no author outweighs the others
            for p in passages(f):
                if left > 0:
                    test.append(" ".join(p.split()[:left]))
                    left -= len(p.split())
    yield "greek-test", test
    yield "greek-train", [p for f in files if f.parts[-3] not in held for p in passages(f)]
    # For training: other authors choose the settings, and the text keeps its punctuation.
    yield "greek-dev", [p for f in files if f.parts[-3] in dev for p in passages(f)]
    yield "greek-text", [p for f in files if f.parts[-3] not in held | dev for p in passages(f, GREEK_TEXT)]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--sources", type=Path)
    p.add_argument("--only", default="hebrew,arabic,van-dyck,greek")
    p.add_argument("--freeze", action="store_true")
    a = p.parse_args()
    sources = a.sources or a.out / "sources"
    frozen = json.loads(FROZEN.read_text()) if FROZEN.exists() else {}
    a.out.mkdir(parents=True, exist_ok=True)
    wrong = 0
    for language in a.only.split(","):
        for name, lines in {"hebrew": hebrew, "ben-yehuda": ben_yehuda, "later": later, "arabic": arabic, "van-dyck": van_dyck, "greek": greek}[language](sources):
            data = ("\n".join(lines) + "\n").encode()
            (a.out / f"{name}.txt").write_bytes(data)
            entry = {"passages": len(lines), "words": sum(len(s.split()) for s in lines), "sha256": hashlib.sha256(data).hexdigest()}
            same = a.freeze or frozen.get(name) == entry
            wrong += not same
            frozen[name] = entry
            print(name, entry["passages"], "passages", entry["words"], "words", "" if same else "NOT AS FROZEN")
    if a.freeze:
        FROZEN.write_text(json.dumps(dict(sorted(frozen.items())), indent=2) + "\n")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
