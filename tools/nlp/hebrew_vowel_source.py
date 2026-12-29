"""Extract a screened vowel-only replay set from CrispFolio's Kaufmann Mishnah."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
from unicodedata import normalize
from urllib.parse import quote
from urllib.request import urlopen

from eval_spans import dataset
from hebrew_biblical_source import MANIFEST, read_pinned
from hebrew_clitic_eval import BOOKS
from hebrew_clitic_prior import prepare
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES, inputs, keys


ROOT = V3.parents[3]
PIN = ROOT / "tests/results/diacritics/mishnah-sources.json"
VERSION = "Mishnah based on the Kaufmann manuscript, edited by Dan Be'eri"
UNKNOWN = {"Ta'anit", "Pirkei Avot"}
RESERVED = {
    "Berakhot",
    "Sukkah",
    "Sotah",
    "Makkot",
    "Tamid",
    "Yadayim",
    "Bikkurim",
    "Megillah",
    "Horayot",
    "Keritot",
}
LETTER = re.compile(r"[\u05d0-\u05ea]")
MARK = re.compile(r"[\u05b0-\u05bc\u05bf\u05c1\u05c2\u05c7]")
WORDS = re.compile(
    r"[\u05d0-\u05ea][\u05d0-\u05ea\u05b0-\u05bc\u05bf\u05c1\u05c2\u05c7]*"
)
FOLIO = "5d0f41b9c9a2d5aa9a08d8a11927ab6c05a667e8"


def forbid_keys():
    manifest = read(V3.parent / "hebrew-clitics/source.json")["partitions"]
    panels = {
        name: [
            row[1] for row in prepare(Path(f"he.clitics-{name}.jsonl"), manifest[name])
        ]
        for name in BOOKS
    }
    source = read(MANIFEST)["iahlt-knesset"]
    for part in ("dev", "test"):
        data = read_pinned(Path("data"), source["splits"][part])[".conllu"]
        panels[f"iahlt-knesset-{part}"] = [s.forms for s in dataset(data)[0]]
    panels["he-htb"] = [
        s.forms for s in inputs(read(SOURCES)["he_htb"], Path("data"))[0]
    ]
    return {k for verses in panels.values() for words in verses for k in keys(words)}, {
        panel: len(verses) for panel, verses in panels.items()
    }


def passages(export):
    for chapter, verses in enumerate(export["text"], 1):
        for verse, line in enumerate(verses, 1):
            # Remove comments and quotes explicitly marked by the editor.
            line = re.sub(
                r"<small\b[^>]*>.*?</small>|\([^)]*\)|\[[^]]*\]|<[^>]+>",
                " ",
                line,
                flags=re.DOTALL | re.IGNORECASE,
            )
            # Strip marks that do not encode vowel supervision, without cutting words.
            text = re.sub(
                r"[\u0591-\u05af\u05bd\u05c4\u05c5\u034f\u200c\u200d]",
                "",
                normalize("NFD", line),
            )
            words = [normalize("NFC", w) for w in WORDS.findall(text)]
            yield f"{chapter}:{verse}", words


def fetch(folder, pin, record):
    name, expected = record
    tractate, order = name.split(" | ")
    path = folder / f"{tractate}.json"
    url = pin["bucket"] + quote(pin["path"].format(order=order, tractate=tractate))
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(url, timeout=30) as response:
            data = response.read()
    check(hashlib.md5(data).hexdigest() == expected, f"source changed: {tractate}")
    export = json.loads(data)
    check(
        export["versionTitle"] == VERSION
        and export["language"] == "he"
        and export["title"] == tractate
        and export.get("license") == "PD",
        f"edition or license mismatch: {tractate}",
    )
    if not path.exists():
        path.write_bytes(data)
    credits = dict(
        tractate=tractate,
        url=url,
        source=export["versionSource"],
        license=export["license"],
        sha256=hashlib.sha256(data).hexdigest(),
    )
    return credits, list(passages(export))


def extract(folder, output):
    pin = read(PIN)
    blocked, panels = forbid_keys()
    pinned = [
        (name, sha)
        for name, sha in pin["md5"].items()
        if name.split(" | ")[0].removeprefix("Mishnah ") not in UNKNOWN | RESERVED
    ]
    folder.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    sources = []
    seen = set()
    with ThreadPoolExecutor(max_workers=4) as pool:
        exports = list(pool.map(lambda row: fetch(folder, pin, row), pinned))
    with output.open("x", encoding="utf-8") as out:
        for record, rows in exports:
            sources.append(record)
            for verse, words in rows:
                blank = sum(not MARK.search(w) for w in words)
                if len(words) < 3 or len(words) > 160 or blank * 3 > len(words):
                    stats["excluded_shape"] += 1
                    continue
                fingerprints = list(keys(words))
                if not blocked.isdisjoint(fingerprints):
                    stats["excluded_overlap"] += 1
                    continue
                if fingerprints[0] in seen:
                    stats["excluded_duplicate"] += 1
                    continue
                seen.add(fingerprints[0])
                ref = f"{record['tractate']} {verse}"
                out.write(json.dumps([ref, words], ensure_ascii=False) + "\n")
                stats.update(
                    retained_rows=1,
                    retained_words=len(words),
                    pointed_words=len(words) - blank,
                )
    check(stats["retained_rows"] > 0, "no licensed rows retained")
    receipt = dict(
        crispfolio_revision=FOLIO,
        source_manifest_sha256=digest(PIN),
        version=VERSION,
        license="PD",
        reserved=sorted(RESERVED),
        license_unknown=sorted(UNKNOWN),
        screening=panels,
        counts=stats,
        sources=sources,
        output_sha256=digest(output),
    )
    output.with_suffix(".receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("vowel-source"))
    parser.add_argument("--output", type=Path, default=Path("he.mishnah-vowels.jsonl"))
    args = parser.parse_args()
    extract(args.cache, args.output)
