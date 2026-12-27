"""Extract and screen Latin charter and history passages from pinned CrispFolio TEI."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.request import urlopen
import xml.etree.ElementTree as ET

from latin_source import dedup_key, passages, surface_tokens
from pos_audit import inputs
from prepare_ud import MANIFEST
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES

FOLIO = "139c04c372a2903989cca8385183f704f245917c"
CATALOG = f"https://raw.githubusercontent.com/CrispStrobe/CrispFolio/{FOLIO}/tool/medieval_etexts.json"
CATALOG_SHA = "7f3899dcf9af96d91f002987d02291ec81e47ea05baf076580d7d94ad7ab177a"
REV = "e6c5dbef2dc885a0c6ec7813aecfd86548ace6d3"
MIRROR = f"https://huggingface.co/datasets/cstr/crispfolio-sources/resolve/{REV}/"
WORKS = {"bsb00000463": "charter", "bsb00002026": "charter",
         "bsb00000746": "history", "bsb00000654": "history"}
REVIEW = "W0095"
REVIEW_SHA = "fedd18f1d1f818e3caea825c545946f3fc7c4f9c125dacd0743b857c24c6e053"
PANEL = MANIFEST.parents[1] / "arabic_nlp/panel-la.txt"
BUDGET = 60000
LATIN = set(("et in ut ad qui quae quod est non cum de ex per ab si sed sunt esse vel "
             "pro autem sicut eius nec nos enim atque ac quam quo se nam sibi hoc aut "
             "ita his etiam fuit nobis nostri nostra ipse eorum eum cuius").split())
FOREIGN = set("und der von ist auf für den sich das oder des bei die mit einem eine".split())


def fetch(path, url, sha, size=None):
    if path.exists():
        data = path.read_bytes()
    else:
        for i in range(4):
            try:
                with urlopen(url, timeout=60) as response:
                    data = response.read((size or 4_000_000) + 1)
                break
            except OSError:
                if i == 3:
                    raise
                time.sleep(2 ** i)
    check(not size or len(data) == size, f"wrong size for {path.name}")
    check(hashlib.sha256(data).hexdigest() == sha, f"wrong digest for {path.name}")
    if not path.exists():
        path.write_bytes(data)
    return data


def edition(row, cache):
    key = row["id"]
    check(key in WORKS or key == REVIEW, "unlisted edition")
    variant, = row["variants"]
    check(row["licence"] == "CC-BY-4.0" and row["credit"] and
          row["original_sha256"] == variant["sha256"], "unexpected licence or derivative")
    if key == REVIEW:
        check(variant["sha256"] == REVIEW_SHA, "wrong witness")
    else:
        check(row["provider"] == "openmgh" and
              row["language"] == ("mul" if WORKS[key] == "charter" else "la"), "wrong source")
    data = fetch(cache / (key + ".xml"), MIRROR + variant["path"], variant["sha256"], variant["bytes"])
    tree = ET.fromstring(data)
    for el in tree.iter():
        el.tag = el.tag.rsplit("}", 1)[-1]
    return tree


def latin_blocks(tree, genre):
    # Charter headers include German summaries. Restrict extraction to the tenor.
    xpath = ".//body//div[@type='tenor']//ab" if genre == "charter" else ".//body//ab"
    for block in tree.findall(xpath):
        text = "".join(block.itertext())
        text = re.sub(r"(?<=[^\W\d_])-\s*\n\s*(?=[a-zæœ])", "", text)
        yield " ".join(text.split())


def windows(key):
    words = key.split()
    return (" ".join(words[i:i + 5]) for i in range(len(words) - 4))


class Blocked:
    def __init__(self):
        self.rows, self.phrases = set(), set()

    def add(self, tokens):
        key = dedup_key(tokens)
        self.rows.add(key)
        self.phrases.update(windows(key))

    def contains(self, key):
        return key in self.rows or not self.phrases.isdisjoint(windows(key))


def exclusions(review):
    blocked, pins = Blocked(), {}
    rows = Path("la.soft.jsonl")
    check(digest(rows) == read(V3.parent / "distilled/distillation.json")["la"]["input"],
          "wrong original Latin rows")
    pins[rows.name] = digest(rows)
    with rows.open(encoding="utf-8") as f:
        for line in f:
            blocked.add(json.loads(line)[2])
    sources = {**read(MANIFEST), **read(SOURCES)}
    for name in ("ittb", "la_llct", "la_perseus", "la_proiel", "la_udante"):
        source = sources[name]
        for words, _, _ in inputs(source, Path("data")):
            blocked.add(words)
        pins[name] = source["splits"]["test"]
    pins[PANEL.name] = digest(PANEL)
    for line in PANEL.read_text(encoding="utf-8").splitlines():
        blocked.add(line.split())
    for body in review.findall(".//body"):
        for text in ("".join(body.itertext()), " ".join(body.itertext())):
            blocked.add(list(surface_tokens(text)))
    pins[REVIEW] = REVIEW_SHA
    return blocked, pins


def select(tree, genre, blocked, seen, budget=BUDGET):
    stats = Counter()
    candidates = []
    for index, text in enumerate(latin_blocks(tree, genre)):
        stats["blocks"] += 1
        for words in passages(text):
            key = dedup_key(words)
            tokens = key.split()
            if (len(tokens) < 6 or not LATIN.intersection(tokens) or FOREIGN.intersection(tokens)
                    or sum(t.isupper() and len(t) > 1 for t in words) > len(tokens) / 3):
                stats["filtered"] += 1
            elif blocked.contains(key):
                stats["overlap"] += 1
            elif key in seen:
                stats["duplicate"] += 1
            else:
                seen.add(key)
                candidates.append((hashlib.sha256(key.encode()).digest(), index, words))
    selected = []
    for _, index, words in sorted(candidates):
        if stats["tokens"] + len(words) > budget:
            continue
        selected.append((index, words))
        stats.update(rows=1, tokens=len(words))
    return selected, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("tei"))
    parser.add_argument("--out", type=Path, default=Path("latin"))
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    records = json.loads(fetch(args.cache / "editions.json", CATALOG, CATALOG_SHA))["editions"]
    sources = {r["id"]: r for r in records}
    blocked, pins = exclusions(edition(sources[REVIEW], args.cache))
    report = dict(catalog=CATALOG, catalog_sha256=CATALOG_SHA, mirror=MIRROR,
                  split="train", exclusions=pins, works={}, budget=BUDGET)
    rows, seen = [], set()
    for key, genre in WORKS.items():
        tree = edition(sources[key], args.cache)
        selected, stats = select(tree, genre, blocked, seen)
        check(selected, f"empty edition {key}")
        report["works"][key] = dict(source=sources[key], genre=genre, counts=stats)
        for block, words in selected:
            rows.append(["train", f"openmgh/{key}/{block}", words, None])
        print(key, dict(stats), flush=True)
    args.out.mkdir(parents=True)
    target = args.out / "la.raw"
    target.write_bytes(b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode() for row in rows))
    report["output_sha256"] = digest(target)
    (args.out / "la.raw.receipt.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
