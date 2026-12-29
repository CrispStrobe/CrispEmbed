"""Screen the pointed CrispFolio prose used as Hebrew vowel supervision."""

from collections import Counter
import html
import json
from pathlib import Path
import random
import re
from unicodedata import normalize
from urllib.parse import quote
from urllib.request import urlopen

from eval_spans import dataset
from hebrew_clitic_prior import prepare
from hebrew_expanded_source import write_partition
from hebrew_historical_source import fingerprints, panel_screen
from hebrew_historical_transfer import EDITORIAL, original
from hebrew_vowel_source import MARK, WORDS
from prepare_ud import MANIFEST, read_pinned
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES, inputs

DOCS = V3.parent / "hebrew-clitics"
SOURCE = DOCS / "context-vowel-sources.json"
CAP, SEED = 1600, 291243
EDITION_TEXT = re.compile(r"\([^)]*\)|\[[^]]*\]")
SENTENCE = re.compile(r"[.!?;׃]+")
NON_VOWEL_MARK = re.compile(r"[\u0591-\u05af\u05bd\u05c4\u05c5\u034f\u200c\u200d]")


def leaves(value, ref=()):
    if isinstance(value, str):
        yield ref, value
        return
    if value is None:
        return
    if isinstance(value, dict):
        for heading, section in value.items():
            yield from leaves(section, (*ref, heading))
        return
    check(isinstance(value, list), "unexpected Sefaria section structure")
    for i, section in enumerate(value, 1):
        yield from leaves(section, (*ref, i))


def lines(text):
    text = re.sub(r"<br\s*/?>", ".", text, flags=re.IGNORECASE)
    text = EDITION_TEXT.sub(" ", EDITORIAL.sub(" ", html.unescape(text)))
    clean = NON_VOWEL_MARK.sub("", normalize("NFD", text))
    for segment in SENTENCE.split(clean):
        words = [normalize("NFC", word) for word in WORDS.findall(segment)]
        for start in range(0, len(words), 48):
            yield words[start : start + 48]


def fetch(record, mirror):
    path = Path("context-vowel-editions") / (record["work_id"] + ".json")
    if not path.exists():
        with urlopen(mirror + "/" + quote(record["file"]), timeout=60) as response:
            path.write_bytes(response.read())
    check(
        path.stat().st_size == record["bytes"] and digest(path) == record["sha256"],
        f"unexpected source bytes: {record['work_id']}",
    )
    edition = read(path)
    check(
        edition["language"] == "he"
        and edition["versionTitle"] == record["edition_title"]
        and edition["license"] == record["expected_json_licence"]
        and record["licence"] in {"CC0-1.0", "LicenseRef-Public-Domain"},
        f"unexpected source edition or rights: {record['work_id']}",
    )
    return edition["text"]


def blocked_text():
    train = read(DOCS / "source.json")["partitions"]["train"]
    blocked, panels = panel_screen(prepare(Path("he.clitics-train.jsonl"), train))
    postrab = list(original())
    for _, _, keys in postrab:
        blocked.update(keys)
    panels["postrab-all"] = len(postrab)

    witness = read(DOCS / "shaarei-pos-audit.json")
    path = Path("shaarei-teshuvah.json")
    if not path.exists():
        with urlopen(witness["source"], timeout=60) as response:
            path.write_bytes(response.read())
    check(digest(path) == witness["source_sha256"], "unexpected Sha'arei Teshuvah")
    n = 0
    for _, text in leaves(read(path)["text"]):
        for words in lines(text):
            blocked.update(fingerprints(words))
            n += 1
    panels["shaarei-full-edition"] = n

    knesset = read(MANIFEST)["iahlt-knesset"]
    modern = {
        f"iahlt-knesset:{split}": dataset(
            read_pinned(Path("data"), knesset["splits"][split])[".conllu"]
        )[0]
        for split in ("dev", "test")
    }
    modern["he_htb:test"] = inputs(read(SOURCES)["he_htb"], Path("data"))[0]
    for panel, sentences in modern.items():
        for sentence in sentences:
            blocked.update(fingerprints(sentence.forms))
        panels[panel] = len(sentences)
    return blocked, panels


def main():
    source = read(SOURCE)
    blocked, panels = blocked_text()
    seen, groups, stats = set(), [], {}
    Path("context-vowel-editions").mkdir(exist_ok=True)
    for record in source["training"]:
        work = record["work_id"]
        candidates, counts = [], Counter()
        for ref, text in leaves(fetch(record, source["mirror"])):
            for position, words in enumerate(lines(text), 1):
                counts["passages"] += 1
                if (
                    len(words) < 5
                    or sum(bool(MARK.search(w)) for w in words) * 4 < len(words) * 3
                ):
                    counts["excluded_shape"] += 1
                    continue
                keys = tuple(fingerprints(words))
                if not blocked.isdisjoint(keys):
                    counts["excluded_overlap"] += 1
                    continue
                if keys[0] in seen:
                    counts["excluded_duplicate"] += 1
                    continue
                seen.add(keys[0])
                candidates.append(
                    [f"{work}/" + ".".join(map(str, (*ref, position))), words]
                )
        rng = random.Random(f"{SEED}:{work}")
        rng.shuffle(candidates)
        selected = candidates[:CAP]
        check(len(selected) >= 50, f"too little clean prose: {work}")
        counts.update(
            passages_kept=len(selected), words_kept=sum(len(w) for _, w in selected)
        )
        stats[work] = dict(counts)
        groups.extend(selected)
    output = Path("he.context-vowel.jsonl")
    sha = write_partition(output, groups)
    receipt = dict(
        manifest_sha256=digest(SOURCE),
        cleanup="Exclude editorial markup, brackets and cantillation. Require vowel coverage ≥75%.",
        overlap="Exact normalized sequences and shared four-word sequences",
        screened=panels,
        seed=SEED,
        cap_per_work=CAP,
        works=stats,
        output_sha256=sha,
        passages=len(groups),
        words=sum(len(w) for _, w in groups),
    )
    Path("he.context-vowel-source.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )
    print(receipt, flush=True)


if __name__ == "__main__":
    main()
