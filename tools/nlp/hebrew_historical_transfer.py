"""Freeze and screen historical Hebrew test passages before native inference."""

from collections import Counter
import json
from pathlib import Path
import re
from unicodedata import normalize
from urllib.request import urlopen

from eval_spans import COMMENT, UD_POS
from hebrew_clitic_prior import prepare
from hebrew_expanded_source import write_partition
from hebrew_historical_source import SHA, URL, bare, fingerprints, panel_screen
from hebrew_specialist_source import sentence
from prepare_ud import MANIFEST, blocks, read_pinned
from report_refinement import V3, check, digest, read

DOCS = V3.parent / "hebrew-clitics"
WORD = re.compile(
    r"[\u05d0-\u05ea][\u05d0-\u05ea\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7]*"
)
EDITORIAL = re.compile(
    r"<small\b[^>]*>.*?</small>|<sup\b[^>]*>.*?</sup>|<[^>]+>", re.I | re.S
)


def original():
    path = Path("6642425e.conllu")
    if not path.exists():
        with urlopen(URL, timeout=30) as f:
            path.write_bytes(f.read())
    check(digest(path) == SHA, "unexpected PostRab source")
    for block in re.split(r"\r?\n(?:[ \t]*\r?\n)+", path.read_text(encoding="utf-8")):
        comments = dict(
            (m[1], m[2]) for line in block.splitlines() if (m := COMMENT.match(line))
        )
        for rows in blocks(block):
            work = comments["source"]
            marker = f"{work}/{comments['sent_id']}"
            projected = sentence(rows, marker)
            if projected:
                surface = set(
                    k
                    for words in (
                        projected[1],
                        [r[1] for r in rows if r[0].isdigit()],
                        comments["text"].split(),
                    )
                    for k in fingerprints(words)
                )
                yield work, projected, surface


def verify_audit(fixture):
    path = Path("shaarei-teshuvah.json")
    if not path.exists():
        with urlopen(fixture["source"], timeout=30) as f:
            path.write_bytes(f.read())
    check(
        digest(path) == fixture["source_sha256"], "unexpected Sha'arei Teshuvah edition"
    )
    text = read(path)
    check(
        (text["title"], text["license"], text["language"], text["versionTitle"])
        == (fixture["title"], fixture["license"], "he", fixture["edition"]),
        "wrong Sha'arei Teshuvah edition metadata",
    )
    for row in fixture["passages"]:
        gate, paragraph = map(int, row["passage"].split(":"))
        raw = EDITORIAL.sub(" ", text["text"][gate - 1][paragraph - 1])
        pointed = [normalize("NFC", w) for w in WORD.findall(raw)[:18]]
        words, tags = row["words"], row["upos"]
        check(
            [bare(w) for w in pointed] == words,
            f"source words shifted in {row['passage']}",
        )
        check(
            len(words) == len(tags) and all(t is None or t in UD_POS for t in tags),
            f"bad audit tags in {row['passage']}",
        )
        yield row["passage"], words, pointed, tags


def main():
    audit = DOCS / "shaarei-pos-audit.json"
    if not audit.exists():
        audit = Path("shaarei-pos-audit.json")
    witness = read(audit)
    historical = list(original())
    main_train = read(DOCS / "source.json")["partitions"]["train"]
    training = prepare(Path("he.clitics-train.jsonl"), main_train)
    blocked, screening = panel_screen(training)
    modern = read(MANIFEST)["iahlt-knesset"]
    contents = read_pinned(Path("data"), modern["splits"]["train"])[".conllu"]
    for i, rows in enumerate(blocks(contents)):
        r = sentence(rows, str(i))
        if r is not None:
            blocked.update(fingerprints(r[1]))
    screening["full_knesset_training_split"] = True
    named = {
        k for work, _, keys in historical if work != "MiscCollection" for k in keys
    }
    blocked.update(named)
    screening["named_postrab_passages"] = sum(
        work != "MiscCollection" for work, _, _ in historical
    )
    misc = []
    audit_rows = {"shaarei-bare": [], "shaarei-pointed": []}
    skipped = {"misc": [], "shaarei": []}
    seen = set()
    for work, row, keys in historical:
        if work != "MiscCollection":
            continue
        passage, words, _, _, tags, _ = row
        signature = tuple(words)
        if not blocked.isdisjoint(keys) or signature in seen:
            skipped["misc"].append(passage)
        else:
            misc.append([passage, words, tags])
            seen.add(signature)
    for _, _, keys in historical:
        blocked.update(keys)
    for ref, bare_words, pointed, tags in verify_audit(witness):
        if not blocked.isdisjoint(fingerprints(bare_words)):
            skipped["shaarei"].append(ref)
        else:
            audit_rows["shaarei-bare"].append([ref, bare_words, tags])
            audit_rows["shaarei-pointed"].append([ref, pointed, tags])
    groups = {"misc": misc, **audit_rows}
    summary = {}
    for key, rows in groups.items():
        check(len(rows) >= 5, f"too few new transfer passages in {key}")
        out = Path(f"he.transfer-{key}.jsonl")
        summary[key] = dict(
            sha256=write_partition(out, rows),
            verses=len(rows),
            words=sum(len(r[1]) for r in rows),
            targets=sum(t is not None for r in rows for t in r[2]),
            labels=dict(
                Counter(t for _, _, labels in rows for t in labels if t is not None)
            ),
        )
    receipt = dict(
        source=SHA,
        audit_sha256=digest(audit),
        edition_sha256=witness["source_sha256"],
        overlap=screening,
        excluded_passages=skipped,
        panels=summary,
    )
    Path("he.transfer-source.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(summary, skipped, flush=True)


if __name__ == "__main__":
    main()
