"""Screen licensed historical Arabic and build a pool of agreement labels."""

from bisect import bisect_left
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

import torch

from arabic_passage_audit import ROOT as AUDIT_ROOT, SHA as AUDIT_SHA
from augment_ar import plain
from hq_arabic import DOI, LICENSE, PUBLIC_DOMAIN, candidates, sentences
from prepare_ud import MANIFEST, verify_pin
from report_refinement import check, digest, read
from tafsir_grammar import COARSE, GROUPS, SOURCE, key
from tafsir_rare_forms import LENGTHS
from tafsir_source_screen import MIRROR, REGISTRY, REGISTRY_SHA, pinned
from train_pos import SPECIAL, batches
from tafsir_encoder_fit import BATCH, observed
from transfer_pos import SOURCES, keys


# One-based inclusive ranges in the pinned TXT files. Keep Cheikho as a
# separate work for annotation and filter shared passages against it.
BODY = {"25242408": (75, 1567), "90909497": (98, 2364)}
RESERVED_BOOK = "71846303"
MIN_SCORE = 0.8
NOTE = re.compile(r"\^\([^()]*\)")


def ud_strings(text):
    """Read only source strings and token surfaces for overlap screening."""
    for sentence in text.split("\n\n"):
        words = []
        for line in sentence.splitlines():
            if line.startswith("# text = "):
                yield from (forms for forms, _ in sentences(line.removeprefix("# text = ")))
            elif line and line[0].isdigit():
                index, word, *_ = line.split("\t", 2)
                if index.isdigit():
                    words.append(word)
        if words:
            yield words


def exclusions(archive, wanted):
    receipts = {}
    blocked = set()
    for name in ("padt", "ar_pud"):
        spec = (read(MANIFEST) | read(SOURCES))[name]
        receipts[name] = spec["splits"]["test"]
        for filename, pin in receipts[name].items():
            data = (Path("data") / filename).read_bytes()
            verify_pin(filename, data, pin)
            for words in ud_strings(data.decode("utf-8")):
                blocked.update(wanted.intersection(keys(words)))
    check(digest(archive) == AUDIT_SHA, "wrong independent passage archive")
    receipts["passages"] = AUDIT_SHA
    with ZipFile(archive) as source:
        for name in source.namelist():
            if name.startswith(AUDIT_ROOT + "source_texts/") and name.endswith("-MetaData.txt"):
                for line in source.read(name).decode("utf-8-sig").splitlines():
                    if line.strip() and not line.lstrip().startswith("@"):
                        for words, _ in sentences(line):
                            blocked.update(wanted.intersection(keys(words)))
    return blocked, receipts


def historical_rows(archive, train, reserved):
    registry = json.loads(pinned(REGISTRY, REGISTRY_SHA))
    check(registry["source_licence"] == LICENSE and registry["source_doi"] == DOI, "unexpected terms")
    inventory = {}
    paragraphs = []
    reserve_text = None
    for entry in registry["books"]:
        book = entry["booknr"]
        check(entry["rights_evidence"].endswith(PUBLIC_DOMAIN) and entry["format"] == "txt"
              and entry["variant"] == "ar-etext" and entry["metadata"]["translation"] == "FALSE",
              "unexpected historical edition")
        text = pinned(MIRROR + entry["path"], entry["sha256"])
        check(len(text) == entry["bytes"], "unexpected historical file size")
        inventory[book] = dict(source=MIRROR + entry["path"], sha256=entry["sha256"],
                               attribution=entry["author_name"], work=entry["work_title"],
                               edition=entry["historical_scope"], body_lines=BODY.get(book))
        if book == RESERVED_BOOK:
            reserve_text = text
            continue
        first, last = BODY[book]
        for number, line in enumerate(text.decode("utf-8-sig").splitlines()[first - 1:last], first):
            if line.lstrip().startswith("^(") or line.startswith("    "):
                continue
            for _, forms in candidates(NOTE.sub("", line).encode()):
                fingerprints = set(keys(forms))
                if fingerprints and sum(bool(key(w)) for w in forms) >= 6:
                    paragraphs.append((book, number, forms, fingerprints))
    check(bool(reserve_text) and set(inventory) == {*BODY, RESERVED_BOOK}, "edition inventory changed")
    wanted = {k for _, _, _, fingerprints in paragraphs for k in fingerprints}
    blocked, test_pins = exclusions(archive, wanted)
    blocked.update(wanted & reserved)
    for _, forms, _ in train:
        blocked.update(wanted.intersection(keys(forms)))
    for line in reserve_text.decode("utf-8-sig").splitlines():
        for forms, _ in sentences(line):
            blocked.update(wanted.intersection(keys(forms)))
    external = len(blocked)
    with SOURCE.open(encoding="utf-8") as lines:
        for line in lines:
            words = json.loads(line)[2]
            blocked.update(wanted.intersection(keys(words)))
    counts = Counter()
    retained = []
    for book, number, forms, fingerprints in paragraphs:
        counts[book, "candidates"] += 1
        if not blocked.isdisjoint(fingerprints):
            continue
        retained.append((book, number, forms))
        counts[book, "screened"] += 1
        blocked.update(fingerprints)
    for book in BODY:
        inventory[book]["candidates"] = counts[book, "candidates"]
        inventory[book]["screened"] = counts[book, "screened"]
    receipt = dict(registry=REGISTRY, registry_sha256=REGISTRY_SHA, license=LICENSE, doi=DOI,
                   editions=inventory, reserved_book=RESERVED_BOOK, exclusions=test_pins,
                   pinned_source_fingerprints_excluded=external)
    return retained, receipt


@torch.no_grad()
def consensus(rows, models, frequencies, expand, weak, vocab, device):
    encoded = []
    for book, number, words in rows:
        forms, reps = expand([plain(w) for w in words])
        if len(forms) > 512 or max(map(len, forms)) > 512:
            continue
        candidates = [i for word, i in zip(words, reps, strict=True)
                      if key(word) and any(c.isalpha() for c in word) and key(word) not in frequencies]
        if candidates:
            targets = [None] * len(forms)
            for i in candidates:
                targets[i] = COARSE[0]
            encoded.append((forms, targets, candidates, book, number))
    encoded.sort(key=lambda row: -len(row[0]))
    stream = batches([(forms, tags) for forms, tags, *_ in encoded], weak, device, BATCH)
    groups = {tag: group for group in COARSE for tag in GROUPS[group]}
    columns = vocab["upos"][len(SPECIAL):]
    pools = defaultdict(list)
    counts, decisions = Counter(), []
    for begin, batch in enumerate(stream):
        scores = [observed(model, *batch)[0].softmax(-1).max(dim=-1) for model in models]
        reference = scores[0].indices
        keep = torch.stack([(s.indices == reference) & (s.values >= MIN_SCORE) for s in scores]).all(dim=0)
        labels = iter(zip(reference.tolist(), keep.tolist(), strict=True))
        for forms, _, positions, book, number in encoded[begin * BATCH:(begin + 1) * BATCH]:
            size = bisect_left(LENGTHS, len(forms))
            for position in positions:
                tag, accepted = next(labels)
                counts[book, "eligible_words"] += 1
                group = groups.get(columns[tag])
                if accepted and group:
                    pools[group, size].append((forms, position))
                    counts[book, group] += 1
                    decisions.append((book, number, forms, position, group))
        check(next(labels, None) is None, "unaligned consensus labels")
    check(all(sum(len(items) for (label, _), items in pools.items() if label == group) >= 100
              for group in COARSE), "too few consensus labels")
    receipt = {book: {field: counts[book, field] for field in ("eligible_words", *COARSE)} for book in BODY}
    fingerprint = hashlib.sha256(json.dumps(decisions, ensure_ascii=False).encode()).hexdigest()
    return pools, receipt, fingerprint
