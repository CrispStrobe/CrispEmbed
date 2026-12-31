"""Build a model-blind Arabic POS review packet from Cheikho's reserved edition."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from hq_arabic import CITATION, DOI, LICENSE, PUBLIC_DOMAIN, normalized, sentences
from report_refinement import check, digest, read
from sequence_pos import ROOT
from tafsir_classical_source import BODY, exclusions
from tafsir_grammar import ALIGNED_SHA, SOURCE, key, load_verses
from tafsir_rare_forms import frequencies
from tafsir_source_screen import MIRROR, REGISTRY, REGISTRY_SHA, pinned
from transfer_pos import keys


BOOK = "71846303"
FIT = ROOT / "docs/validation/nlp/tafsir-classical-replay/fit.json"
FIT_SHA = "327ca08c3ae8c3d3e243ae08976a0134e3c114d17a00f43ddbb61fd5216fce31"
SECTIONS = {
    "themistius": ("رسالة دامسْطيوس في السياسة", ((16, 22), (26, 60))),
    "household": ("كتاب تدبير المنزل", ((90, 90), (94, 102), (106, 110), (114, 114),
        (118, 122), (126, 126), (130, 132), (136, 148), (152, 172), (176, 180),
        (184, 190), (194, 200), (204, 218))),
    "bar-hebraeus": ("الأحاديث المطربة لابن العبري", ((310, 378), (382, 412), (416, 432),
        (436, 452), (456, 474), (478, 488), (492, 540), (544, 552), (556, 566),
        (570, 580), (584, 612), (616, 626), (630, 648), (652, 708), (712, 728),
        (732, 738))),
    "plato-letter": ("رسالة قديمة منسوبة إلى أفلاطون", ((762, 788),)),
}
PASSAGES_PER_SECTION = 8
PILOT_PER_SECTION = 3
TARGETS = 8
NOVEL_TARGETS = 5
NUMBER = re.compile(r"^\s*[٠-٩]+(?:[-–][٠-٩]+)?[.،:\s]+")
EDITOR = re.compile(r"\^\(|[\[\]﴿﴾ﷺ۝]|\([٠-٩]+\)|\bكذا\b|[A-Za-z]")


def identifier(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def source_lines(data):
    offset = 3 if data.startswith(b"\xef\xbb\xbf") else 0
    for number, line in enumerate(data.decode("utf-8-sig").splitlines(keepends=True), 1):
        yield number, offset, line
        offset += len(line.encode("utf-8"))
    check(offset == len(data), "line offsets did not cover the edition")


def candidates(data, text_sha, seen):
    sections = {line: name for name, (_, ranges) in SECTIONS.items()
                for first, last in ranges for line in range(first, last + 1)}
    for number, offset, line in source_lines(data):
        section = sections.get(number)
        if section is None or line.lstrip().startswith("^(") or CITATION.search(normalized(line)):
            continue
        if section == "bar-hebraeus":
            prefix = NUMBER.match(line)
            if prefix:
                offset += len(prefix[0].encode("utf-8"))
                line = line[prefix.end():]
        encoded = line.encode("utf-8")
        for words, spans in sentences(line):
            if not 8 <= len(words) <= 40:
                continue
            start, end = spans[0][0], spans[-1][1]
            text = encoded[start:end].decode("utf-8")
            if EDITOR.search(text):
                continue
            lexical = [i for i, w in enumerate(words) if key(w) and any(c.isalpha() for c in w)]
            novel = [i for i in lexical if key(words[i]) not in seen]
            if len(lexical) < 7 or len(novel) < 3:
                continue
            left, right = offset + start, offset + end
            check(data[left:right] == text.encode("utf-8"), "source passage changed")
            uid = identifier(f"cheikho-pos-v1/{text_sha}/{left}/{right}")
            novel_set = set(novel)
            rank = sorted(lexical, key=lambda i: identifier(f"{uid}/{i}"))
            picked = [i for i in rank if i in novel_set][:NOVEL_TARGETS]
            picked += [i for i in rank if i not in novel_set][:TARGETS - len(picked)]
            picked += [i for i in rank if i not in picked][:TARGETS - len(picked)]
            target = set(picked)
            tokens = [dict(start=a - start, end=b - start, form=form, target=i in target, unseen=i in novel_set)
                      for i, (form, (a, b)) in enumerate(zip(words, spans, strict=True))]
            yield set(keys(words)), dict(id=uid, section=section, line=number, source_start=left,
                                         source_end=right, text=text, tokens=tokens)


def prepare(alignment, archive):
    check(digest(FIT) == FIT_SHA, "unexpected classical fit")
    fit = read(FIT)
    check(digest(alignment) == ALIGNED_SHA and digest(SOURCE) == fit["inputs"][str(SOURCE)],
          "unexpected existing training data")
    train, _, reserved, _ = load_verses(alignment)
    seen = frequencies(train)
    registry = json.loads(pinned(REGISTRY, REGISTRY_SHA))
    check(registry["source_licence"] == LICENSE and registry["source_doi"] == DOI, "unexpected edition terms")
    books = {entry["booknr"]: entry for entry in registry["books"]}
    entry = books[BOOK]
    check(entry["rights_evidence"].endswith(PUBLIC_DOMAIN) and entry["format"] == "txt"
          and entry["variant"] == "ar-etext", "unexpected Cheikho edition")
    url = MIRROR + entry["path"]
    data = pinned(url, entry["sha256"])
    pool = list(candidates(data, entry["sha256"], seen))
    wanted = {k for signature, _ in pool for k in signature}
    blocked, test_pins = exclusions(archive, wanted)
    blocked.update(wanted & reserved)
    for _, forms, _ in train:
        blocked.update(wanted.intersection(keys(forms)))
    prose_pins = {}
    for book in BODY:
        previous = books[book]
        body = pinned(MIRROR + previous["path"], previous["sha256"])
        prose_pins[book] = previous["sha256"]
        for line in body.decode("utf-8-sig").splitlines():
            for forms, _ in sentences(line):
                blocked.update(wanted.intersection(keys(forms)))
    with SOURCE.open(encoding="utf-8") as lines:
        for line in lines:
            words = json.loads(line)[2]
            blocked.update(wanted.intersection(keys(words)))

    available = Counter(passages["section"] for sig, passages in pool if blocked.isdisjoint(sig))
    selected = []
    for section in SECTIONS:
        chosen = []
        used_lines = set()
        for signature, row in sorted(pool, key=lambda record: record[1]["id"]):
            if row["section"] != section or row["line"] in used_lines or not blocked.isdisjoint(signature):
                continue
            chosen.append(row)
            used_lines.add(row["line"])
            blocked.update(signature)
            if len(chosen) == PASSAGES_PER_SECTION:
                break
        check(len(chosen) >= 3, f"{section}: fewer than three clean source lines")
        pilot_count = min(PILOT_PER_SECTION, len(chosen) - 1)
        for i, row in enumerate(chosen):
            row["pilot"] = i < pilot_count
        selected.extend(sorted(chosen, key=lambda row: row["source_start"]))

    source = dict(edition=entry["work_title"], attribution=entry["author_name"], release=entry["historical_scope"],
                  url=url, sha256=entry["sha256"], license=LICENSE, hallberg=DOI,
                  registry=REGISTRY, registry_sha256=REGISTRY_SHA)
    return dict(schema=1, language="ar", status="needs_review", source=source,
                sections={name: dict(title=title, lines=ranges, screened=available[name])
                          for name, (title, ranges) in SECTIONS.items()},
                exclusions=dict(tests=test_pins, labelled_rows=fit["inputs"][str(SOURCE)],
                                tafsir_alignment=ALIGNED_SHA, classical_editions=prose_pins),
                passages=selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alignment", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    packet = prepare(args.alignment, args.archive)
    args.output.write_text(json.dumps(packet, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("sealed review packet", len(packet["passages"]), digest(args.output), flush=True)


if __name__ == "__main__":
    main()
