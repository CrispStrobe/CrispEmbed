"""Count annotation candidates from the pinned CrispFolio classical supplement."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from hq_arabic import DOI, LICENSE, PUBLIC_DOMAIN, candidates
from report_refinement import check
from tafsir_grammar import SOURCE, key, load_verses, pins
from transfer_pos import keys


FOLIO = "https://raw.githubusercontent.com/CrispStrobe/CrispFolio/23b9730076370b8290b3dc8d6918f888ab253207/"
REGISTRY = FOLIO + "tool/hq_arabic_classical_supplement.json"
REGISTRY_SHA = "376ae751a63b279cddfd6ec88a83413665abe60236b58c67829b45b01c0edc95"
MIRROR = "https://huggingface.co/datasets/cstr/crispfolio-sources/resolve/660d2884fd8702ae64c0862a62ff211a5e475a20/"


def pinned(url, expected):
    with urlopen(url, timeout=60) as response:
        data = response.read()
    check(hashlib.sha256(data).hexdigest() == expected, f"source digest mismatch: {url}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aligned", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    inputs = pins(args.aligned)
    train, _, reserved, _ = load_verses(args.aligned)
    seen_words = {key(w) for _, forms, tags in train for w, tag in zip(forms, tags, strict=True) if tag}
    registry = json.loads(pinned(REGISTRY, REGISTRY_SHA))
    check(registry["source_licence"] == LICENSE and registry["source_doi"] == DOI, "unexpected terms")
    editions = {}
    wanted = set()
    for entry in registry["books"]:
        check(entry["rights_evidence"].endswith(PUBLIC_DOMAIN) and entry["format"] == "txt"
              and entry["variant"] == "ar-etext" and entry["metadata"]["translation"] == "FALSE",
              "unexpected text edition")
        text = pinned(MIRROR + entry["path"], entry["sha256"])
        check(len(text) == entry["bytes"], "unexpected source size")
        rows = [(signature, forms, set(keys(forms))) for signature, forms in candidates(text)]
        wanted.update(k for _, _, fingerprints in rows for k in fingerprints)
        editions[entry["booknr"]] = entry, rows

    # Limit the index to fingerprints present in candidate sentences.
    blocked = wanted & reserved
    for _, forms, _ in train:
        blocked.update(k for k in keys(forms) if k in wanted)
    with SOURCE.open(encoding="utf-8") as lines:
        for line in lines:
            words = json.loads(line)[2]
            blocked.update(k for k in keys(words) if k in wanted)

    counts = {}
    for book, (entry, rows) in editions.items():
        stats = Counter(extracted=len(rows))
        distinct = set()
        for signature, forms, fingerprints in rows:
            if signature in distinct or not fingerprints or not blocked.isdisjoint(fingerprints):
                continue
            distinct.add(signature)
            lexical = [key(w) for w in forms if key(w)]
            stats["eligible"] += 1
            stats["eligible_words"] += len(lexical)
            stats["outside_tafsir_lexicon"] += sum(w not in seen_words for w in lexical)
        counts[book] = dict(stats, source=MIRROR + entry["path"], source_sha256=entry["sha256"],
                            attribution=entry["author_name"], work=entry["work_title"], edition=entry["historical_scope"])
        print(book, dict(stats), flush=True)
    receipt = dict(registry=REGISTRY, registry_sha256=REGISTRY_SHA, license=LICENSE, doi=DOI,
                   inputs=inputs, books=counts, status="annotation-candidates")
    args.output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
