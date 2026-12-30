"""Build the permissive lexical evidence used for Hebrew proper-name experiments."""

import argparse
import json
from pathlib import Path
import re
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from hebrew_historical_source import bare
from hebrew_name_lexicon import STEP, SOURCE_SHA, lexical_forms
from hebrew_government_rerank import save
from report_refinement import check, digest, read

CATEGORIES = ("given", "family", "place", "biblical")
PREFIXES = frozenset("ובכלמהש")
SPELLING = re.compile(r"[א-ת\s׳״'\"’“”.\-־–]+")


def form(text):
    text = bare(text).strip()
    if not SPELLING.fullmatch(text):
        return ()
    # Geresh and gershayim can be internal to one Hebrew spelling.
    text = re.sub(r"[׳״'\"’“”.]", "", text)
    parts = tuple(re.split(r"[\s\-־–]+", text.strip(" -־–")))
    return parts if 1 <= len(parts) <= 5 and all(parts) else ()


def build(wikidata, query, cities, output):
    labels = {key: set() for key in CATEGORIES}
    rows = read(wikidata)["results"]["bindings"]
    for row in rows:
        role = row["classification"]["value"]
        name = row["name"]
        check(
            role in ("given", "family") and name.get("xml:lang") == "he",
            "unexpected Wikidata type",
        )
        if value := form(name["value"]):
            labels[role].add(value)

    with ZipFile(cities) as archive, archive.open("cities500.txt") as stream:
        for line in stream:
            fields = line.decode("utf-8").split("\t")
            check(len(fields) == 19, "unexpected GeoNames row")
            for name in (fields[1], *fields[3].split(",")):
                if value := form(name):
                    labels["place"].add(value)

    with urlopen(STEP, timeout=60) as response:
        _, bib = lexical_forms(response.read())
    labels["biblical"].update(form(name) for name in bib)
    labels["biblical"].discard(())
    check(all(len(x) > 500 for x in labels.values()), "name list is incomplete")
    snapshot = dict(
        sources={
            "wikidata": dict(
                url="https://www.wikidata.org/wiki/Wikidata:Licensing",
                endpoint="https://qlever.dev/api/wikidata",
                license="CC0-1.0",
                query_sha256=digest(query),
                response_sha256=digest(wikidata),
                response_rows=len(rows),
            ),
            "geonames": dict(
                url="https://www.geonames.org/export/",
                file="https://download.geonames.org/export/dump/cities500.zip",
                license="CC-BY-4.0",
                attribution="GeoNames contributors",
                sha256=digest(cities),
            ),
            "stepbible": dict(
                file=STEP,
                license="CC-BY-4.0",
                attribution="STEPBible.org and Tyndale House Cambridge",
                sha256=SOURCE_SHA,
            ),
        },
        categories={key: [" ".join(x) for x in sorted(v)] for key, v in labels.items()},
    )
    save(output, snapshot)
    print(
        "names",
        {key: len(rows) for key, rows in labels.items()},
        digest(output),
        flush=True,
    )


def load(path):
    lists = read(path)["categories"]
    return {key: set(tuple(word.split()) for word in lists[key]) for key in CATEGORIES}


def evidence(words, names):
    forms = [form(word) for word in words]
    result = np.zeros((len(words), 3 * len(CATEGORIES)), dtype=np.float32)
    for i, current in enumerate(forms):
        if not current:
            continue
        first = current[0]
        clipped = (
            (first[1:], *current[1:])
            if len(first) >= 4 and first[0] in PREFIXES
            else ()
        )
        for j, kind in enumerate(CATEGORIES):
            lexicon = names[kind]
            result[i, 3 * j] = current in lexicon
            result[i, 3 * j + 1] = clipped in lexicon
        merged = current
        for end in range(i + 1, min(i + 5, len(words))):
            if not forms[end]:
                break
            merged += forms[end]
            if len(merged) > 5:
                break
            for j, kind in enumerate(CATEGORIES):
                if merged in names[kind]:
                    result[i : end + 1, 3 * j + 2] = 1.0
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wikidata", "query", "cities", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    build(args.wikidata, args.query, args.cities, args.output)


if __name__ == "__main__":
    main()
