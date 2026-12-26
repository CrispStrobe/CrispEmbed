"""Add unvocalized train rows only, blocking normalized dev and test matches."""

from pathlib import Path
import json
import re
import hashlib

MARKS = re.compile("[\u064b-\u0652\u0670]")


def plain(w):
    return MARKS.sub("", w) or w


def main():
    src = Path("ar.expand.jsonl")
    out = Path("ar.aug.jsonl")
    rows = list(map(json.loads, src.read_text().splitlines()))
    deny = {tuple(map(plain, row[2])) for row in rows if row[0] != "train"}
    seen = {tuple(row[2]) for row in rows}
    added = 0
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)
            part, domain, words, groups, indices, tags = row
            if part != "train":
                continue
            key = tuple(map(plain, words))
            if key in seen or key in deny:
                continue
            seen.add(key)
            groups = [list(map(plain, g)) for g in groups]
            print(
                json.dumps(
                    [part, domain, key, groups, indices, tags], ensure_ascii=False
                ),
                file=f,
            )
            added += 1
    print(
        json.dumps(
            dict(
                added=added,
                source=hashlib.sha256(src.read_bytes()).hexdigest(),
                output=hashlib.sha256(out.read_bytes()).hexdigest(),
            )
        )
    )


if __name__ == "__main__":
    main()
