"""Rescore normalized table transcripts without penalizing Markdown column separators."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from rapidfuzz.distance import Levenshtein

from collect import samples


def table_text(text):
    # This invoice contains no literal pipes or standalone Markdown rule cells.
    return " ".join(cell for cell in text.replace("|", " ").split() if not re.fullmatch(r":?-{3,}:?", cell))


def digits(text):
    return "".join(c for c in text if c.isdecimal())


def compare(root):
    hashes = {"table.png": "61ece41fa81d2e0ba1939d19cd281da9a6e2e82b842d17f9c30cafeab7ba1daf",
              "real_en-form-economic-journal-67.jpg": "6fecae0410b382e416dcf12400290f5278afc8431eb7533ef1bfab572c8f896d"}
    result = {}
    for page, sha in hashes.items():
        raw = (root / "layout-gold" / Path(page).with_suffix(".txt")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"Gold drift for {page}")
        gold = " ".join(raw.decode().split())
        rows = {}
        result[page] = dict(sha256=sha, length=len(gold), digits=len(digits(gold)), runs=rows)
        specific = "interntable" if page == "table.png" else "internform"
        exact = "internexacttable" if page == "table.png" else "internexactform"
        for shard in ("intern4", "internpages", "internblock", specific, exact,
                      "gridlayout", "gridmixlayout", "dashlayout"):
            for name, pages in samples(root / shard).items():
                row = pages[page]
                if name in rows or row["code"] or not row["length"]:
                    raise ValueError(f"Duplicate or failed {shard}/{name}")
                log = root / shard / f"{name}-{page}.log"
                text = log.read_text(encoding="utf8").partition("\n---\n")[0]
                edits = Levenshtein.distance(gold, text)
                if edits / len(gold) != row["cer"]:
                    raise ValueError(f"Transcript or gold mismatch for {name}")
                rows[name] = dict(edits=edits, digit_edits=Levenshtein.distance(digits(gold), digits(text)),
                                  sha256=hashlib.sha256(text.encode()).hexdigest())
                if page == "table.png":
                    rows[name]["without_separators"] = Levenshtein.distance(gold, table_text(text))
        if len(rows) != 11:
            raise ValueError(f"Incomplete controls for {page}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_bytes((json.dumps(compare(args.root), indent=1) + "\n").encode())
