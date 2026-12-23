"""Summarize the hosted capture in hosted/ as hosted/summary.md.

Usage:
  python3 hosted_summary.py           write hosted/summary.md
  python3 hosted_summary.py --check   fail if it would change

The recognizer read only boxes that hold a word. `page loss` therefore adds the
characters of words no box holds to the case-folded edits of the read crops, so
arms that miss more words cannot look better. Text a fragment box would add is
not counted.
"""
from collections import Counter
import hashlib
import json
import sys

import evaluate as ev

HOSTED = ev.HERE / "hosted"
PAGES = dict(simple_form="Form", commons_example_receipt="Receipt")
LIMITS = {"1": "1", "2": "2", "0": "none"}


def load(name):
    return json.loads((HOSTED / f"{name}.json").read_text())


def page_loss(result, read):
    """(missed characters, folded edits, their sum) over one page's labels."""
    chars = result["word_characters"]
    spaces = result["coverage"]["found"] - read["crops"]  # words sharing a box are joined by a space
    if read["characters"] != chars["total"] - chars["not_found"] + spaces:
        raise ValueError("crops read do not match the words found")
    return chars["not_found"], read["folded"], chars["not_found"] + read["folded"]


def reproduced():
    """Report and crops recomputed here, and whether they equal the hosted bytes."""
    labels = json.loads((ev.HERE / "labels.json").read_text())
    outputs = ev.run(labels, load("detections"))
    digests = load("receipt")["outputs"]
    same = {name: hashlib.sha256(ev.dump(value).encode()).hexdigest() == digests[name]
            for name, value in zip(("report.json", "crops.json"), outputs)}
    return outputs[0]["pages"], same


def causes(result):
    """Each lost word once: under a rejected component, or not (cut up by kept boxes, or no candidate)."""
    n = Counter("no_candidate" if w["rejected_as"] == ["no_candidate"] else "rejected" for w in result["not_found"])
    return n["rejected"], n["no_candidate"]


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]


def summary():
    pages, parity, reads = reproduced()[0], load("map-parity"), load("recognition")["summary"]
    out = ["# Hosted DET-01 capture", "", "Written by `hosted_summary.py`. *Found* and *strict* are defined in `evaluate.py`. *Rejected* means a",
           "dropped component covers at least half the word. *Other* words were cut up by kept boxes or have no candidate.", "",
           "## Map parity: native against the original checkpoint", ""]
    rows = []
    for key, data in parity.items():
        name, limit = key.rsplit("-", 1)
        for kind in ("same_input", "mmocr_input"):
            p = data[kind]
            rows.append((PAGES[name], LIMITS[limit], kind, f"{p['max_abs']:.5f}", f"{p['cosine']:.8f}",
                         p["threshold_disagreements"]))
    out += table(("Page", "Limit", "Input", "Max abs", "Cosine", "Pixels crossing 0.3"), rows)
    out += ["## Words per arm", ""]
    rows = []
    for name, arms in pages.items():
        for key, r in arms.items():
            limit, arm = key.split("|")
            o = r["order"]["assembled"]
            rows.append((PAGES[name], LIMITS[limit], arm, r["boxes"], r["coverage"]["found"], r["strict"]["matches"],
                         *causes(r), r["box_kinds"]["fragment"], f"{o['inversions']} / {o['pairs']}"))
    out += table(("Page", "Limit", "Arm", "Boxes", "Found", "Strict", "Lost: rejected", "Lost: other",
                  "Fragments", "Order inversions / pairs"), rows)
    out += ["## Recognizer on raw-page crops, case-folded characters", ""]
    rows = []
    for name, arms in reads.items():
        for key, read in arms.items():
            total = sum(len(i["text"]) for i in load("recognition")["items"][name]["gold"])
            missed, edits, loss = (0, read["folded"], read["folded"]) if key == "gold" else page_loss(pages[name][key], read)
            limit, _, arm = key.partition("|")
            rows.append((PAGES[name], LIMITS.get(limit, "-"), arm or "gold", read["crops"], missed, edits,
                         f"{loss} / {total}"))
    out += table(("Page", "Limit", "Arm", "Crops", "Missed", "Edits", "Page loss"), rows)
    return "\n".join(out)


if __name__ == "__main__":
    path = HOSTED / "summary.md"
    if sys.argv[1:] == ["--check"]:
        if path.read_text() != summary():
            sys.exit("hosted/summary.md is stale")
    else:
        path.write_text(summary())
