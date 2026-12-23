"""Import the finished gate run and keep only compact evidence.

  python3 gate_import.py DOWNLOAD   check the kernel output, write hosted/gate-*
  python3 gate_import.py --check    fail if the report or summary would change

Identical region and box lists are stored once per page, so equal arms share an index.
"""
import hashlib
import json
from pathlib import Path
import sys

import evaluate
import gate_score as gs

OUT = evaluate.HERE / "hosted"


def pack(capture):
    pages = {}
    for name, page in capture["pages"].items():
        lists = []

        def index(value):
            if value not in lists:
                lists.append(value)
            return lists.index(value)
        arms = {a: dict(d, regions=index(d["regions"]), detector=[dict(x, boxes=index(x["boxes"])) for x in d["detector"]])
                for a, d in page["arms"].items()}
        pages[name] = dict(page, arms=arms, lists=lists)
    return dict(capture, pages=pages)


def unpack(packed):
    pages = {}
    for name, page in packed["pages"].items():
        page = dict(page)
        lists = page.pop("lists")
        page["arms"] = {a: dict(d, regions=lists[d["regions"]],
                                detector=[dict(x, boxes=lists[x["boxes"]]) for x in d["detector"]])
                        for a, d in page["arms"].items()}
        pages[name] = page
    return dict(packed, pages=pages)


def results(capture):
    load = lambda name: json.loads((evaluate.HERE / name).read_text(encoding="utf-8"))
    report = gs.score(load("gate_pages.json"), load("labels.json"), capture)
    return {"gate-report.json": gs.dump(report), "gate-summary.md": gs.summary(report)}


def main(argument):
    if argument == "--check":
        for name, text in results(unpack(json.loads((OUT / "gate-capture.json").read_text(encoding="utf-8")))).items():
            if (OUT / name).read_text(encoding="utf-8") != text:
                raise SystemExit(f"{name} is stale")
        return
    folder = Path(argument)
    receipt = json.loads((folder / "receipt.json").read_text(encoding="utf-8"))
    for name, digest in receipt["outputs"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{name} differs from the kernel's receipt")
    if not receipt["finished"] or any(s["rc"] for s in receipt["steps"].values()):
        raise SystemExit("the kernel did not finish cleanly")
    capture = json.loads((folder / "gate-capture.json").read_text(encoding="utf-8"))
    if unpack(pack(capture)) != capture:
        raise SystemExit("packing lost data")
    files = dict(results(capture), **{"gate-capture.json": gs.dump(pack(capture)),
                                      "gate-receipt.json": json.dumps(receipt, indent=1) + "\n"})
    for name, text in files.items():
        (OUT / name).write_text(text)


if __name__ == "__main__":
    main(sys.argv[1])
