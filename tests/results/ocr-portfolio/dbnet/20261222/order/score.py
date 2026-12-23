"""Compare reading orders on identical boxes and text. No inference, no image, one thread.

  python3 score.py           write report.json and SUMMARY.md
  python3 score.py --check   fail if either would change

The rule and what it was expected to do are in PREREGISTRATION.md, committed before this file.
"""
from bisect import bisect_left, insort
import json
from pathlib import Path
import sys

import rule  # puts the lane folder on the path
import evaluate
import gate_import
import gate_score as gs

HERE = Path(__file__).resolve().parent
ROOT = evaluate.ROOT
LARGE = "commons_test_ocr_document"
MARKER = ROOT / "tests/results/marker/upstream-model-free-attempt-2"
BLIND, MANUAL = ("rows", "rule", "marker"), "left_half_first"


def marker(boxes, width):
    """column_cut and the two-column branch of reading_order in src/marker_document.cpp, with
    boxes as units and the median box height as body font. It was built for paragraphs."""
    ids = sorted(range(len(boxes)), key=lambda i: (boxes[i][1], boxes[i][0], i))
    if len(ids) < 4:
        return ids
    font, best, cut = rule.median(b[3] - b[1] for b in boxes), 0, None
    units = [b for b in boxes if b[2] - b[0] <= 0.7 * width]
    for index in range(20, 81):
        x = width * index / 100
        left = [b for b in units if b[2] <= x - 0.008 * width]
        right = [b for b in units if b[2] > x - 0.008 * width and b[0] >= x + 0.008 * width]
        if min(len(left), len(right)) < 2:
            continue
        overlap = min(max(b[3] for b in s) for s in (left, right)) - max(min(b[1] for b in s) for s in (left, right))
        value = 3 * min(len(left), len(right)) - 8 * (len(units) - len(left) - len(right)) - abs(index - 50) * 0.001
        if overlap >= 2 * font and value > best:
            best, cut = value, x
    if best < 6:
        return ids
    out, left, right = [], [], []
    for i in ids:
        x0, x1 = boxes[i][0], boxes[i][2]
        if x0 < cut < x1:
            out, left, right = out + left + right + [i], [], []
        else:
            (left if (x0 + x1) / 2 < cut else right).append(i)
    return out + left + right


def left_half_first(boxes, width):
    """Manual control. A person chose it after seeing the large page."""
    sides = [[i for i, b in enumerate(boxes) if ((b[0] + b[2]) / 2 < width / 2) == left] for left in (True, False)]
    return [s[k] for s in sides for k in evaluate.rows_order([boxes[i] for i in s])]


def orders(boxes, width):
    out = dict(rows=evaluate.rows_order(boxes), rule=rule.order(boxes), marker=marker(boxes, width),
               left_half_first=left_half_first(boxes, width))
    assert all(sorted(o) == list(range(len(boxes))) for o in out.values())
    return out


def text_row(gold, regions, width):
    """Page edits for each order of the same regions."""
    boxes = [[x, y, x + w, y + h] for x, y, w, h, *_ in (r["box"] for r in regions)]
    got = orders(boxes, width)
    return dict(regions=len(boxes), characters=len(gs.norm(gold)), rule_changes_order=got["rule"] != got["rows"],
                edits={k: gs.text_score(gold, "\n".join(regions[i]["text"].strip() for i in o))["edits"]
                       for k, o in got.items()})


def inversions(order):
    seen, total = [], 0
    for i in order:
        total += len(seen) - bisect_left(seen, i)
        insort(seen, i)
    return total


def order_row(boxes, width, **extra):
    """Inverted pairs for each order. The boxes are given in the true order."""
    got, n = orders(boxes, width), len(boxes)
    return dict(extra, boxes=n, pairs=n * (n - 1) // 2, rule_changes_order=got["rule"] != got["rows"],
                inversions={k: inversions(o) for k, o in got.items()})


def fill(texts, areas):
    """Word boxes for texts in areas, at the largest common line pitch that fits."""
    pitch = max(a[3] - a[1] for a in areas)
    while pitch >= 1:
        out = []
        for text, (x0, y0, x1, y1) in zip(texts, areas):
            x, y = x0, y0
            for part in text.split("\n"):
                for word in part.split():
                    w = 0.4 * pitch * len(word)
                    if x > x0 and x + w > x1:
                        x, y = x0, y + pitch
                    out.append([x, y, x + w, y + 0.8 * pitch])
                    x += w + 0.4 * pitch
                x, y = x0, y + pitch if part.split() else y
            if y > y1 + 1e-6 or any(b[2] > x1 + 1e-6 for b in out[-len(text.split()):]):
                break
        else:
            return out
        pitch *= 0.98
    return None


def simulate(page):
    """Gold words placed in the real box of each block, in gold order. Blocks that have no
    box or no room for their text are left out and counted. Also returns the table boxes."""
    boxes, tables, dropped = [], set(), 0
    for block in page["blocks"]:
        if not block["text"].split():
            continue
        if not block.get("bbox"):
            dropped += 1
            continue
        x0, y0, x1, y1 = block["bbox"]
        texts, areas, grid = [block["text"]], [block["bbox"]], block.get("table")
        if grid and grid.get("cells"):
            w, h = (x1 - x0) / grid["cols"], (y1 - y0) / grid["rows"]
            cells = [c for c in grid["cells"] if c["text"].split()]
            texts = [c["text"] for c in cells]
            areas = [[x0 + c["col"] * w, y0 + c["row"] * h, x0 + (c["col"] + c.get("colspan", 1)) * w,
                      y0 + (c["row"] + c.get("rowspan", 1)) * h] for c in cells]
        words = fill(texts, areas)
        dropped += words is None
        if grid:
            tables.update(range(len(boxes), len(boxes) + len(words or [])))
        boxes += words or []
    return boxes, tables, dropped


def in_columns(boxes):
    """Boxes that the rule reads as part of a side of its first corridor."""
    segments = rule.split(boxes, list(range(len(boxes))), rule.median(b[3] - b[1] for b in boxes)) or []
    return {i for s in segments if len(s) == 2 for side in s for i in side}


def frozen_pages():
    load = lambda name: json.loads((evaluate.HERE / name).read_text(encoding="utf-8"))
    gate = gate_import.unpack(load("hosted/gate-capture.json"))["pages"]
    follow = load("hosted/followup-capture.json")
    gate[LARGE] = gate_import.unpack(dict(pages={LARGE: follow["large"]}))["pages"][LARGE]
    out = {}
    for page in load("gate_pages.json")["pages"]:
        name, width = page["name"], page["size"][0]
        cli = follow["cli"][name]
        row = out[name] = dict(kind=page["kind"], pipeline={}, cli={})
        for state in ("unset", "on"):
            row["pipeline"][state] = text_row(page["text"], gate[name]["arms"][state]["regions"], width)
            # Command-line boxes are pixels of the cleaned page, which can differ in width.
            row["cli"][state] = text_row(page["text"], cli[state]["regions"],
                                         cli[state]["geometry"]["recognition_width"] or width)
            # Reordering by rows must give back the text that the command line printed.
            row["cli"][state]["rows_equal_printed_text"] = row["cli"][state]["edits"]["rows"] == gs.text_score(
                page["text"], cli[state]["text"])["edits"]
    return out


def holdouts():
    corpus = json.loads((ROOT / "docs/ocr-gold-corpus-v1.json").read_text(encoding="utf-8"))["pages"]
    out = dict(cord={}, wikisource={}, wikisource_partial={}, marker={})
    for page in corpus:
        width, columns = page["image"]["width"], "multi-column" in page["tags"]
        if page["source"] == "cord-v2":
            boxes = [c["bbox"] for b in page["blocks"] for c in ((b.get("table") or {}).get("cells") or [b])]
            out["cord"][page["id"]] = order_row(boxes, width)
            continue
        boxes, tables, dropped = simulate(page)
        if len(boxes) > 1:
            text = [b for b in page["blocks"] if b["text"].split()]
            group = "wikisource" if all(b.get("bbox") for b in page["blocks"]) else "wikisource_partial"
            row = out[group][page["id"]] = order_row(boxes, width, columns=columns, blocks=len(text), dropped_blocks=dropped)
            if row["rule_changes_order"]:
                # Diagnosis only, added after the first scoring. The rule never sees it.
                read = in_columns(boxes)
                row["read_as_columns"] = dict(boxes=len(read), in_labelled_table=len(read & tables))
    for case in json.loads((ROOT / "tests/fixtures/marker/expected.json").read_text(encoding="utf-8"))["cases"]:
        folder = MARKER / case["id"]
        if not folder.exists():
            continue
        pages = json.loads((folder / "provider.json").read_text(encoding="utf-8"))
        sizes = [p["bbox"] for p in json.loads((folder / "document.json").read_text(encoding="utf-8"))["children"]]
        for k, page in enumerate(pages):
            truth = ["".join(t.split()) for t in case["text_lines_by_page"][k]]
            place = lambda line: next(i for i, t in enumerate(truth) if "".join(line["text"].split()).startswith(t))
            lines = sorted(page["lines"], key=place)
            out["marker"][f"{case['id']}-{k + 1}"] = order_row([line["bbox"] for line in lines], sizes[k][2])
    return out


def totals(rows, key):
    return dict(pages=len(rows), **{k: sum(r[key][k] for r in rows) for k in (*BLIND, MANUAL)},
                rule_changed=sum(r["rule_changes_order"] for r in rows),
                better_equal_worse={k: [sum((r[key][k] > r[key]["rows"]) - (r[key][k] < r[key]["rows"]) == s for r in rows)
                                        for s in (-1, 0, 1)] for k in ("rule", "marker", MANUAL)})


def build():
    frozen, held = frozen_pages(), holdouts()
    return dict(
        schema="det01-order-report-v1", constants=dict(gap=rule.GAP, min_rows=rule.MIN_ROWS, overlap=rule.OVERLAP, run=rule.RUN),
        totals=dict(
            frozen={f"{route} {state}": totals([r[route][state] for r in frozen.values()], "edits")
                    for route in ("pipeline", "cli") for state in ("unset", "on")},
            holdout={g: totals(list(rows.values()), "inversions") for g, rows in held.items()}),
        frozen=frozen, holdout=held)


def summary(r):
    names = {"rows": "Row order", "rule": "Rule", "marker": "Marker cut", MANUAL: "Left half first (manual)"}
    head = " | ".join(names.values())
    cells = lambda v: " | ".join(str(v[k]) for k in names)
    lines = ["Edits on identical boxes and text; only the order differs. `unset` and `on` are the state of the box score gate.", "",
             f"| Frozen pages | Pages | {head} | Rule: better, equal, worse |", "|---|---:|---:|---:|---:|---:|---|"]
    for name, t in r["totals"]["frozen"].items():
        lines.append(f"| {name} | {t['pages']} | {cells(t)} | {t['better_equal_worse']['rule']} |")
    lines += ["", f"| Page where an order differs in edits | Regions | {head} |", "|---|---:|---:|---:|---:|---:|"]
    for name, page in r["frozen"].items():
        for route in ("pipeline", "cli"):
            for state, a in page[route].items():
                if len(set(a["edits"].values())) > 1:
                    lines.append(f"| {name}, {route} {state} | {a['regions']} | {cells(a['edits'])} |")
    lines += ["", "Inverted pairs on the holdouts.", "", f"| Holdout | Pages | {head} | Rule: better, equal, worse |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for name, t in r["totals"]["holdout"].items():
        lines.append(f"| {name} | {t['pages']} | {cells(t)} | {t['better_equal_worse']['rule']} |")
    lines += ["", f"| Holdout page changed by the rule or tagged multi-column | Boxes | {head} |", "|---|---:|---:|---:|---:|---:|"]
    for group, rows in r["holdout"].items():
        for name, a in rows.items():
            if a["rule_changes_order"] or a.get("columns"):
                note = f", {a['dropped_blocks']} of {a['blocks']} blocks left out" if a.get("dropped_blocks") else ""
                lines.append(f"| {name}{note} | {a['boxes']} | {cells(a['inversions'])} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    report = build()
    for name, text in (("report.json", gs.dump(report)), ("SUMMARY.md", summary(report))):
        if sys.argv[1:] == ["--check"]:
            if (HERE / name).read_text(encoding="utf-8") != text:
                raise SystemExit(f"{name} is stale")
        else:
            (HERE / name).write_text(text)
