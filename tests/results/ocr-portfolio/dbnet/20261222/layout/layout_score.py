"""Import and score the layout run. No inference, one thread.

  python3 layout_score.py import DOWNLOAD   check the kernel output, write capture.json and receipt.json
  python3 layout_score.py                   write report.json and SUMMARY.md from capture.json
  python3 layout_score.py --check           fail if either would change

Measures, roles and the failure criterion are those of PREREGISTRATION.md.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import table_rule  # puts order/ on the path
import rule
import collect
import score as order_score
from score import evaluate, gate_import, gs, inversions

HERE = Path(__file__).resolve().parent
LANE, ROOT = evaluate.HERE, evaluate.ROOT
GUARDED = ("table", "counterexample", "receipt", "invoice", "form", "single_column")
MAIN = ("rows", "rule", "table_rule")
load = lambda path: json.loads(Path(path).read_text())


def words(text):
    return re.findall(r"[^\W_]{3,}", text.casefold())


def word_inversions(gold, texts, order):
    """Inverted pairs and number of words that occur once in the gold text and once in the output."""
    want, got = words(gold), [words(t) for t in texts]
    count, seen = Counter(want), Counter(w for t in got for w in t)
    place = {w: k for k, w in enumerate(want) if count[w] == seen[w] == 1}
    return inversions([place[w] for i in order for w in got[i] if w in place]), len(place)


def block_order(blocks, boxes):
    """The gold block of each box, or None if its centre is in no block or in several."""
    out = []
    for b in boxes:
        hits = [k for k, block in enumerate(blocks) if block.get("bbox") and table_rule.inside(b, block["bbox"])]
        out.append(hits[0] if len(hits) == 1 else None)
    return out


def scaled(areas, size, target):
    fx, fy = target[0] / size[0], target[1] / size[1]
    return [[a[0] * fx, a[1] * fy, a[2] * fx, a[3] * fy] for a in areas]


def orders(boxes, areas, other, gold):
    """Every order of the same boxes, and the two identities that must hold."""
    everything = range(len(boxes))
    out = dict(rows=evaluate.rows_order(boxes), rule=rule.order(boxes),
               table_rule=table_rule.order(boxes, table_rule.members(boxes, areas)),
               other_layout=table_rule.order(boxes, table_rule.members(boxes, other)))
    if gold:
        out["gold_table"] = table_rule.order(boxes, table_rule.members(boxes, gold))
    assert all(sorted(o) == list(everything) for o in out.values())
    return out, dict(no_table_is_rule=table_rule.order(boxes) == out["rule"],
                     all_table_is_rows=table_rule.order(boxes, everything) == out["rows"])


def coverage(boxes, areas, gold):
    found, true = table_rule.members(boxes, areas), table_rule.members(boxes, gold)
    share = len(found & true) / len(true) if true else None
    return dict(boxes_in_gold_table=len(true), found=len(found & true), false=len(found - true),
                share=share and round(share, 4),
                result="no boxes" if share is None else "missed" if share < 0.5 else "partial" if share < 0.9 else "found")


def score(capture):
    pages = load(HERE / "pages.json")
    corpus = {p["id"]: p for p in load(ROOT / "docs/ocr-gold-corpus-v1.json")["pages"]}
    texts = {p["name"]: p["text"] for p in load(LANE / "gate_pages.json")["pages"]}
    before = gate_import.unpack(load(LANE / "hosted/gate-capture.json"))["pages"]
    before.update(gate_import.unpack(dict(pages={order_score.LARGE: load(LANE / "hosted/followup-capture.json")["large"]}))["pages"])
    size = {p["name"]: p["size"] for p in pages["pages"]}
    names = [p["name"] for p in pages["pages"]]
    low = {n: [dict(label=r[0], confidence=r[1], box=r[2:]) for r in runs[0]["regions"]]
           for n, runs in capture["layout"].items()}
    tables = {n: [r["box"] for r in rs if r["label"] == "table" and r["confidence"] >= pages["layout_model"]["threshold"]]
              for n, rs in low.items()}
    report = dict(schema="det01-layout-report-v1", source=capture["source"], blocked=capture["blocked"],
                  skipped=capture["skipped"], captured={}, captured_boxes={}, simulated={}, layout={}, missing=[])
    for page in pages["pages"]:
        name, role, gold = page["name"], page["role"], page["tables"] or []
        if name not in low:
            report["missing"].append(f"{name} layout")
            continue
        top = {}
        for r in low[name]:
            top[r["label"]] = max(top.get(r["label"], 0), round(r["confidence"], 4))
        runs = capture["layout"][name]
        report["layout"][name] = dict(role=role, tables=len(tables[name]), best_scores=top, ms=[r["ms"] for r in runs],
                                      repeats_equal=runs[0]["regions"] == runs[1]["regions"])
        k = names.index(name)
        donor = next((n for n in names[k + 1:] + names[:k] if tables.get(n)), None)
        other = scaled(tables[donor], size[donor], page["size"]) if donor else []

        def row(boxes, areas):
            got, same = orders(boxes, areas, other, gold)
            out = dict(role=role, boxes=len(boxes), tables=len(areas), other_layout_from=donor, checks=same,
                       rule_changes_order=got["rule"] != got["rows"], table_rule_changes_order=got["table_rule"] != got["rows"])
            if gold:
                out["table"] = coverage(boxes, areas, gold)
            return got, out

        if page["route"] == "pipeline":
            data = capture["pipeline"].get(name)
            if not data or "boxes" not in data:
                report["missing"].append(f"{name} pipeline")
            else:
                text = texts.get(name) or "\n".join(b["text"] for b in corpus[name]["blocks"])
                areas = [r["box"] for r in data["layout"] if r["label"] == "table"]
                got, out = row(data["boxes"], areas)
                if data["not_comparable"]:
                    raise SystemExit(f"{name}: {data['not_comparable']}")
                out["characters"] = len(gs.norm(text))
                out["edits"] = {k: gs.text_score(text, "\n".join(data["text"][i].strip() for i in o))["edits"]
                                for k, o in got.items()}
                pairs = {k: word_inversions(text, data["text"], o) for k, o in got.items()}
                out.update(word_inversions={k: v[0] for k, v in pairs.items()}, unique_words=pairs["rows"][1])
                near = lambda a, b: len(a) == len(b) and all(
                    x["label"] == y["label"] and max(abs(u - v) for u, v in zip(x["box"], y["box"])) < 0.01 for x, y in zip(a, b))
                keep = [r for r in low[name] if r["confidence"] >= pages["layout_model"]["threshold"]]
                out["checks"].update(runtime_order_is_rows=data["reading_order"] == got["rows"],
                                     same_table_members=table_rule.members(data["boxes"], areas) == set(data["in_table"]),
                                     same_regions_as_layout_only=near(data["layout"], keep))
                if name in before:
                    old = before[name]["arms"]["on"]["regions"]
                    out["checks"]["same_boxes_and_text_as_before"] = same_regions(
                        data, dict(boxes=[[x, y, x + w, y + h] for x, y, w, h, *_ in (r["box"] for r in old)],
                                   text=[r["text"] for r in old]))
                plain = capture["no_layout"].get(name)
                if plain:
                    out["without_layout"] = dict(same_boxes_and_text=same_regions(data, plain), ms=plain["ms"], peak_kb=plain["peak_kb"])
                out.update(ms=data["ms"], stage_ms=data["stage_ms"], peak_kb=data["peak_kb"])
                report["captured"][name] = out
        elif name not in capture["boxes"]:
            report["missing"].append(f"{name} boxes")
        else:
            boxes = [[x, y, x + w, y + h] for x, y, w, h, _ in capture["boxes"][name]["boxes"]]
            got, out = row(boxes, tables[name])
            block = block_order(corpus[name]["blocks"], boxes)
            out["left_out"] = block.count(None)
            out["block_inversions"] = {k: inversions([block[i] for i in o if block[i] is not None]) for k, o in got.items()}
            report["captured_boxes"][name] = out
        if page["set"] == "wikisource":
            boxes, _, dropped = order_score.simulate(corpus[name])
            got, out = row(boxes, tables[name])
            report["simulated"][name] = dict(out, blocks_left_out=dropped, inversions={k: inversions(o) for k, o in got.items()})
    report["verdict"] = verdict(report)
    return report


def same_regions(a, b):
    return a["text"] == b["text"] and len(a["boxes"]) == len(b["boxes"]) and all(
        abs(u - v) < 0.01 for x, y in zip(a["boxes"], b["boxes"]) for u, v in zip(x, y))


def verdict(r):
    worse = {}
    for kind, measures, roles in (("captured", ("edits", "word_inversions"), GUARDED),
                                  ("captured_boxes", ("block_inversions",), ("table",))):
        for name, page in r[kind].items():
            for m in measures:
                for k in ("rule", "table_rule"):
                    if page["role"] in roles and page[m][k] > page[m]["rows"]:
                        worse.setdefault(k, []).append([name, m, page[m]["rows"], page[m][k]])
    key = r["captured"].get("en-2col-eb1911-v25-5")
    contributor = key["table"]["result"] if key else "not captured"
    refuted = contributor == "missed" or bool(worse.get("table_rule"))
    return dict(contributor_table=contributor, worse=worse, refuted=refuted, complete=not r["missing"],
                result="refuted" if refuted else "not refuted" if not r["missing"] else "incomplete",
                failed_checks=[[k, n, c] for k in ("captured", "captured_boxes", "simulated") for n, p in r[k].items()
                               for c, ok in p["checks"].items() if not ok])


def summary(r):
    v = r["verdict"]
    lines = [f"Result: **{v['result']}**. Contributor table: {v['contributor_table']}. Missing runs: {len(r['missing'])}. "
             f"Failed control checks: {len(v['failed_checks'])}.", ""]
    names = dict(rows="Rows", rule="Rule", table_rule="Rule with tables", other_layout="Other page's layout", gold_table="Gold tables")
    head = " | ".join(names.values())
    cells = lambda d: " | ".join(str(d.get(k, "")) for k in names)
    table = lambda p: "{result}, {found} of {boxes_in_gold_table}".format(**p["table"]) if "table" in p else f"{p['tables']} detected"
    for kind, title, measures in (("captured", "Captured pages", ("edits", "word_inversions")),
                                  ("captured_boxes", "Captured boxes without text", ("block_inversions",)),
                                  ("simulated", "Simulated boxes with captured layout", ("inversions",))):
        for m in measures:
            lines += [f"**{title}: {m.replace('_', ' ')}**", "", f"| Page | Role | Table | {head} |", "|---|---|---|" + "---:|" * len(names)]
            same = 0
            for name, p in r[kind].items():
                if len({p[m][k] for k in names if k in p[m]}) == 1 and not p["tables"] and "table" not in p:
                    same += 1
                    continue
                lines.append(f"| {name} | {p['role'].replace('_', ' ')} | {table(p)} | {cells(p[m])} |")
            if m == "edits":
                total = {k: sum(p[m][k] for p in r[kind].values()) for k in MAIN + ("other_layout",)} if r[kind] else {}
                lines.append(f"| **All {len(r[kind])} pages** | | | {cells(total)} |")
            lines += ["", f"{same} more pages have no detected table and the same value in every order.", ""]
    return "\n".join(lines)


def compact(folder):
    """Check a download against its receipt and keep what scoring needs."""
    receipt = load(folder / "receipt.json")
    for name, digest in receipt["outputs"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{name} differs from the kernel's receipt")
    raw = load(folder / "layout-raw.json")
    for kind in ("pipeline", "no_layout"):
        for name, run in raw[kind].items():
            if run["rc"]:
                continue
            review = load(folder / f"{name}.{kind}.review.json")
            page = collect.collect(review)
            page.pop("schema")
            if review["geometry"]["cleanup_applied"] or len(page["boxes"]) != run["regions"]:
                raise SystemExit(f"{name}: unexpected review")
            run.update(page, stage_ms=round(sum(s["elapsed_ms"] for s in review["stages"]), 1))
    return raw, receipt


if __name__ == "__main__":
    if sys.argv[1:2] == ["import"]:
        raw, receipt = compact(Path(sys.argv[2]))
        if json.loads(gs.dump(raw)) != raw:
            raise SystemExit("packing lost data")
        (HERE / "capture.json").write_text(gs.dump(raw))
        (HERE / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    report = score(load(HERE / "capture.json"))
    for name, text in (("report.json", gs.dump(report)), ("SUMMARY.md", summary(report))):
        if sys.argv[1:] == ["--check"]:
            if (HERE / name).read_text() != text:
                raise SystemExit(f"{name} is stale")
        else:
            (HERE / name).write_text(text)
