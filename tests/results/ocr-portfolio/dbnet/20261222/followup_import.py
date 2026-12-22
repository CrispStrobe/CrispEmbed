"""Import the follow-up kernel's output and keep only compact evidence.

  python3 followup_import.py DOWNLOAD   check the output, write hosted/followup-*
  python3 followup_import.py --check    fail if the report or summary would change

The large page joins the 28 pages of hosted/gate-capture.json, so the pipeline comparison
covers all 29. That is only valid because runtime, models, pages and settings are the same,
which `same_setup` checks. Raw maps stay outside Git; the receipt has their SHA-256.
"""
import hashlib
import json
from pathlib import Path
import sys

import evaluate
import fragments
import gate_import
import gate_score as gs

OUT = evaluate.HERE / "hosted"
LARGE = "commons_test_ocr_document"
SAME = ("base", "detector", "recognizer", "model_sha256", "runtime_sha256")
CONTROLS = (("simple_form", "unset"), ("simple_form", "on"), ("commons_example_receipt", "unset"))


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def same_setup(new, old, receipt, before):
    """Differences in source, models or shared lane files between the two kernels."""
    bad = [k for k in SAME if new[k] != old[k]]
    bad += [k for k, v in before["overlay"].items() if receipt["overlay"].get(k) != v]
    return bad + [k for k in ("base", "ggml") if receipt[k] != before[k]]


def controls(capture, old):
    """Repeated runs against the first gate run. `detect` prints fewer decimals than `pipeline`."""
    short = lambda boxes: [[round(v, 3) for v in b[:4]] + [round(b[4], 5)] for b in boxes]
    near = lambda a, b: len(a) == len(b) and all(abs(x - y) < 0.0011 for p, q in zip(short(a), short(b)) for x, y in zip(p, q))
    boxes = {n: near(c["detector"], old[n]["arms"]["unset"]["detector"][0]["boxes"])
             for n, c in capture["candidates"].items() if n in old}
    return dict(
        detector_boxes_equal=sum(boxes.values()), detector_pages=len(boxes),
        detector_boxes_differ=[n for n, same in boxes.items() if not same],
        cli_text_equal={f"{n} {a}": capture["cli"].get(n, {}).get(a, {}).get("text") == old[n]["cli"][a]["text"]
                        for n, a in CONTROLS})


def by_column(page, rows):
    """Diagnostic for a page with two columns: the left half first, each in pipeline order."""
    half = page["size"][0] / 2
    left = [r for r in rows if r["box"][0] + r["box"][2] / 2 < half]
    return gs.text_score(page["text"], gs.assembled(left) + "\n" + gs.assembled([r for r in rows if r not in left]))


def report(capture, trace, plan):
    frozen = json.loads((evaluate.HERE / "gate_pages.json").read_text(encoding="utf-8"))
    labels = json.loads((evaluate.HERE / "labels.json").read_text(encoding="utf-8"))
    old = gate_import.unpack(load("gate-capture.json"))
    arms = capture["large"]["arms"]
    pages = dict(old["pages"], **({LARGE: dict(rc=0, arms=arms)} if arms else {}))
    pipeline = gs.score(frozen, labels, dict(old, pages=pages))
    out = dict(schema="det01-followup-report-v1", source=capture["source"], controls=controls(capture, old["pages"]),
               large=dict(row=pipeline["pages"].get(LARGE), rule=trace and trace["edits"], processes=capture["large"]["processes"]),
               totals={k: pipeline["totals"][k] for k in ("all", "without_large_page")}, missing=pipeline["missing"],
               candidate_geometry_differs=[n for n, c in capture["candidates"].items() if not c["same_geometry"]], cli={})
    gold = {p["name"]: p for p in frozen["pages"]}
    out["large"]["left_column_first"] = {a: by_column(gold[LARGE], arms[a]["regions"]) for a in ("unset", "on") if a in arms}
    for name, want in plan:
        have = capture["cli"].get(name, {})
        out["missing"] += [f"{name} cli {a}" for a in want if have.get(a, dict(rc=1))["rc"]]
        out["cli"][name] = dict(kind=gold[name]["kind"], arms={
            a: dict({k: r[k] for k in ("rc", "seconds", "peak_kb")}, regions=len(r["regions"]),
                    text=gs.text_score(gold[name]["text"], r["text"])) for a, r in have.items() if not r["rc"]})
        if "zero" in have:
            out["cli"][name]["zero_equals_unset"] = have["zero"]["text"] == have["unset"]["text"]
    return out


def group(name, kind):
    return name.rsplit("_", 1)[1] if kind == "synthetic" else kind


def summary(r):
    def line(label, count, a, b):
        t = lambda k: f"{a['text'][k]} / {b['text'][k]}"
        return (f"| {label} | {count} | {a['regions']} / {b['regions']} | {gs.rate(a['text'])} | {gs.rate(b['text'])} | {t('matched')} "
                f"| {t('extra')} | {a['seconds']:.1f} / {b['seconds']:.1f} | {a['peak_kb'] / 1024:.0f} / {b['peak_kb'] / 1024:.0f} |")
    lines = ["Edits are Levenshtein edits after case folding. Off / on is the gate state. Command line with its default scan "
             "cleanup, one process per run: seconds include loading, memory is the process peak (highest page in a group).", "",
             "| CLI pages | Count | Regions off / on | Edits off | Edits on | Matched words | Extra words | Seconds off / on | "
             "Peak MB off / on |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    pages, groups = [], {}
    for name, c in r["cli"].items():
        a = c["arms"]
        if {"unset", "on"} <= set(a):
            pages.append(line(name, 1, a["unset"], a["on"]))
            for g in (group(name, c["kind"]), "all"):
                groups.setdefault(g, []).append(a)
    for g, rows in groups.items():
        both = [dict(regions=sum(x[a]["regions"] for x in rows), seconds=sum(x[a]["seconds"] for x in rows),
                     peak_kb=max(x[a]["peak_kb"] for x in rows),
                     text={k: sum(x[a]["text"][k] for x in rows) for k in rows[0][a]["text"]}) for a in ("unset", "on")]
        lines.append(line(f"**{g}**", len(rows), *both))
    lines += pages + ["", "| Pipeline without cleanup | Count | Regions off / on | Edits off | Edits on | Matched words | "
                      "Extra words | Better, equal, worse |", "|---|---:|---:|---:|---:|---:|---:|---|"]
    for name, t in r["totals"].items():
        a = t["arms"]
        pair = lambda k: f"{a['unset'].get(k, 0)} / {a['on'].get(k, 0)}"
        lines.append(f"| {name} | {t['pages']} | {pair('regions')} | {gs.rate(a['unset'])} | {gs.rate(a['on'])} | {pair('matched')} "
                     f"| {pair('extra')} | {a['pages_better_equal_worse']} |")
    for a, t in r["large"]["left_column_first"].items():
        lines.append(f"| {LARGE}, gate {a}, left column first | 1 | | {gs.rate(t)} | | {t['matched']} | {t['extra']} | |")
    pairs = [(c["arms"]["unset"]["text"]["edits"], c["arms"]["on"]["text"]["edits"]) for c in r["cli"].values()
             if {"unset", "on"} <= set(c["arms"])]
    lines += ["", "CLI pages better, equal, worse with the gate: "
              f"{sum(b < a for a, b in pairs)}, {sum(b == a for a, b in pairs)}, {sum(b > a for a, b in pairs)}."]
    return "\n".join(lines + ["", f"Missing: {r['missing'] or 'none'}."]) + "\n"


def results(capture, trace):
    plan = [(n, a) for n, a in capture["plan"]]
    r = report(capture, trace, plan)
    return {"followup-report.json": gs.dump(r), "followup-summary.md": summary(r)}


def packed(capture):
    """Equal region and box lists of the large page are stored once."""
    page = gate_import.pack(dict(pages={LARGE: capture["large"]}))["pages"][LARGE]
    return dict(capture, large=page)


def unpacked(capture):
    return dict(capture, large=gate_import.unpack(dict(pages={LARGE: capture["large"]}))["pages"][LARGE])


def main(folder):
    import numpy as np
    from PIL import Image
    sys.path.insert(0, str(evaluate.HERE / "runner"))
    import followup_run
    folder = Path(folder)
    receipt = json.loads((folder / "receipt.json").read_text(encoding="utf-8"))
    for name, digest in receipt["outputs"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{name} differs from the kernel's receipt")
    if not receipt.get("finished") or any(s["rc"] for s in receipt["steps"].values()):
        raise SystemExit("the kernel did not finish cleanly")
    capture = json.loads((folder / "followup-capture.json").read_text(encoding="utf-8"))
    bad = same_setup(capture["source"], load("gate-capture.json")["source"], receipt, load("gate-receipt.json"))
    if bad:
        raise SystemExit(f"setup differs from the gate run: {bad}")
    if unpacked(packed(capture)) != capture:
        raise SystemExit("packing lost data")
    capture["plan"] = [[n, list(a)] for n, a in followup_run.PLAN]
    page = next(p for p in json.loads((evaluate.HERE / "gate_pages.json").read_text(encoding="utf-8"))["pages"] if p["name"] == LARGE)
    arms, trace = capture["large"]["arms"], None
    if {"unset", "on"} <= set(arms):
        gray = np.array(Image.open(fragments.ROOT / page["image"]).convert("L"))
        trace = fragments.trace(page, arms["unset"]["regions"], arms["on"]["regions"], gray)
    files = dict(results(capture, trace), **{"followup-capture.json": gs.dump(packed(capture)),
                                             "followup-large-fragments.json": gs.dump(trace),
                                             "followup-receipt.json": json.dumps(receipt, indent=1) + "\n"})
    for name, text in files.items():
        (OUT / name).write_text(text)


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        for name, text in results(unpacked(load("followup-capture.json")), load("followup-large-fragments.json")).items():
            if (OUT / name).read_text(encoding="utf-8") != text:
                raise SystemExit(f"{name} is stale")
    else:
        main(*sys.argv[1:])
