"""Post hoc: the same scoring with layout regions put back on the page. No inference, one thread.

  python3 corrected.py           write corrected-report.json and CORRECTED.md
  python3 corrected.py --check   fail if either would change

The captured build scales RT-DETRv2 regions twice. detect() returns page pixels (src/layout_detect.cpp:2337)
and heron_detect_rgb() then divides by 640 / page size (:2406-2416). The factor comes from the source and
is the same for every region of a page, so the regions are multiplied by 640 / page size. Nothing is fitted.

This was found after the registered result was known. SUMMARY.md stays the registered result. Rule,
roles, threshold, measures and criterion are unchanged, and this report cannot confirm the change: it
says what a new registered run should expect.
"""
import copy
import json
import struct
import sys

import layout_score as ls
import table_rule

INPUT = 640  # model input, both sides


def unscale(box, size):
    fx, fy = INPUT / size[0], INPUT / size[1]
    return [box[0] * fx, box[1] * fy, box[2] * fx, box[3] * fy]


def correct(capture, sizes):
    source = capture["source"]
    if (source["base"] != "cb5f1d3b78d00725e23aa9aded27e927a0782024" or
            source["commit"] != "5d4af3497d2e40c0292b548fe84c43a5422db255"):
        raise ValueError("Only the original double-scaled capture can be corrected")
    out = copy.deepcopy(capture)
    for name, runs in out["layout"].items():
        for run in runs:
            run["regions"] = [r[:2] + unscale(r[2:], sizes[name]) for r in run["regions"]]
    for kind in ("pipeline", "no_layout"):
        for name, run in out[kind].items():
            for r in run["layout"] or []:
                r["box"] = unscale(r["box"], sizes[name])
            tables = [r["box"] for r in run["layout"] or [] if r["label"] == "table"]
            run["in_table"] = sorted(table_rule.members(run["boxes"], tables)) if run["layout"] is not None else run["in_table"]
    return out


def placement(capture, sizes, threshold):
    """Evidence for the correction that uses neither gold text nor any order."""
    regions = inside = boxes = covered = 0
    for name, runs in capture["layout"].items():
        w, h = sizes[name]
        areas = [r[2:] for r in runs[0]["regions"] if r[1] >= threshold]
        regions += len(areas)
        inside += sum(a[0] >= -0.02 * w and a[1] >= -0.02 * h and a[2] <= 1.02 * w and a[3] <= 1.02 * h for a in areas)
        if name in capture["pipeline"]:
            page = capture["pipeline"][name]["boxes"]
            boxes += len(page)
            covered += len(table_rule.members(page, areas))
    return dict(regions=regions, regions_on_page=inside, text_boxes=boxes, text_boxes_in_a_region=covered)


def runtime_rows(boxes):
    """src/ocr_reading_order.h rows() in 32-bit floats. evaluate.rows_order uses 64-bit."""
    f = lambda v: struct.unpack("f", struct.pack("f", v))[0]
    x, y, h = [f(b[0]) for b in boxes], [f(b[1]) for b in boxes], [f(b[3] - b[1]) for b in boxes]
    cy = [f(a + f(0.5 * b)) for a, b in zip(y, h)]
    out, row = [], []
    for i in sorted(range(len(boxes)), key=lambda i: (cy[i], x[i], i)):
        if row and f(cy[i] - cy[row[0]]) > max(4.0, f(0.5 * min(h[row[0]], h[i]))):
            out += sorted(row, key=lambda k: (x[k], k))
            row = []
        row.append(i)
    return out + sorted(row, key=lambda k: (x[k], k))


def main():
    pages = ls.load(ls.HERE / "pages.json")
    sizes = {p["name"]: p["size"] for p in pages["pages"]}
    capture = ls.load(ls.HERE / "capture.json")
    fixed = correct(capture, sizes)
    report = ls.score(fixed)
    report["schema"] = "det01-layout-corrected-report-v1"
    report["post_hoc"] = True
    threshold = pages["layout_model"]["threshold"]
    report["placement"] = dict(as_captured=placement(capture, sizes, threshold), corrected=placement(fixed, sizes, threshold))
    report["runtime_order_is_float32_rows"] = {
        n: d["reading_order"] == runtime_rows(d["boxes"]) for n, d in capture["pipeline"].items()}
    v = report["verdict"]
    text = ("**Post hoc. The registered result is in [`SUMMARY.md`](SUMMARY.md) and stays as it is.** Regions are corrected for the "
            "runtime's double scaling; see `corrected.py`.\n\n" + ls.summary(report).replace("Result: **", "Criterion applied to corrected regions: **", 1))
    text += "\n| Placement | Regions on the page | Text boxes in a region |\n|---|---:|---:|\n" + "".join(
        f"| {k.replace('_', ' ')} | {p['regions_on_page']} of {p['regions']} | {p['text_boxes_in_a_region']} of {p['text_boxes']} |\n"
        for k, p in report["placement"].items())
    for name, new in (("corrected-report.json", ls.gs.dump(report)), ("CORRECTED.md", text)):
        path = ls.HERE / name
        if sys.argv[1:] == ["--check"]:
            if path.read_text() != new:
                raise SystemExit(f"{name} is stale")
        else:
            path.write_text(new)


if __name__ == "__main__":
    main()
