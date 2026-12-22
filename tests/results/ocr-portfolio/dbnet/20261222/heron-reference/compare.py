"""Score original Heron against the pre-fix capture and its inverse scaling."""
import base64
import collections
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
import zlib

import reference

HERE = Path(__file__).resolve().parent
LAYOUT = HERE.parent / "layout"


def iou(a, b):
    x, y, r, s = a
    X, Y, R, S = b
    overlap = max(0, min(r, R) - max(x, X)) * max(0, min(s, S) - max(y, Y))
    total = max(0, r - x) * max(0, s - y) + max(0, R - X) * max(0, S - Y)
    return overlap / (total - overlap) if overlap else 0.


def match(a, b):
    pairs = [(iou(u[2:], v[2:]), i, j) for i, u in enumerate(a)
             for j, v in enumerate(b) if u[0] == v[0]]
    left, right, hits = set(), set(), []
    for score, i, j in sorted(pairs, reverse=True):
        if score < 0.5:
            break
        if i not in left and j not in right:
            hits.append(score)
            left.add(i)
            right.add(j)
    return hits


def decode(log):
    data = [json.loads(zlib.decompress(base64.b64decode(x))) for x in
            re.findall(rb"HERON1 ([a-zA-Z0-9+/=]+)", log)]
    if not data or data[-1] != {"finished": True} or data[0].get("revision") != reference.MODEL:
        raise ValueError("Incomplete or unexpected run")
    return dict(environment=data[0], pages=data[1:-1])


def score(data):
    load = lambda name: json.loads((LAYOUT / name).read_text(encoding="utf-8"))
    pages = {p["name"]: p for p in load("pages.json")["pages"] if p["set"] == "wikisource"}
    capture = (LAYOUT / "capture.json").read_bytes()
    if hashlib.sha256(capture).hexdigest() != "9d1324bda7a4578900a87e0d55396080b525c0f5eef61e45b69f690cc3af003b":
        raise ValueError("Expected the frozen 47-page capture")
    raw = json.loads(capture)
    if raw["source"]["base"] != "cb5f1d3b78d00725e23aa9aded27e927a0782024":
        raise ValueError("Expected pre-fix capture")
    if sorted(pages) != sorted(r["name"] for r in data["pages"]):
        raise ValueError("Missing or repeated page")
    env = data["environment"]
    if (env["base"], env["ggml"], env["revision"]) != (reference.BASE, reference.GGML, reference.MODEL):
        raise ValueError("Unexpected revision")
    result = dict(missing=[], pages={}, totals={})
    pooled = collections.defaultdict(list)
    comparisons = [("captured", "original"), ("corrected", "original"),
                   ("corrected", "native"), ("native", "original")]
    if "onnx" in env:
        if env["onnx"] != reference.ONNX:
            raise ValueError("Unexpected ONNX export")
        comparisons += [("torch_best", "native"), ("onnx", "rounded"), ("rounded", "native"), ("onnx", "torch_best"),
                        ("corrected", "torch_best"), ("corrected", "onnx")]
    for row in data["pages"]:
        name = row["name"]
        if row.get("missing"):
            result["missing"].append(name)
            continue
        if row["sha256"] != pages[name]["sha256"]:
            raise ValueError("Image mismatch")
        w, h = pages[name]["size"]
        old = [b for b in raw["layout"][name][0]["regions"] if b[1] >= 0.3]
        fixed = [[label, s, x * 640 / w, y * 640 / h, r * 640 / w, t * 640 / h]
                 for label, s, x, y, r, t in old]
        arms = dict(captured=old, corrected=fixed, original=row["original"], native=row["native"])
        if "onnx" in env:
            arms.update(torch_best=row["torch_best"], onnx=row["onnx"], rounded=row["rounded"])
        counts = {k: collections.Counter(b[0] for b in v) for k, v in arms.items()}
        record = result["pages"][name] = dict(labels=counts, matches={})
        for a, b in comparisons:
            key = a + "_vs_" + b
            hits = match(arms[a], arms[b])
            pooled[key].extend(hits)
            record["matches"][key] = len(hits)
            totals = result["totals"].setdefault(key, dict(left=0, right=0, matched=0))
            totals["left"] += len(arms[a])
            totals["right"] += len(arms[b])
            totals["matched"] += len(hits)
    for k, values in pooled.items():
        result["totals"][k]["median_matched_iou"] = round(statistics.median(values), 6) if values else None
    return result


if __name__ == "__main__":
    path = HERE / ("bridge.json" if "--bridge" in sys.argv else "predictions.json")
    args = [arg for arg in sys.argv[1:] if arg != "--bridge"]
    if args:
        data = decode(Path(args[0]).read_bytes())
        if ("onnx" in data["environment"]) != ("--bridge" in sys.argv):
            raise ValueError("Select the matching processor run")
        result = score(data)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    else:
        result = score(json.loads(path.read_text(encoding="utf-8")))
    print(json.dumps({k: result[k] for k in ("missing", "totals")}, indent=1))
