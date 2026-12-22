"""Score DBNet boxes against the frozen word labels in labels.json.

Usage:
  python3 evaluate.py                 write report.json and crops.json
  python3 evaluate.py --check         fail if either committed file would change
  python3 evaluate.py --input X.json  score another detections file to stdout

Two readings are kept apart because labels are tight ink while DBNet boxes are
unclipped:
  strict    one-to-one matches at IoU >= 0.5
  coverage  a word is found when one box contains >= 80% of its area (the
            DetEval area recall). A found word is `single`, `merged` (its box
            also holds words of the same line) or `cross_line`.
A word no box contains is `split` (boxes cover 80% together), `clipped` (50%)
or `missed`. Every rate divides by all labelled words, so an empty page scores 0.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
IOU, COVER, CLIP, IGNORE = 0.5, 0.8, 0.5, 0.5
FOUND = ("single", "merged", "cross_line")
PAD = 2  # src/ocr_pipeline.cpp run_raw


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def overlap(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def iou(a, b):
    inter = overlap(a, b)
    return inter / (area(a) + area(b) - inter) if inter else 0.0


def covered(target, boxes):
    """Fraction of `target` inside the union of `boxes`."""
    xs = sorted({target[0], target[2], *(min(max(v, target[0]), target[2]) for b in boxes for v in (b[0], b[2]))})
    ys = sorted({target[1], target[3], *(min(max(v, target[1]), target[3]) for b in boxes for v in (b[1], b[3]))})
    inside = sum((x1 - x0) * (y1 - y0) for x0, x1 in zip(xs, xs[1:]) for y0, y1 in zip(ys, ys[1:])
                 if any(b[0] <= x0 and x1 <= b[2] and b[1] <= y0 and y1 <= b[3] for b in boxes))
    return inside / area(target)


def match_strict(words, boxes):
    """Greedy one-to-one pairs by descending IoU. Labels do not overlap, so
    greedy and optimal assignment differ only on exact ties."""
    pairs = sorted(((iou(w["box"], b), w["id"], i) for w in words for i, b in enumerate(boxes)),
                   key=lambda p: (-p[0], p[1], p[2]))
    out, used = {}, set()
    for score, w, i in pairs:
        if score >= IOU and w not in out and i not in used:
            out[w] = i
            used.add(i)
    return out


def rows_order(boxes):
    """Port of src/ocr_reading_order.h rows(), the pipeline's assembly order."""
    cy = [b[1] + 0.5 * (b[3] - b[1]) for b in boxes]
    order = sorted(range(len(boxes)), key=lambda i: (cy[i], boxes[i][0], i))
    out, row = [], []
    for i in order:
        if row:
            a = row[0]
            tol = max(4.0, 0.5 * min(boxes[a][3] - boxes[a][1], boxes[i][3] - boxes[i][1]))
            if cy[i] - cy[a] > tol:
                out += sorted(row, key=lambda k: (boxes[k][0], k))
                row = []
        row.append(i)
    return out + sorted(row, key=lambda k: (boxes[k][0], k))


def order_score(words, owner, order):
    """Pairwise order over found words. Two words of one box have no detector
    order. `correct_of_all` keeps missed words in the denominator."""
    rank = {box: r for r, box in enumerate(order)}
    ids = [w["id"] for w in words if w["id"] in owner]
    pairs = [(a, b) for k, a in enumerate(ids) for b in ids[k + 1:] if owner[a] != owner[b]]
    inverted = sum(rank[owner[a]] > rank[owner[b]] for a, b in pairs)
    total = len(words) * (len(words) - 1) // 2
    return dict(pairs=len(pairs), inversions=inverted, all_pairs=total,
                correct_of_all=ratio(len(pairs) - inverted, total))


def ratio(a, b):
    return round(a / b, 4) if b else None


def crop_rect(box, size):
    """Axis-aligned crop of ocr_pipeline.cpp run_raw, clamped to the image."""
    x, y = max(0, int(box[0]) - PAD), max(0, int(box[1]) - PAD)
    w, h = int(box[2] - box[0]) + 2 * PAD, int(box[3] - box[1]) + 2 * PAD
    return [x, y, min(size[0], x + w), min(size[1], y + h)]


def score(page, boxes, rejected=None):
    """`boxes` are x0,y0,x1,y1[,score] in emitted order. `rejected` is a list of
    {box, reason}, or None when the run did not record rejected candidates."""
    words = page["words"]
    strict = match_strict(words, boxes)
    holds = {w["id"]: [i for i, b in enumerate(boxes) if overlap(w["box"], b) >= COVER * area(w["box"])]
             for w in words}
    owner = {w["id"]: min(holds[w["id"]], key=lambda i: (-iou(w["box"], boxes[i]), i))
             for w in words if holds[w["id"]]}
    line = {w["id"]: w["line"] for w in words}
    held = [[w for w in holds if i in holds[w]] for i in range(len(boxes))]
    owned = [[w for w in owner if owner[w] == i] for i in range(len(boxes))]

    states, causes = {}, {}
    for w in words:
        k = w["id"]
        if k in owner:
            mates = held[owner[k]]
            states[k] = ("single" if len(mates) == 1 else
                         "merged" if len({line[m] for m in mates}) == 1 else "cross_line")
            continue
        c = covered(w["box"], boxes)
        states[k] = "split" if c >= COVER else "clipped" if c >= CLIP else "missed"
        if rejected is not None:
            hits = [r["reason"] for r in rejected if overlap(w["box"], r["box"]) >= CLIP * area(w["box"])]
            causes[k] = sorted(set(hits)) or ["no_candidate"]

    kinds = []
    for i, b in enumerate(boxes):
        if owned[i]:
            kinds.append("found")
        elif held[i]:
            kinds.append("duplicate")
        elif any(overlap(b, w["box"]) for w in words):
            kinds.append("fragment")
        elif area(b) and covered(b, [g["box"] for g in page["ignore"]]) >= IGNORE:
            kinds.append("ignored")
        else:
            kinds.append("false_positive")

    n, scored = len(words), len(boxes) - kinds.count("ignored")
    count = lambda seq, names: {k: seq.count(k) for k in names}
    chars = lambda pick: sum(len(w["text"]) for w in words if pick(states[w["id"]]))
    result = dict(
        words=n, boxes=len(boxes), empty_page=not boxes,
        strict=dict(matches=len(strict), recall=ratio(len(strict), n), precision=ratio(len(strict), scored)),
        coverage=dict(found=len(owner), recall=ratio(len(owner), n), box_precision=ratio(kinds.count("found"), scored),
                      states=count(list(states.values()), (*FOUND, "split", "clipped", "missed"))),
        box_kinds=count(kinds, ("found", "duplicate", "fragment", "ignored", "false_positive")),
        word_characters=dict(total=chars(lambda s: True), not_found=chars(lambda s: s not in FOUND)),
        not_found=[dict(id=w["id"], text=w["text"], state=states[w["id"]],
                        **({"rejected_as": causes[w["id"]]} if w["id"] in causes else {}))
                   for w in words if states[w["id"]] not in FOUND],
        order=dict(emitted=order_score(words, owner, range(len(boxes))),
                   assembled=order_score(words, owner, rows_order(boxes))),
        rejected="not_captured" if rejected is None else len(rejected))
    handoff = [dict(box=i, words=owned[i], text=" ".join(words_by(words)[w]["text"] for w in owned[i]),
                    state=states[owned[i][0]], rect=crop_rect(boxes[i], page["size"]))
               for i in range(len(boxes)) if owned[i]]
    return result, handoff


def words_by(words):
    return {w["id"]: w for w in words}


def scale_of(size, limit):
    """Resize factor of detect_rgb_impl for pages above its upscale floor."""
    s = min(736 / min(size), 2000 / max(size))
    return s if float(limit) == 0 else min(s, float(limit))


def rejected_pixels(size, run, limit):
    """Lower bound on map pixels > 0.3 whose component produced no box. Each
    kept component lies inside its own box, so pixels beyond the area of all
    boxes (grown by the log's rounding) belong to rejected components."""
    s, (mw, mh) = scale_of(size, limit), run["map"]
    mask = np.zeros((mh, mw), bool)
    for x0, y0, x1, y1, *_ in run["boxes"]:
        x0, y0, x1, y1 = (x0 - 1) * s, (y0 - 1) * s, (x1 + 1) * s, (y1 + 1) * s
        mask[max(0, int(y0) - 1):int(y1) + 2, max(0, int(x0) - 1):int(x1) + 2] = True
    return max(0, run["pixels_above_0_3"] - int(mask.sum()))


def rounding_range(page, boxes):
    """Found words when each edge moves by the log's half-pixel rounding."""
    return [score(page, [[b[0] - d, b[1] - d, b[2] + d, b[3] + d] for b in boxes])[0]["coverage"]["found"]
            for d in (-0.5, 0.5)]


def crop_record(rgb, rect, **extra):
    x0, y0, x1, y1 = rect
    return dict(extra, rect=rect, rgb_sha256=hashlib.sha256(rgb[y0:y1, x0:x1].tobytes()).hexdigest())


def load_rgb(page):
    path = ROOT / page["image"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != page["sha256"]:
        raise ValueError(f"{path.name} differs from the labelled image")
    return np.asarray(Image.open(path).convert("RGB"))


def run(labels, detections):
    report = dict(schema="det01-report-v1", source=detections["source"],
                  note="separate_cleaned_input_pipeline ran detection again after scan cleanup (deskew, border crop, "
                       "whitening, despeckle), so its regions and edits do not belong to the boxes scored here.",
                  thresholds=dict(iou=IOU, cover=COVER, clip=CLIP, ignore=IGNORE), pages={})
    crops = dict(schema="det01-crops-v1", source=detections["source"],
                 rect="x0,y0,x1,y1 half-open source pixels, 2 px padding as in src/ocr_pipeline.cpp; "
                      "rgb_sha256 is over the row-major RGB crop",
                 note="gold rects come from labels only. detected rects use coordinates rounded in the log, "
                      "so each edge may differ from the runtime crop by one pixel. The CLI pipeline crops its cleaned "
                      "page, not this image.",
                 pages={})
    for name, page in labels["pages"].items():
        rgb = load_rgb(page)
        gold = [crop_record(rgb, crop_rect(w["box"], page["size"]), id=w["id"], line=w["line"], text=w["text"],
                            occluded=w["occluded"]) for w in page["words"]]
        report["pages"][name], crops["pages"][name] = {}, dict(gold=gold, detected={})
        for arm, data in detections["pages"][name].items():
            limit = data.get("limit", arm)
            result, handoff = score(page, data["boxes"], data.get("rejected"))
            s = scale_of(page["size"], limit)
            result.update(scale=round(s, 4), found_with_rounding=rounding_range(page, data["boxes"]),
                          pixels_above_0_3=data["pixels_above_0_3"],
                          pixels_above_0_3_per_source_pixel=round(data["pixels_above_0_3"] / s / s, 1),
                          rejected_pixels_at_least=rejected_pixels(page["size"], data, limit))
            if "pipeline" in data:
                result["separate_cleaned_input_pipeline"] = data["pipeline"]
            report["pages"][name][arm] = result
            crops["pages"][name]["detected"][arm] = [crop_record(rgb, h.pop("rect"), **h) for h in handoff]
    return report, crops


def dump(value):
    text = json.dumps(value, indent=1, ensure_ascii=False)
    return re.sub(r"\[\s+([^\[\]{}\"]+?)\s+\]", lambda m: "[" + re.sub(r"\s+", " ", m[1]) + "]", text) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    labels = json.loads((HERE / "labels.json").read_text())
    outputs = run(labels, json.loads((a.input or HERE / "detections.json").read_text()))
    if a.input:
        sys.stdout.write(dump(outputs[0]))
        return
    for name, value in zip(("report.json", "crops.json"), outputs):
        if a.check and (HERE / name).read_text() != dump(value):
            sys.exit(f"{name} is stale")
        if not a.check:
            (HERE / name).write_text(dump(value))


if __name__ == "__main__":
    main()
