"""Keep the fields that reading order needs from one review JSON of the pipeline.

  python3 collect.py REVIEW.json > PAGE.json

The earlier captures kept only text boxes. Boxes alone cannot tell a table with two columns
of long text from two columns of prose. The review JSON already has the layout regions when
a layout model is configured; this keeps them, with everything needed to know whether they
may be compared with the text boxes. Reads one file, runs no model.
"""
import json
import math
from pathlib import Path
import sys

SPACES = dict(units="pixels", origin="top_left", bbox_format="xywh",
              regions_space="recognition_image", layout_space="effective_input")


def corners(box):
    if len(box) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box) or min(box[2:]) < 0:
        raise ValueError(f"bad box {box}")
    x, y, w, h = box
    return [x, y, x + w, y + h]


def collect(review):
    if review.get("schema") != "crispembed.ocr.review" or review.get("schema_version") != 1:
        raise ValueError("not a version 1 review")
    g = review["geometry"]
    if any(g[k] != v for k, v in SPACES.items()):
        raise ValueError("unknown coordinate space")
    regions, layout = review["regions"], review["layout"]
    order = review["reading_order"]
    if sorted(order) != list(range(len(regions))):
        raise ValueError("reading_order is not a permutation of the regions")
    # Cleanup crops and rotates the page the text boxes refer to, but not the one the
    # layout boxes refer to. Then the two sets of boxes must not be compared.
    reason = ("no layout model" if not review["capabilities"]["layout_configured"] else
              None if g["coordinates_valid_for_input"] else "text boxes are not in input pixels")
    boxes = [corners(r["bbox"]) for r in regions]
    areas = [dict(label=r["label"], raw_label=r["raw_label"], confidence=r["confidence"], box=corners(r["bbox"]))
             for r in layout]
    inside = lambda b, a: a[0] <= (b[0] + b[2]) / 2 < a[2] and a[1] <= (b[1] + b[3]) / 2 < a[3]
    return dict(
        schema="det01-order-capture-v1",
        size=[g["recognition_width"], g["recognition_height"]], input_size=[g["input_width"], g["input_height"]],
        boxes=boxes, text=[r["text"] for r in regions], reading_order=order, layout=areas,
        not_comparable=reason,
        # None is unknown. An empty list is a page on which no table was found.
        in_table=None if reason else [i for i, b in enumerate(boxes)
                                      if any(a["label"] == "table" and inside(b, a["box"]) for a in areas)])


if __name__ == "__main__":
    print(json.dumps(collect(json.loads(Path(sys.argv[1]).read_text())), ensure_ascii=False))
