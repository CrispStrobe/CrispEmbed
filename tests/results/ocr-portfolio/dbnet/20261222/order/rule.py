"""Geometry-only reading order that reads columns one after the other when it is sure.

Input is a list of x0,y0,x1,y1 boxes. Nothing else is used: no text, scores, page name,
page size or target. Output is a permutation of the box indices. Without clear columns it
equals the pipeline's row order (src/ocr_reading_order.h, ported in evaluate.rows_order).

A corridor is an empty vertical strip GAP wide. Rows with a box inside the strip, such as
a heading or an ordinary line of text, separate the page into bands. A band is read left
side first only if, on both sides of the strip,
  - there are at least MIN_ROWS rows,
  - the sides overlap vertically by OVERLAP of the shorter one,
  - the median row has an unbroken run of text at least RUN long. A run ends at a gap of
    GAP, so several narrow table cells do not add up to a line of prose.
GAP and RUN are multiples of the page's median box height. The corridor that covers the
most boxes wins, then the leftmost. Sides and the remaining rows are ordered the same way.
"""
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import rows_order

GAP, MIN_ROWS, OVERLAP, RUN = 1.0, 4, 0.5, 5.0


def rows(boxes, ids):
    """The pipeline's rows of a subset of boxes, each from left to right."""
    order = [ids[k] for k in rows_order([boxes[i] for i in ids])]
    centre = lambda i: boxes[i][1] + 0.5 * (boxes[i][3] - boxes[i][1])
    first = {}
    # rows_order does not return its rows. Repeat its split over the same sorted centres.
    a = None
    for i in sorted(ids, key=lambda i: (centre(i), boxes[i][0], i)):
        height = lambda k: boxes[k][3] - boxes[k][1]
        if a is None or centre(i) - centre(a) > max(4.0, 0.5 * min(height(a), height(i))):
            a = i
        first[i] = a
    out = []
    for i in order:
        if out and first[out[-1][0]] == first[i]:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def longest_run(boxes, row, gap):
    best = start = end = None
    for i in sorted(row, key=lambda i: boxes[i][0]):
        x0, x1 = boxes[i][0], boxes[i][2]
        if end is None or x0 - end >= gap:
            start, end = x0, x1
        end = max(end, x1)
        best = max(best or 0.0, end - start)
    return best


def is_columns(boxes, band, a, unit):
    sides = [[[i for i in row if (boxes[i][2] <= a) == left] for row in band] for left in (True, False)]
    sides = [[row for row in side if row] for side in sides]
    if min(map(len, sides)) < MIN_ROWS:
        return None
    if min(median(longest_run(boxes, row, GAP * unit) for row in side) for side in sides) < RUN * unit:
        return None
    flat = [[i for row in side for i in row] for side in sides]
    top, bottom = ([f(boxes[i][k] for i in side) for side in flat] for f, k in ((min, 1), (max, 3)))
    if min(bottom) - max(top) < OVERLAP * min(b - t for t, b in zip(top, bottom)):
        return None
    return flat


def split(boxes, ids, unit):
    """Row segments in reading order: (left, right) for columns, (ids,) for other rows."""
    page, best = rows(boxes, ids), (0, None)
    for a in sorted({boxes[i][2] for i in ids}):
        end, segments, band, rest, covered = a + GAP * unit, [], [], [], 0
        for row in page + [None]:
            barrier = row is None or any(boxes[i][0] < end and boxes[i][2] > a for i in row)
            if not barrier:
                band.append(row)
                continue
            sides = is_columns(boxes, band, a, unit)
            if sides:
                segments += [(sum(rest, []),)] * bool(rest) + [tuple(sides)]
                covered += sum(map(len, sides))
                rest = []
            else:
                rest += band
            band = []
            if row is not None:
                rest.append(row)
        segments += [(sum(rest, []),)] * bool(rest)
        if covered > best[0]:
            best = covered, segments
    return best[1]


def order(boxes, ids=None, unit=None):
    ids = list(range(len(boxes))) if ids is None else ids
    heights = [b[3] - b[1] for b in boxes if b[3] > b[1]]
    if len(ids) < 2 * MIN_ROWS or not heights:
        return [i for row in rows(boxes, ids) for i in row] if ids else []
    unit = unit or median(heights)
    segments = split(boxes, ids, unit)
    if segments is None:
        return [i for row in rows(boxes, ids) for i in row]
    return [i for segment in segments for part in segment for i in order(boxes, part, unit)]
