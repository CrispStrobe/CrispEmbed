"""order/rule.py with one change: rows with a box in a detected table are never read as columns.

Such a row separates the page into bands, like a heading does. Constants, corridor search
and recursion are those of rule.py, which stays as it was. Without table boxes the result
is the same as rule.order; with every box in a table it is the pipeline's row order.
"""
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "order"))
import rule


def inside(box, area):
    """The centre of a box lies in an area. Same test as order/collect.py."""
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return area[0] <= x < area[2] and area[1] <= y < area[3]


def members(boxes, areas):
    return {i for i, b in enumerate(boxes) if any(inside(b, a) for a in areas)}


def split(boxes, ids, unit, table):
    """rule.split, except that a row with a table box is always a barrier."""
    page, best = rule.rows(boxes, ids), (0, None)
    for a in sorted({boxes[i][2] for i in ids}):
        end, segments, band, rest, covered = a + rule.GAP * unit, [], [], [], 0
        for row in page + [None]:
            barrier = row is None or any(i in table or boxes[i][0] < end and boxes[i][2] > a for i in row)
            if not barrier:
                band.append(row)
                continue
            sides = rule.is_columns(boxes, band, a, unit)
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


def order(boxes, table=(), ids=None, unit=None):
    table = set(table)
    ids = list(range(len(boxes))) if ids is None else ids
    heights = [b[3] - b[1] for b in boxes if b[3] > b[1]]
    if len(ids) < 2 * rule.MIN_ROWS or not heights:
        return [i for row in rule.rows(boxes, ids) for i in row] if ids else []
    unit = unit or median(heights)
    segments = split(boxes, ids, unit, table)
    if segments is None:
        return [i for row in rule.rows(boxes, ids) for i in row]
    return [i for segment in segments for part in segment for i in order(boxes, table, part, unit)]
