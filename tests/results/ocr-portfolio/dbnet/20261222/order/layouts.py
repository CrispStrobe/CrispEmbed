"""Drawn box layouts whose reading order is known by construction. No OCR, no page data.

Each case gives boxes in the true order. `expect` says what the rule should do:
  columns   the true order, which the row order does not give
  rows      exactly the row order, which is the true order
  known_wrong   a layout that geometry alone does not separate from columns
Lengths are in units of a word box height of 20. A word space is 6, smaller than any corridor.
"""
import random

H, PITCH, SPACE = 20, 26, 6


def line(x, y, widths, space=SPACE):
    out = []
    for w in widths:
        out.append([x, y, x + w, y + H])
        x += w + space
    return out


def prose(rng, x, y, width, count):
    """Ragged lines of words that fill `width`, with a short last line."""
    out = []
    for n in range(count):
        left, words = width if n < count - 1 else 0.6 * width, []
        while left >= 24:
            w = min(left, rng.randint(24, 90))
            words.append(w)
            left -= w + SPACE
        out += line(x, y + n * PITCH, words)
    return out


def table(rng, x, y, columns, count, pitch=PITCH):
    """Row by row. `columns` are (offset, smallest, largest cell width)."""
    return [[x + dx, y + n * pitch, x + dx + rng.randint(lo, hi), y + n * pitch + H]
            for n in range(count) for dx, lo, hi in columns]


def cases(seed=0):
    r = random.Random(seed)
    P = lambda *a: prose(r, *a)
    left, right = P(40, 100, 300, 9), P(400, 100, 300, 9)
    title = line(250, 40, [90, 110, 80])  # word boxes, none covers the whole gutter alone
    out = {}
    add = lambda name, expect, boxes: out.__setitem__(name, dict(expect=expect, boxes=boxes))
    add("two_columns_same_baselines", "columns", left + right)
    add("two_columns_half_line_offset", "columns", left + P(400, 113, 300, 9))
    add("heading_above", "columns", title + left + right)
    add("heading_between", "columns", left + right + line(250, 360, [90, 110, 80]) + P(40, 420, 300, 6) + P(400, 420, 300, 6))
    add("one_wide_heading_box", "columns", [[120, 40, 640, 66]] + left + right)
    add("centred_page_number", "columns", left + right + [[355, 380, 385, 400]])
    add("three_columns", "columns", P(20, 60, 230, 8) + P(290, 60, 230, 8) + P(560, 60, 230, 8))
    add("columns_above_table", "columns", left + right + line(250, 360, [90, 110, 80])
        + table(r, 40, 420, [(0, 90, 160), (400, 40, 60), (560, 40, 60)], 6))
    add("short_right_column", "columns", P(40, 100, 300, 12) + P(400, 100, 300, 5))
    add("single_column", "rows", P(40, 40, 640, 14))
    add("single_column_short_lines", "rows", P(40, 40, 200, 14))
    add("receipt", "rows", line(120, 20, [80, 70]) + table(r, 30, 60, [(0, 60, 200), (300, 45, 60)], 12))
    add("receipt_quantity", "rows", table(r, 30, 60, [(0, 15, 20), (50, 80, 220), (340, 45, 60)], 12))
    add("numeric_table", "rows", table(r, 30, 60, [(0, 110, 200), (260, 40, 60), (360, 40, 60), (460, 40, 60), (560, 40, 60)], 10))
    add("three_line_pair", "rows", [b for n in range(3) for x in (40, 400) for b in line(x, 40 + n * PITCH, [90, 90, 90])])
    add("key_value_form", "rows", table(r, 30, 60, [(0, 50, 95), (200, 60, 200)], 10))
    add("stacked_blocks", "rows", P(40, 40, 300, 6) + P(400, 240, 300, 6))
    add("wordy_table", "known_wrong", [b for n in range(8) for x in (40, 400) for b in line(x, 40 + n * PITCH, [90, 70, 100])])
    add("left_aligned_footer", "known_wrong", left + right + line(40, 400, [60, 40]))
    return out
