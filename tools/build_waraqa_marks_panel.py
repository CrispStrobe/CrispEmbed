#!/usr/bin/env python3
"""Build the frozen synthetic Quranic-mark minimal-pair panel for Waraqa.

The panel takes clean Arabic GT lines from the two frozen real-scan panels
(`tests/results/waraqa/20270101*/manifest.json`; CC-BY-SA-4.0 Wikisource page
transcriptions) and renders two paired PNG variants with Pillow/Geeza Pro:

  <base>-clean   : the source GT line unchanged (no U+06D6..U+06ED)
  <base>-marked  : the same line with four small-high Quranic annotation
                   marks inserted at word ends (deterministic rule below)

Insertion rules (deterministic, no randomness):
  * mark sequence is the ordered block U+06D6..U+06ED cycled across 50 base
    lines x 4 slots = 200 insertions, so every mark occurs 8 or 9 times;
  * slot j of base line i takes MARKS[(4*i + j) % 24];
  * the four target words are the Arabic-block runs at indices
    floor((j + 0.5) * n_words / 4) for j = 0..3 (n_words >= 4);
  * a mark is appended immediately after the last Arabic character of the
    target run (before punctuation/whitespace), never inside a word, so the
    raqm-less reshaper keeps the base word's letter joining unchanged;
  * clean and marked lines use identical text except for those insertions.

Rendering uses the same raqm-less path as tools/render_waraqa_lines.py
(arabic_reshaper + python-bidi + Pillow, Geeza Pro 40 px) except that
`delete_harakat=False` so that tashkeel and the inserted marks are drawn.
Every chosen mark is verified with a Pillow pixel diff and its font cmap
coverage is recorded; undrawable/missing marks are reported explicitly.

Usage:
  python3 tools/build_waraqa_marks_panel.py \
      --manifest tests/results/waraqa/20270101-marks/manifest.json \
      --crops tests/data/waraqa-panel-marks
"""

import argparse
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path

import arabic_reshaper
import bidi.algorithm as bidi_alg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont, TTCollection

ROOT = Path(__file__).resolve().parents[1]
FONT_PATH = "/System/Library/Fonts/GeezaPro.ttc"
FONT_FACE_INDEX = 0
FONT_SIZE = 40
MARKS = [chr(cp) for cp in range(0x06D6, 0x06EE)]
MARK_SET = set(MARKS)
# Spacing/ornamental marks that are not combining marks.  They are still
# inserted at word ends by the same rule so the rule stays simple.
SPACING_MARKS = {0x06DD, 0x06DE, 0x06E9}

# source manifest label -> (path, {book: quota}); 50 base lines = 100 rows.
PANELS = [
    ("wikisource-arabic-print-3books-v1", "tests/results/waraqa/20270101/manifest.json",
     {"riyad": 5, "araa": 10, "adab": 5}),
    ("wikisource-arabic-print-extended-v2", "tests/results/waraqa/20270101-v2/manifest.json",
     {"rum": 8, "mudh": 9, "damaa": 7, "tijan": 6}),
]

ARABIC_BLOCK = set(range(0x0600, 0x0700)) | set(range(0x0750, 0x0780)) | set(range(0x08A0, 0x0900))

WARAQA_ALPHABET = {
    " ", "ا", "ی", "ر", "د", "ن", "ه", "م", "و", "ب", "ت", "ک", "س", "ش", "ل", "ز",
    "\u200c", ".", "گ", "ف", "خ", "ق", "ع", "،", "ج", "آ", "ح", "پ", "چ", "ط", "ص",
    ":", "غ", "«", "»", "ذ", "ض", "ظ", "؟", "ث", "ئ", "ِ", "e", "ً", "*", "-", "!",
    ")", "(", "a", "؛", "i", "n", "o", "ژ", "۱", "ٔ", "r", "t", "1", "َ", '"', "s",
    "ـ", "أ", "l", "2", "ّ", "۲", ",", "0", "ُ", "c", "۰", "۳", "d", "3", "h", "۹",
    "u", "ؤ", "9", "۵", "m", "۴", "5", "4", "۸", "ْ", "g", "6", "۶", "p", "۷", "8",
    "7", "y", "f", "S", "A", "ء", "P", "C", "b", "/", "M", "v", "w", "T", "k", "B",
    "D", "R", "I", "ة", "–", "E", "_", "[", "]", "L", "N", "H", "F", "G", "W", "J",
    "•", "O", "”", "“", "إ", ";", "K", "x", "z", "…", "V", "U", "—", "'", "=", "Y",
    "&", "+", "ٌ", "%", "j", "’", "←", "q", "Q", "Z", "·", "X", "#", "é", "{", "}",
    "ٍ", "‘", "|", "?", "$", "`", ">", "×", "@", "٬", "٪", "›", "٫", "ü", "‹", "\\",
    "^", "о", "è", "<", "ö", "ä", "ك", "ي", "ى", "ٱ", "٠", "١", "٢", "٣", "٤", "٥",
    "٦", "٧", "٨", "٩", "ٰ", "ٓ", "ٕ", "ٖ", "ٗ", "ۡ", "۟", "ۥ", "ۦ", "﴾", "﴿", "ﷺ",
    "ﷻ", "\u06dd", "۞", "۩", "ؐ", "ؑ", "ؒ", "ؓ", "٭", "؍", "؞", "~", "§", "÷", "±", "°",
}


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def font_cmap(font_path, face_index=0):
    if font_path.endswith(".ttc"):
        fonts = TTCollection(font_path).fonts
        font = fonts[face_index]
    else:
        font = TTFont(font_path)
    return set(font.getBestCmap())


def font_face_name(font_path, face_index=0):
    if font_path.endswith(".ttc"):
        font = TTCollection(font_path).fonts[face_index]
    else:
        font = TTFont(font_path)
    return font["name"].getDebugName(4)


def make_reshaper():
    return arabic_reshaper.ArabicReshaper(
        configuration={"delete_harakat": False, "shift_harakat_position": False}
    )


def render_fixed(text, font, reshaper, size=(420, 220), origin=(30, 40)):
    disp = bidi_alg.get_display(reshaper.reshape(text))
    img = Image.new("L", size, 255)
    ImageDraw.Draw(img).text(origin, disp, fill=0, font=font)
    return np.asarray(img), disp


def render_line(text, font, reshaper):
    disp = bidi_alg.get_display(reshaper.reshape(text))
    probe = Image.new("L", (10, 10), 255)
    bbox = ImageDraw.Draw(probe).textbbox((0, 0), disp, font=font)
    w = bbox[2] - bbox[0] + 40
    h = bbox[3] - bbox[1] + 40
    img = Image.new("L", (w, h), 255)
    ImageDraw.Draw(img).text((20 - bbox[0], 20 - bbox[1]), disp, fill=0, font=font)
    a = np.asarray(img)
    ys, xs = np.where(a < 200)
    if not len(xs):
        raise RuntimeError(f"empty render for {text!r}")
    crop = img.crop((max(0, int(xs.min()) - 8), max(0, int(ys.min()) - 8),
                     min(w, int(xs.max()) + 9), min(h, int(ys.max()) + 9)))
    return crop


def verify_mark_font(font_path, face_index, mark):
    """Return cmap presence and Pillow pixel diff for `mark` in a fixed context."""
    cmap = font_cmap(font_path, face_index)
    font = ImageFont.truetype(font_path, FONT_SIZE, index=face_index)
    reshaper = make_reshaper()
    base, _ = render_fixed("كتاب", font, reshaper)
    marked, disp = render_fixed("كتاب" + mark, font, reshaper)
    diff = int(np.count_nonzero(base != marked))
    return {
        "cmap_present": ord(mark) in cmap,
        "pixel_diff_px": diff,
        "drawable": diff > 0 and ord(mark) in cmap,
        "display_contains_mark": mark in disp,
    }


def word_run_ends(text):
    """Offsets (in characters) just after each Arabic-block run.

    Punctuation and whitespace are excluded from a run; a mark is appended
    after the run's last character (after any trailing harakat), never inside
    a word, so raqm-less reshaper letter joining is unchanged.
    """
    runs = []
    start = None
    for i, ch in enumerate(text):
        if ord(ch) in ARABIC_BLOCK:
            if start is None:
                start = i
        elif start is not None:
            segment = text[start:i]
            if any(unicodedata.category(c).startswith("L") for c in segment):
                runs.append((start, i, segment))
            start = None
    if start is not None:
        segment = text[start:]
        if any(unicodedata.category(c).startswith("L") for c in segment):
            runs.append((start, len(text), segment))
    return runs


def choose_target_indices(n, count=4):
    if n < count:
        raise ValueError(f"need at least {count} Arabic word runs, got {n}")
    out = []
    for j in range(count):
        idx = int((j + 0.5) * n / count)
        idx = min(n - 1, idx)
        while idx in out:
            idx = (idx + 1) % n
        out.append(idx)
    return out


def insert_marks(text, base_index, count=4):
    runs = word_run_ends(text)
    targets = choose_target_indices(len(runs), count)
    insertions = []
    for j, run_idx in enumerate(targets):
        mark = MARKS[(base_index * count + j) % len(MARKS)]
        start, end, segment = runs[run_idx]
        insertions.append({
            "mark": mark,
            "codepoint": f"U+{ord(mark):04X}",
            "name": unicodedata.name(mark, "?"),
            "category": unicodedata.category(mark),
            "word_index": run_idx,
            "word": segment,
            "base_offset": end,
            "in_waraqa_alphabet": mark in WARAQA_ALPHABET,
        })
    # Build marked text while recording exact offsets in the marked string.
    insertions_sorted = sorted(insertions, key=lambda r: r["base_offset"])
    out = []
    marked_len = 0
    by_offset = {}
    for rec in insertions_sorted:
        by_offset.setdefault(rec["base_offset"], []).append(rec)
    for i, ch in enumerate(text):
        out.append(ch)
        marked_len += 1
        if (i + 1) in by_offset:
            for rec in by_offset[i + 1]:
                rec["marked_offset"] = marked_len
                out.append(rec["mark"])
                marked_len += 1
    marked = "".join(out)
    assert len(marked) == len(text) + count, (len(marked), len(text), count)
    return marked, insertions_sorted


def select_base_rows():
    selected = []
    for panel_label, manifest_path, quotas in PANELS:
        manifest = json.loads((ROOT / manifest_path).read_text())
        cmap = font_cmap(FONT_PATH, FONT_FACE_INDEX)
        for book, quota in quotas.items():
            cands = []
            for row in manifest["rows"]:
                if row.get("book") != book:
                    continue
                text = row["text"].strip()
                if not (20 <= len(text) <= 90):
                    continue
                if MARK_SET & set(text):
                    continue
                if any(ord(c) not in cmap for c in text):
                    continue
                if len(word_run_ends(text)) < 4:
                    continue
                cands.append(row)
            cands.sort(key=lambda r: r["id"])
            if len(cands) < quota:
                raise RuntimeError(f"not enough candidates for {book}: {len(cands)} < {quota}")
            if quota == 1:
                idxs = [0]
            else:
                idxs = [round(k * (len(cands) - 1) / (quota - 1)) for k in range(quota)]
                # recover from any rounding collision deterministically
                used = set()
                for k, idx in enumerate(idxs):
                    while idx in used:
                        idx += 1
                    used.add(idx)
                    idxs[k] = idx
            for idx in idxs:
                selected.append((panel_label, manifest_path, book, cands[idx]))
    if len(selected) != 50:
        raise RuntimeError(f"expected 50 base lines, got {len(selected)}")
    return selected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="tests/results/waraqa/20270101-marks/manifest.json")
    ap.add_argument("--crops", default="tests/data/waraqa-panel-marks")
    args = ap.parse_args()

    manifest_out = ROOT / args.manifest
    crops_out = ROOT / args.crops
    crops_out.mkdir(parents=True, exist_ok=True)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)

    selected = select_base_rows()
    font = ImageFont.truetype(FONT_PATH, FONT_SIZE, index=FONT_FACE_INDEX)
    reshaper = make_reshaper()

    # Verify all 24 marks in the chosen font, and record alternative fonts.
    glyph_verification = {}
    for mark in MARKS:
        info = verify_mark_font(FONT_PATH, FONT_FACE_INDEX, mark)
        info.update({
            "codepoint": f"U+{ord(mark):04X}",
            "name": unicodedata.name(mark, "?"),
            "category": unicodedata.category(mark),
            "in_waraqa_alphabet": mark in WARAQA_ALPHABET,
        })
        glyph_verification[f"U+{ord(mark):04X}"] = info
    undrawable = [cp for cp, info in glyph_verification.items() if not info["drawable"]]

    fonts_checked = {}
    for name, path in [
        ("GeezaPro", FONT_PATH),
        ("SFArabic", "/System/Library/Fonts/SFArabic.ttf"),
        ("ArialHB", "/System/Library/Fonts/ArialHB.ttc"),
    ]:
        if not Path(path).exists():
            continue
        cmap = font_cmap(path, 0)
        face = font_face_name(path, 0)
        per = {}
        drawable = 0
        for mark in MARKS:
            info = verify_mark_font(path, 0, mark)
            per[f"U+{ord(mark):04X}"] = info
            if info["drawable"]:
                drawable += 1
        fonts_checked[name] = {
            "path": path,
            "face": face,
            "cmap_marks_present": sum(1 for m in MARKS if ord(m) in cmap),
            "pixel_diff_drawable": drawable,
            "undrawable": [cp for cp, info in per.items() if not info["drawable"]],
            "marks": per,
        }

    base_rows = []
    rows = []
    for base_index, (panel_label, manifest_path, book, src) in enumerate(selected):
        text = src["text"].strip()
        marked_text, inserted = insert_marks(text, base_index, count=4)
        base_rec = {
            "base_id": src["id"],
            "source_panel": panel_label,
            "source_manifest": manifest_path,
            "source_file": src["file"],
            "book": book,
            "page_title": src.get("page_title"),
            "page_number": src.get("page_number"),
            "pageid": src.get("pageid"),
            "revid": src.get("revid"),
            "rev_timestamp": src.get("rev_timestamp"),
            "quality": src.get("quality"),
            "source_crop_sha256": src.get("crop_sha256"),
            "source_text": text,
            "source_text_sha256": sha256_bytes(text.encode("utf-8")),
            "inserted_marks": inserted,
            "marked_text": marked_text,
            "marked_text_sha256": sha256_bytes(marked_text.encode("utf-8")),
        }
        base_rows.append(base_rec)
        for variant, vtext, mark_recs in [
            ("clean", text, []),
            ("marked", marked_text, inserted),
        ]:
            row_id = f"{src['id']}-{variant}"
            fname = row_id + ".png"
            img = render_line(vtext, font, reshaper)
            out_path = crops_out / fname
            img.save(out_path, format="PNG")
            data = out_path.read_bytes()
            rows.append({
                "id": row_id,
                "file": fname,
                "base_id": src["id"],
                "variant": variant,
                "book": book,
                "page_title": src.get("page_title"),
                "page_number": src.get("page_number"),
                "pageid": src.get("pageid"),
                "revid": src.get("revid"),
                "quality": src.get("quality"),
                "crop_box": [0, 0, img.width, img.height],
                "crop_size": [img.width, img.height],
                "crop_sha256": sha256_bytes(data),
                "text": vtext,
                "text_sha256": sha256_bytes(vtext.encode("utf-8")),
                "base_text": text,
                "inserted_marks": mark_recs,
                "mark_count": len(mark_recs),
            })

    # Per-mark coverage counts (inserted reference marks).
    marks_by_cp = Counter()
    for b in base_rows:
        for rec in b["inserted_marks"]:
            marks_by_cp[rec["codepoint"]] += 1
    marks_table = {}
    for mark in MARKS:
        cp = f"U+{ord(mark):04X}"
        gv = glyph_verification[cp]
        marks_table[cp] = {
            "char": mark,
            "name": gv["name"],
            "category": gv["category"],
            "in_waraqa_alphabet": gv["in_waraqa_alphabet"],
            "glyph_drawable": gv["drawable"],
            "pixel_diff_px": gv["pixel_diff_px"],
            "inserted_count": marks_by_cp.get(cp, 0),
        }

    manifest = {
        "label": "synthetic-quranic-marks-minimal-pairs-v1",
        "created": "2027-01-02",
        "synthetic": True,
        "description": (
            "Synthetic minimal-pair benchmark for small-high Quranic annotation marks "
            "U+06D6..U+06ED: 50 clean GT lines from the two frozen real-scan Waraqa panels, "
            "each rendered as a clean PNG and a marked PNG with four deterministic marks "
            "inserted at word ends. Not a real-scan panel; the clean/marked pairing isolates "
            "mark retention from the base Arabic reading."
        ),
        "dataset": (
            "Derived from frozen Wikisource Arabic proofread Page: GT "
            "(tests/results/waraqa/20270101/manifest.json and 20270101-v2/manifest.json); "
            "rendered synthetically with Geeza Pro in Pillow."
        ),
        "licence": (
            "Derived GT text: CC-BY-SA-4.0 (Arabic Wikisource proofread page transcriptions, "
            "attribution required). Synthetic rendered images: same GT licence; Geeza Pro is "
            "a macOS system font and is not redistributed."
        ),
        "attribution": (
            "Arabic GT lines from ar.wikisource.org proofread pages (CC BY-SA 4.0) via the "
            "frozen WARAQA-02/WARAQA-05 panels; marks inserted synthetically for this benchmark."
        ),
        "source_panels": [
            {"label": label, "manifest": path} for label, path, _ in PANELS
        ],
        "insertion_rules": {
            "mark_alphabet": "U+06D6..U+06ED (24 codepoints, ordered)",
            "marks_per_marked_line": 4,
            "selection": "MARKS[(4*i + j) % 24] for base line i (0..49) and slot j (0..3)",
            "target_words": "Arabic-block runs at floor((j + 0.5) * n_words / 4), n_words >= 4",
            "position": (
                "immediately after the last Arabic character of the target run, before any "
                "following punctuation/whitespace; never inside a word (keeps raqm-less "
                "letter joining unchanged)"
            ),
            "clean_variant": "source GT line unchanged (contains no U+06D6..U+06ED)",
            "marked_variant": "clean text plus the four marks; nothing else changed",
            "spacing_note": (
                "U+06DD/U+06DE/U+06E9 are spacing/ornamental (Cf/So) rather than combining "
                "marks and are inserted at the same word-end slots; all 24 marks are in scope."
            ),
        },
        "font": {
            "family": "Geeza Pro",
            "face": font_face_name(FONT_PATH, FONT_FACE_INDEX),
            "path": FONT_PATH,
            "face_index": FONT_FACE_INDEX,
            "size_px": FONT_SIZE,
            "font_sha256": sha256_file(FONT_PATH),
            "reshaper": "arabic_reshaper 3.1.0 ArabicReshaper(delete_harakat=False, shift_harakat_position=False)",
            "bidi": "python-bidi get_display",
            "raqm": False,
        },
        "render": {
            "engine": "Pillow 12.2.0 ImageDraw.text (grayscale L, white 255, text 0)",
            "padding_px": 20,
            "ink_crop_margin_px": 8,
            "ink_threshold": 200,
            "text_alignment": "logical GT text reshaped/bidi to visual, then cropped to ink",
        },
        "glyph_verification": {
            "method": (
                "Pillow ImageDraw pixel diff in fixed 420x220 canvas at (30,40): render "
                "'كتاب' vs 'كتاب'+mark with the same reshaper; drawable = distinct pixels > 0 "
                "and codepoint present in font cmap"
            ),
            "chosen_font": "GeezaPro",
            "marks_checked": len(MARKS),
            "marks_drawable": len(MARKS) - len(undrawable),
            "undrawable_marks": undrawable,
            "per_mark": glyph_verification,
            "fonts_checked": fonts_checked,
        },
        "counts": {
            "base_lines": len(base_rows),
            "lines": len(rows),
            "variants": {"clean": len(base_rows), "marked": len(base_rows)},
            "marks_inserted_total": sum(b["inserted_marks"].__len__() for b in base_rows),
            "marks_distinct_codepoints": len(marks_by_cp),
            "lines_by_source_panel": dict(Counter(b["source_panel"] for b in base_rows)),
            "lines_by_book": dict(Counter(b["book"] for b in base_rows)),
        },
        "coverage": {
            "marks_by_codepoint": marks_table,
            "marks_in_waraqa_alphabet": sorted(
                cp for cp, info in marks_table.items() if info["in_waraqa_alphabet"]
            ),
            "marks_not_in_waraqa_alphabet": sorted(
                cp for cp, info in marks_table.items() if not info["in_waraqa_alphabet"]
            ),
            "base_text_has_06d6_06ed": sum(
                1 for b in base_rows if MARK_SET & set(b["source_text"])
            ),
        },
        "base_rows": base_rows,
        "rows": rows,
    }
    manifest_out.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({
        "manifest": str(manifest_out),
        "crops": str(crops_out),
        "base_lines": len(base_rows),
        "lines": len(rows),
        "marks_inserted": manifest["counts"]["marks_inserted_total"],
        "marks_drawable": len(MARKS) - len(undrawable),
        "undrawable": undrawable,
        "marks_in_waraqa_alphabet": len(manifest["coverage"]["marks_in_waraqa_alphabet"]),
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
