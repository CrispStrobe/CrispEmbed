#!/usr/bin/env python3
"""Render synthetic Hebrew line crops for HeOCR quantisation sweeps.

These lines are rendered with the macOS Arial Hebrew font and python-bidi (for
visual order); they exercise the quantised model with distinct inputs.  They
are NOT a transcription-quality panel and must not be reported as CER.
Requires Pillow, numpy, python-bidi.

Usage: python tools/render_heocr_lines.py <output-dir>
"""

import pathlib
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from bidi.algorithm import get_display
except ImportError:  # plain RTL lines still render in reverse order
    def get_display(s):
        return s[::-1]

TEXTS = [
    "אחרי הלימודים נסענו יחד לספרייה בשכונה.",
    "בכניסה לספרייה השכונתית היה סל להחזרת ספרים.",
    "שלום לכולם, מה שלומכם היום?",
    "הספרייה פתוחה בימים ראשון עד חמישי בשעות 8:00 עד 19:00.",
    "ראיתי על השולחן ספר בשם \"מסע אל הים\" (מהדורה שנייה).",
    "דוד כתב מכתב ארוך לחברו הוותיק בעיר רחוקה.",
    "המורה אמרה לתלמידים: קראו את הפרק הראשון בבית.",
    "בחצר ביתה של סבתא גדלו עצי תפוז וגם שני שיחי יסמין.",
]

FONT_CANDIDATES = [
    "/System/Library/Fonts/ArialHB.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/System/Library/Fonts/SFHebrew.ttf",
]


def main():
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "heocr-lines")
    out.mkdir(parents=True, exist_ok=True)
    font_path = next(p for p in FONT_CANDIDATES if pathlib.Path(p).exists())
    font = ImageFont.truetype(font_path, 40)
    for i, text in enumerate(TEXTS, 1):
        disp = get_display(text)
        tmp = Image.new("L", (10, 10), 255)
        bbox = ImageDraw.Draw(tmp).textbbox((0, 0), disp, font=font)
        w = bbox[2] - bbox[0] + 40
        h = bbox[3] - bbox[1] + 40
        img = Image.new("L", (w, h), 255)
        ImageDraw.Draw(img).text((20 - bbox[0], 20 - bbox[1]), disp, fill=0, font=font)
        a = np.asarray(img)
        ys, xs = np.where(a < 200)
        crop = img.crop((max(0, xs.min() - 8), max(0, ys.min() - 8),
                         min(w, xs.max() + 9), min(h, ys.max() + 9)))
        crop.save(out / f"line{i}.png")
        (out / f"line{i}.txt").write_text(text, encoding="utf-8")
        print(i, text, crop.size)


if __name__ == "__main__":
    main()
