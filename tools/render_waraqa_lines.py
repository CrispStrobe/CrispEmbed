#!/usr/bin/env python3
"""Render synthetic Arabic line crops for Waraqa quantisation sweeps.

These lines are rendered with Geeza Pro through arabic_reshaper + python-bidi
(no raqm on this host). They exercise the quantised model with distinct
inputs; they are NOT a transcription-quality panel and must not be reported
as CER. Requires Pillow, numpy, arabic_reshaper, python-bidi.

Usage: python tools/render_waraqa_lines.py <output-dir>
"""
import pathlib
import sys

import arabic_reshaper
import bidi.algorithm as bidi_alg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TEXTS = [
    "بسم الله الرحمن الرحيم",
    "الحمد لله رب العالمين",
    "العلم نور والجهل ظلام",
    "قرأت كتابا في النحو",
    "قال الإمام الشافعي رحمه الله",
    "اللغة العربية جميلة",
    "قَالَ رَسُولُ اللَّهِ صَلَّى اللَّهُ عَلَيْهِ وَسَلَّمَ",
    "إنما الأعمال بالنيات",
]


def main():
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "waraqa-lines")
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("/System/Library/Fonts/GeezaPro.ttc", 40)
    for i, text in enumerate(TEXTS, 1):
        disp = bidi_alg.get_display(arabic_reshaper.reshape(text))
        tmp = Image.new("L", (10, 10), 255)
        d = ImageDraw.Draw(tmp)
        bbox = d.textbbox((0, 0), disp, font=font)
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
