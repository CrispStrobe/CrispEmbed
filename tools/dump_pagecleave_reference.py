#!/usr/bin/env python3
"""Capture PageCleave's own features and probabilities for tests/test_pagecleave.cpp.

Imports the unmodified upstream package from a checkout of
https://github.com/arbazsiddiqui/pagecleave (parity was measured at 4fd2ae48, 1.0.2) and
records, per pile of pages, the prepared 224 x 224 squares, all 401 float32 features of
every join and the start probabilities.

    git clone https://github.com/arbazsiddiqui/pagecleave
    OPENBLAS_CORETYPE=Haswell python3.12 tools/dump_pagecleave_reference.py pagecleave \\
        --out tests/fixtures/pagecleave/reference.json
    ... --pdf stack.pdf --fuzz 200 --out large.json     # bigger, not checked in

Use CPython 3.12 (Unicode 15.0) and the Haswell OpenBLAS kernel: they produced the training
features, and three band similarities differ in the last bit on other kernels.
"""
import argparse
import base64
import hashlib
import json
import os
import random
import sys

import numpy as np

HEADER = "Ministerium für Inneres   Az. 13/2 - 4711\n16.1.2019        Seite {p} von {n}\n"
TEXTS = [
    HEADER.format(p=1, n=3) + "Sehr geehrte Damen und Herren,\n\nwir haben Ihren Antrag vom 3. Januar 2019 erhalten.\n"
    "Telefon: 030 1234-5\nE-Mail: info@example.org\n\nMit freundlichen Grüßen\n1",
    HEADER.format(p=2, n=3) + "Die Prüfung der Unterlagen dauert ungefähr sechs Wochen.\nWeitere Nachweise sind nicht nötig.\n2",
    HEADER.format(p=3, n=3) + "Anlage: Übersicht der ﬁnanziellen Mittel ½ ² ①\nSumme 1.234,56 EUR ........\n3",
    "Form 1040 (Rev. 01-2024)  Schedule C-1\nOMB No. 1545 - 0074\nDepartment of the Treasury 2023\nPage 1 of 2\n"
    "Dear taxpayer,\nplease complete FORM no. 1040-SR and attach schedule B.\nSincerely\n",
    "Form 1040 (Rev. 01/2024)\nOMB No. 1545-0074\n2023 Page 2 of 2\nSigned under penalty of perjury.\n\n2/2",
    "",
    "Gemeente Utrecht\nRetouradres: Postbus 16200, 3500 CE Utrecht\nOnderwerp  Besluit op uw verzoek\nOns kenmerk 88/12\n"
    "Datum 4-5-2021\nGeachte heer Jansen,\nPagina 1 / 4\nMet vriendelijke groet\nBijlage: 1\n1 / 4",
    "国务院公报\n第 1 页 共 3 页\n关于进一步加强管理的通知。\n二〇二四年三月五日\n各省、自治区、直辖市人民政府：\n",
    "国务院公报\n第 2 页 共 3 页\n現就有關事項通知如下。ﾃｽﾄ カタカナ ガ が\n2 页 / 共 3\n",
    "ราชกิจจานุเบกษา\nหน้า ๑\nเล่ม ๑๔๑ ตอนที่ ๑๒ ก\n๑๖ มกราคม ๒๕๖๗ 1 จาก 9\n",
    "भारत का राजपत्र\nपृष्ठ १२ के २०\nनई दिल्ली, मंगलवार\n대한민국 관보 1 페이지\n각 부처 장관\n",
    "İSTANBUL ﷺ ſchedule ııı FORM ıX12 Pagına 1\x0bA\u030a e\u0301\u0323 \u1100\u1161\u11a8 \x07\ufffd\ue000\u0378\u2028ΑΣ ΣΑΣ.\n"
    "aaaa    bbbbb\u00a0c\tKelvin \u212a mixedЖx a1-b\r\nend \u3000 12345678901234567890 of 3\n",
    "Page 1\nInvoice 2024/117\nTotal due: 99 USD\nThank you\n",
    "Page 1\nInvoice 2024/118\nTotal due: 12 USD\nThank you\n",
    "   \n \t \n",
    "strona 2 z 5\nUmowa nr 77\nProtokół odbioru\nZałącznik\n5/2 7 of 9\n",
]


def synthetic_page(seed, width, height, paper):
    """The integer-only page tests/test_pagecleave.cpp draws, as RGB."""
    state = seed

    def step(n):
        nonlocal state
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        return (state >> 8) % n

    grey = np.full((height, width), paper, np.int32)
    y = 10 + step(40)
    while y + 10 < height and paper:
        if step(5):
            left, right, tall, ink = 10 + step(30), width - 10 - step(width // 2), 3 + step(6), step(90)
            for x in range(left, right):
                if (x * 7 + y * 3) % 11 > 3:
                    grey[y:y + tall, x] = ink
        y += 8 + step(14)
    return np.stack([grey, np.maximum(grey - 5, 0), np.maximum(grey - 20, 0)], 2).astype(np.uint8)


def fuzz_text(rng):
    """Random mixtures of the fixture lines and of awkward code points."""
    pool = [x for t in TEXTS for x in t.split("\n")]
    out = []
    for _ in range(rng.randrange(0, 25)):
        line = rng.choice(pool)
        if rng.random() < .4:
            line = "".join(rng.sample(line, len(line)))
        if rng.random() < .3:
            line += "".join(chr(c) for c in (rng.choice([rng.randrange(1, 0x500), rng.randrange(0x500, 0xD800),
                                                         rng.randrange(0xE000, 0x20000)]) for _ in range(12)))
        if rng.random() < .3:
            line += f" {rng.choice(['page', 'Seite', 'form', 'p.', 'rev.', ''])} {rng.randrange(12)}" \
                    f"{rng.choice([' of ', '/', ' von ', '.', '-'])}{rng.randrange(3000)}"
        out.append(line)
    return rng.choice(["\n", "\n", "\r\n", "\n\n", "\x0c"]).join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("upstream", help="checkout of arbazsiddiqui/pagecleave")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pdf", action="append", default=[], help="also capture this PDF's text layer and pages")
    ap.add_argument("--fuzz", type=int, default=0, metavar="N", help="also capture N random piles")
    a = ap.parse_args()
    os.environ["PAGECLEAVE_OFFLINE"] = "1"  # no install ping
    sys.path.insert(0, a.upstream)
    import pagecleave
    from PIL import Image
    from pagecleave._image import prepare
    from pagecleave.features import pile_features
    from pagecleave.model import Trees
    trees = Trees()
    cases = []

    def capture(name, texts, squares, extra):
        x = pile_features(list(texts), squares)
        cases.append({"name": name, "texts": list(texts), **extra,
                      "features": base64.b64encode(x.astype("<f4").tobytes()).decode(),
                      "probabilities": [1.0] + [float(p) for p in trees.predict_proba(x)]})

    def synthetic(name, texts, seed):
        pages = [{"seed": seed + i, "width": 300 + 37 * (i % 5), "height": 420 + 23 * (i % 4) if i % 7 else 250,
                  "paper": 0 if i % 9 == 8 else 255 - 17 * (i % 6)} for i in range(len(texts))]
        squares = [prepare(Image.fromarray(synthetic_page(**p))) for p in pages]
        for p, s in zip(pages, squares):
            p["sha256"] = hashlib.sha256(s.tobytes()).hexdigest()
        capture(name, texts, squares, {"pages": pages})

    synthetic("multilingual", TEXTS, 100)
    capture("text-only", TEXTS, None, {})
    synthetic("two-pages", TEXTS[:2], 7)
    rng = random.Random(5)
    for i in range(a.fuzz):
        texts = [fuzz_text(rng) for _ in range(rng.randrange(2, 14))]
        if i % 2:
            capture(f"fuzz-{i}", texts, None, {})
        else:
            synthetic(f"fuzz-{i}", texts, 1000 * i)
    for path in a.pdf:
        from pagecleave.pages import read_pdf
        got = read_pdf(path, ocr_mode="never", renderer="pdfium")
        squares = [s for s, _ in got]
        capture(os.path.basename(path), [t for _, t in got], squares,
                {"squares": base64.b64encode(b"".join(s.tobytes() for s in squares)).decode()})
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"upstream": f"pagecleave {pagecleave.__version__}", "python": sys.version.split()[0],
                   "cases": cases}, f, ensure_ascii=True, separators=(",", ":"))
        f.write("\n")
    print(f"{a.out}: {len(cases)} cases, {sum(len(c['texts']) for c in cases)} pages")


if __name__ == "__main__":
    main()
