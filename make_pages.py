"""Render synthetic OCR test pages with exact ground truth (de/en).

Writes pages/<id>.png and gt/<id>.txt. Text is original, written for this benchmark.
"""
import math
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(sys.argv[1])
PAGES, GT = ROOT / "pages", ROOT / "gt"
PAGES.mkdir(exist_ok=True)
GT.mkdir(exist_ok=True)
FONTS = Path(r"C:\Windows\Fonts")
W, H = 1654, 2339  # A4 at 200 dpi
MARGIN = 150
random.seed(7)

EN = (
    "Quarterly maintenance report for the northern pumping station. "
    "During the inspection on 14 March the technicians replaced two worn valves, "
    "recalibrated the pressure sensors and cleaned the intake filters. "
    "The average flow rate rose from 412 to 455 litres per minute after the work was finished. "
    "Energy consumption fell by roughly eight percent compared with the previous quarter, "
    "although the colder weather in February caused several short interruptions. "
    "The team recommends replacing the backup generator before the summer season, "
    "because spare parts for the current model are becoming difficult to obtain. "
    "A detailed cost estimate will be submitted to the board in April. "
    "Questions about this report can be sent to the facilities office, room 3.12, "
    "or by telephone on extension 4471."
)
DE = (
    "Die Gemeindeverwaltung teilt mit, dass die Straßenbauarbeiten in der Mühlenstraße "
    "voraussichtlich bis Ende Oktober andauern werden. Während dieser Zeit ist die Zufahrt "
    "zum Bürgerhaus nur über die Schlossallee möglich. Anwohnerinnen und Anwohner erhalten "
    "auf Anfrage eine Ausnahmegenehmigung für das Parken in der Fußgängerzone. "
    "Für Rückfragen steht Frau Köhler im Bauamt montags bis donnerstags von 8 bis 12 Uhr zur Verfügung. "
    "Außerdem weisen wir darauf hin, dass die Grünabfälle ab sofort jeden zweiten Dienstag abgeholt werden. "
    "Größere Äste und Wurzelstöcke müssen gebündelt und dürfen höchstens 1,5 Meter lang sein. "
    "Über weitere Änderungen informieren wir rechtzeitig im Amtsblatt und auf der Website der Gemeinde. "
    "Wir danken allen Beteiligten für ihr Verständnis und ihre Geduld."
)
DE2 = (
    "Im vergangenen Jahr hat der Förderverein insgesamt 37 Veranstaltungen organisiert, darunter "
    "Lesungen, Konzerte und einen Flohmarkt zugunsten der Schulbücherei. Die Einnahmen beliefen sich "
    "auf 12.480 Euro, die Ausgaben auf 9.915 Euro. Der Überschuss fließt vollständig in die Anschaffung "
    "neuer Jugendbücher und in die Renovierung des Leseraums. Besonders erfreulich war die große "
    "Beteiligung älterer Mitbürgerinnen und Mitbürger, die sich als Vorlesepaten engagieren. "
    "Für das kommende Jahr plant der Vorstand eine Kooperation mit dem Heimatmuseum sowie eine "
    "Ausstellung über die Geschichte der Flößerei im Tal. Interessierte können sich jederzeit "
    "im Sekretariat melden oder an einem der monatlichen Treffen im Gemeindesaal teilnehmen. "
    "Die nächste Mitgliederversammlung findet am Donnerstag, dem 21. November, um 19.30 Uhr statt. "
    "Auf der Tagesordnung stehen der Kassenbericht, die Entlastung des Vorstands und die Wahl "
    "zweier Beisitzer. Anträge sind bis spätestens zwei Wochen vorher schriftlich einzureichen."
)
SMALL = (
    "Hinweis: Diese Bedingungen gelten für alle Verträge, die ab dem 1. Januar geschlossen werden. "
    "Abweichende Vereinbarungen bedürfen der Schriftform. Gerichtsstand ist, soweit gesetzlich zulässig, "
    "der Sitz der Gesellschaft. Note: these terms apply to all contracts concluded on or after 1 January. "
    "Deviating agreements must be made in writing. Prices exclude VAT unless stated otherwise; "
    "delivery dates are estimates and not guaranteed. Rücksendungen werden nur mit vorheriger Zustimmung "
    "und in der Originalverpackung angenommen. Gewährleistungsansprüche verjähren nach zwölf Monaten. "
    "Returns are accepted only with prior approval and in the original packaging."
)


def font(name, px):
    return ImageFont.truetype(str(FONTS / name), px)


def wrap(draw, text, fnt, width):
    lines, cur = [], ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if draw.textlength(trial, font=fnt) <= width:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def text_block(draw, x, y, text, fnt, width, leading):
    lines = wrap(draw, text, fnt, width)
    for line in lines:
        draw.text((x, y), line, font=fnt, fill=0)
        y += leading
    return y, lines


def page():
    img = Image.new("L", (W, H), 255)
    return img, ImageDraw.Draw(img)


def save(name, img, gt_lines):
    img.save(PAGES / f"{name}.png")
    (GT / f"{name}.txt").write_text("\n".join(gt_lines) + "\n", encoding="utf-8")


def prose(name, title, body, fname, px):
    img, d = page()
    tf = font(fname.replace(".ttf", "bd.ttf") if fname in ("times.ttf", "arial.ttf") else fname, int(px * 1.5))
    d.text((MARGIN, MARGIN), title, font=tf, fill=0)
    y, lines = text_block(d, MARGIN, MARGIN + int(px * 3), body, font(fname, px), W - 2 * MARGIN, int(px * 1.45))
    save(name, img, [title] + lines)
    return img, [title] + lines


def two_column():
    img, d = page()
    px = 30
    title = "Jahresbericht des Fördervereins"
    d.text((MARGIN, MARGIN), title, font=font("georgia.ttf", 46), fill=0)
    colw = (W - 2 * MARGIN - 70) // 2
    words = DE2.split()
    left_text = " ".join(words[: len(words) // 2])
    right_text = " ".join(words[len(words) // 2 :])
    f = font("georgia.ttf", px)
    _, l1 = text_block(d, MARGIN, MARGIN + 110, left_text, f, colw, int(px * 1.45))
    _, l2 = text_block(d, MARGIN + colw + 70, MARGIN + 110, right_text, f, colw, int(px * 1.45))
    save("de_two_column", img, [title] + l1 + l2)


def table():
    img, d = page()
    title = "Rechnung / Invoice Nr. 2026-0417"
    d.text((MARGIN, MARGIN), title, font=font("arialbd.ttf", 44), fill=0)
    rows = [
        ["Pos.", "Artikel / Item", "Menge", "Einzelpreis", "Summe"],
        ["1", "Bürostuhl Comfort", "2", "189,00 €", "378,00 €"],
        ["2", "Schreibtisch Eiche", "1", "549,90 €", "549,90 €"],
        ["3", "Monitor arm, black", "3", "64,50 €", "193,50 €"],
        ["4", "Kabelkanal weiß", "10", "7,95 €", "79,50 €"],
        ["5", "Desk lamp LED", "4", "32,00 €", "128,00 €"],
        ["6", "Fußstütze", "2", "41,20 €", "82,40 €"],
        ["7", "Whiteboard 120 x 90", "1", "119,00 €", "119,00 €"],
        ["", "Gesamtbetrag / Total", "", "", "1.530,30 €"],
    ]
    colx = [MARGIN, MARGIN + 110, MARGIN + 640, MARGIN + 820, MARGIN + 1080, W - MARGIN]
    y0, rh = MARGIN + 140, 78
    f, fb = font("arial.ttf", 30), font("arialbd.ttf", 30)
    for r, row in enumerate(rows):
        y = y0 + r * rh
        for c, cell in enumerate(row):
            d.text((colx[c] + 14, y + 22), cell, font=fb if r in (0, len(rows) - 1) else f, fill=0)
    for r in range(len(rows) + 1):
        d.line([(colx[0], y0 + r * rh), (colx[-1], y0 + r * rh)], fill=0, width=2)
    for x in colx:
        d.line([(x, y0), (x, y0 + len(rows) * rh)], fill=0, width=2)
    note = "Zahlbar innerhalb von 14 Tagen ohne Abzug. Payable within 14 days without deduction."
    yb, nl = text_block(d, MARGIN, y0 + len(rows) * rh + 60, note, font("arial.ttf", 28), W - 2 * MARGIN, 40)
    save("table", img, [title] + [" ".join(c for c in row if c) for row in rows] + nl)


def small_print():
    img, d = page()
    title = "Allgemeine Geschäftsbedingungen / Terms"
    d.text((MARGIN, MARGIN), title, font=font("calibri.ttf", 34), fill=0)
    _, lines = text_block(d, MARGIN, MARGIN + 70, SMALL, font("calibri.ttf", 19), W - 2 * MARGIN, 25)
    save("small_print", img, [title] + lines)


def degrade_scan(img):
    img = img.rotate(-2.5, resample=Image.BICUBIC, expand=False, fillcolor=255)
    img = img.filter(ImageFilter.GaussianBlur(0.9))
    import numpy as np
    a = np.asarray(img).astype("float32")
    a = a * 0.82 + 30  # gray paper, lower contrast
    rng = np.random.default_rng(3)
    a += rng.normal(0, 9, a.shape)
    img = Image.fromarray(a.clip(0, 255).astype("uint8"))
    return img.resize((W * 3 // 4, H * 3 // 4), Image.BILINEAR)  # 150 dpi


def photo(src):
    import numpy as np
    page_rgb = src.convert("RGB")
    bw, bh = 2000, 2700
    bg = Image.new("RGB", (bw, bh), (92, 74, 58))
    # perspective: map page corners into a trapezoid
    dst = [(230, 260), (1760, 330), (1830, 2470), (170, 2380)]
    src_pts = [(0, 0), (W, 0), (W, H), (0, H)]
    A, B = [], []
    for (x, y), (u, v) in zip(dst, src_pts):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); B.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); B.append(v)
    coeffs = np.linalg.solve(np.array(A, float), np.array(B, float))
    warped = page_rgb.transform((bw, bh), Image.PERSPECTIVE, tuple(coeffs), Image.BICUBIC, fillcolor=(0, 0, 0))
    mask = Image.new("L", (W, H), 255).transform((bw, bh), Image.PERSPECTIVE, tuple(coeffs), Image.BICUBIC, fillcolor=0)
    bg.paste(warped, (0, 0), mask)
    a = np.asarray(bg).astype("float32")
    yy, xx = np.mgrid[0:bh, 0:bw]
    light = 0.62 + 0.38 * np.exp(-(((xx - 600) / 1500) ** 2 + ((yy - 500) / 1900) ** 2))
    a = a * light[..., None] * np.array([1.0, 0.96, 0.88])
    img = Image.fromarray(a.clip(0, 255).astype("uint8")).filter(ImageFilter.GaussianBlur(1.1))
    img = img.resize((1500, 2025), Image.BILINEAR)
    img.save(PAGES / "photo.jpg", quality=72)


en_img, _ = prose("en_prose", "Maintenance Report Q1", EN, "times.ttf", 30)
de_img, de_lines = prose("de_prose", "Bekanntmachung der Gemeinde", DE, "arial.ttf", 30)
two_column()
table()
small_print()
degrade_scan(de_img).save(PAGES / "skewed_scan.png")
(GT / "skewed_scan.txt").write_text("\n".join(de_lines) + "\n", encoding="utf-8")
# Photographed page: English report (different content from skewed scan)
photo(en_img)
(GT / "photo.txt").write_text((GT / "en_prose.txt").read_text(encoding="utf-8"), encoding="utf-8")
print("ok")
