from pathlib import Path
import hashlib
import json
from PIL import Image, ImageDraw, ImageFont, features

if not features.check_feature("raqm"):
    raise RuntimeError("Arabic shaping requires RAQM")
d = Path(__file__).parent / "fixtures"
font = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
size = (416, 608)
scale = 3
image = Image.new("RGB", tuple(n * scale for n in size), "white")
draw = ImageDraw.Draw(image)
rows = [
    ("سجل التسليم", 382, 54, 29),
    ("المخزن", 373, 155, 22),
    ("صندوق ٧٢", 373, 244, 22),
    ("رف ٤١", 373, 328, 22),
    ("المكتب", 178, 155, 22),
    ("ملف ٨٣", 178, 244, 22),
    ("درج ٢٦", 178, 328, 22),
    ("المجموع ٤", 375, 482, 24),
]
draw.rectangle((22 * scale, 126 * scale, 394 * scale, 407 * scale), outline="#8b8b8b", width=2 * scale)
for x0, y0, x1, y1 in [(22, 212, 394, 212), (22, 302, 394, 302), (208, 126, 208, 407)]:
    draw.line(tuple(c * scale for c in (x0, y0, x1, y1)), fill="#8b8b8b", width=2 * scale)
for text, x, y, pts in rows:
    face = ImageFont.truetype(str(font), pts * scale, layout_engine=ImageFont.Layout.RAQM)
    draw.text((x * scale, y * scale), text, font=face, fill="#131313", anchor="ra", direction="rtl", language="ar")
sha = lambda b: hashlib.sha256(b).hexdigest()
captures = {}
for name, data in [("full", image), ("bounded", image.resize(size, Image.Resampling.LANCZOS))]:
    path = d / (name + ".png")
    data.save(path, optimize=True)
    captures[name] = dict(size=data.size, png_sha256=sha(path.read_bytes()), rgb_sha256=sha(data.tobytes()))
row_order = (0, 1, 4, 2, 5, 3, 6, 7)
(d / "truth.json").write_text(json.dumps(dict(version=1, design="Two-column Arabic delivery register",
    font_sha256=sha(font.read_bytes()), reading_order="whole right column, then whole left column",
    text="\n".join(row[0] for row in rows), alternate_paired_rows_text="\n".join(rows[i][0] for i in row_order),
    boxes=[dict(text=text, x=x, y=y, font_px=pts) for text,x,y,pts in rows], images=captures), ensure_ascii=False, indent=2)+"\n")
