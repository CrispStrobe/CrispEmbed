"""Render the two authored 512×512 Markdown smoke pages with Pillow."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent


def new_page():
    image = Image.new("RGB", (512, 512), "white")
    return image, ImageDraw.Draw(image)


def render(font_dir, output):
    normal = ImageFont.truetype(font_dir / "arial.ttf", 17)
    bold = ImageFont.truetype(font_dir / "arialbd.ttf", 19)
    title = ImageFont.truetype(font_dir / "arialbd.ttf", 27)
    equation = ImageFont.truetype(font_dir / "arial.ttf", 23)

    image, draw = new_page()
    draw.text((24, 23), "Workshop notes", font=title, fill="black")
    draw.line((24, 67, 488, 67), fill="black", width=2)
    draw.text((24, 95), "Morning", font=bold, fill="black")
    draw.multiline_text(
        (24, 130), "We marked the north wall.\nThe red flag stayed down.",
        font=normal, fill="black", spacing=5,
    )
    draw.text((24, 223), "Checklist", font=bold, fill="black")
    draw.multiline_text(
        (24, 258), "1. Count the blue boxes.\n2. Lock the side door.",
        font=normal, fill="black", spacing=5,
    )
    draw.text((280, 95), "Abend", font=bold, fill="black")
    draw.multiline_text(
        (280, 130), "Die Tür bleibt offen.\nDer Schlüssel liegt hier.",
        font=normal, fill="black", spacing=5,
    )
    draw.text((280, 223), "Morgen", font=bold, fill="black")
    draw.text((280, 258), "Bitte zuerst lüften.", font=normal, fill="black")
    image.save(output / "columns.png")

    image, draw = new_page()
    draw.text((24, 23), "Measurement log", font=title, fill="black")
    draw.text((24, 83), "The two samples were weighed.", font=normal, fill="black")
    draw.rectangle((24, 127, 487, 265), width=2, outline="black")
    for y in (163, 197, 231):
        draw.line((24, y, 487, y), fill="black", width=2)
    draw.line((250, 163, 250, 265), fill="black", width=2)
    draw.text((36, 133), "Mass readings", font=bold, fill="black")
    draw.text((36, 169), "Sample", font=bold, fill="black")
    draw.text((262, 169), "Mass", font=bold, fill="black")
    for y, label, mass in ((203, "A", "12 g"), (237, "B", "15 g")):
        draw.text((36, y), label, font=normal, fill="black")
        draw.text((262, y), mass, font=normal, fill="black")
    draw.text((24, 291), "E = mc²", font=equation, fill="black")
    draw.rectangle((24, 354, 199, 448), fill="#e5effb", outline="#233142", width=2)
    draw.ellipse((41, 365, 113, 437), fill="#e4a734")
    draw.polygon(((127, 429), (155, 369), (184, 429)), fill="#406aa6")
    draw.text((24, 460), "Figure 1. Calibration target.", font=normal, fill="black")
    image.save(output / "structure.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    render(args.font_dir, args.output)


if __name__ == "__main__":
    main()
