#!/usr/bin/env python3
"""Read a short, clean single-column Arabic form with a local Nuqta model."""
import argparse
from pathlib import Path
import sys

from PIL import Image, ImageOps

from nuqta_ocr_lines import bands


def read_lines(reader, page):
    if max(page.size) > 32768 or page.width * page.height > 2400000:
        raise ValueError("Use a smaller form crop")
    rgba = ImageOps.exif_transpose(page).convert("RGBA")
    rgb = Image.new("RGB", rgba.size, "white")
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    lines = []
    for index, (top, bottom) in enumerate(bands(rgb), 1):
        text = reader.recognize(rgb.crop((0, top, rgb.width, bottom)))
        if (not text or not text.strip() or text.splitlines() != [text]
                or any(tag in text for tag in ("\x00", "\ufffd", "<think>", "</think>"))):
            raise ValueError(f"Unable to read line {index} cleanly (rows {top} to {bottom})")
        lines.append(text)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "model", "image"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python/crispembed"))
    from _binding import CrispOcrModel
    try:
        reader = CrispOcrModel(str(args.model.resolve()), n_threads=4, lib_path=str(args.library.resolve()))
        with Image.open(args.image) as image:
            print(read_lines(reader, image))
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
