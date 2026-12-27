"""Frozen Nuqta 0.8B reference. Upstream split GGUF, outside the format-1 registry."""
from __future__ import annotations

import hashlib
from pathlib import Path

MODEL = "SalahALHaismawi/Nuqta-Arabic-OCR-0.8B-GGUF"
REVISION = "65f1372ac46f891145b453606af0659fd87e5913"
SOURCE_REVISION = "a82bd43ace70f6bc3139a65e671541b6245a7ca6"
PREPROCESS_REVISION = "9274f2a9b2aa95cb99bb1e7b4d4cc0de90a277c6"
LICENSE = "Apache-2.0"
FILES = (
    ("nuqta-ocr-0.8b-Q4_K_M.gguf", 559595520, "e68f6da1531330fa499e30f4b8d240936299ee6e1e2865dd01aa8ec482960f07"),
    ("nuqta-ocr-0.8b-mmproj-f16.gguf", 204986688, "ca24aaf3a572147676411ba661f754eeadb66aa1daf8d133dc001e556370ed41"),
)
PROMPT = ("Transcribe the Arabic text in this image exactly as written. "
          "Include only the diacritics (tashkeel) that are visible in the image.")
PIXELS = 2_400_000


def verified_pair(directory: Path) -> tuple[Path, Path]:
    """Fail before opening either file in a native library if either pin differs."""
    paths = []
    for name, size, expected in FILES:
        path = directory / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Missing or incorrect size for {name}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Digest mismatch for {name}")
        paths.append(path)
    return paths[0], paths[1]


def target_size(width: int, height: int) -> tuple[int, int]:
    """Match nuqta.preprocess.prepare, including integer rounding for small pages."""
    short, long = sorted((width, height))
    if short <= 0 or long > 32768 or width * height > 32_000_000:
        raise ValueError("Invalid or oversized input")
    area = width * height
    if area <= PIXELS and (short < 450 or long > 2 * short):
        return width, height
    ratio = (PIXELS / area) ** 0.5
    return max(32, int(width * ratio)), max(32, int(height * ratio))
