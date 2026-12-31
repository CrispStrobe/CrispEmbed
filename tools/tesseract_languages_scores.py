"""Audit native character scores on frozen and new synthetic lines."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw, ImageFont, features

from tesseract_languages import sha
from tesseract_languages_native_order import verify
from tesseract_languages_order import NUMBER, PANEL, ROOT, native_candidate

# Fixed before the first score run. Report mixed/marked lines separately.
CONTROLS = {
    "heb": ["בית ספר", "חיפה", "עמוד 507", "סעיף 42 לחוק", "תיק ABC", "שָׁלוֹם", "תאריך 12/03"],
    "fas": ["کتاب من", "تهران", "صفحه ۵۰۷", "بخش 42 قانون", "کد ABC", "سَلام", "تاریخ 12/03"],
}


def expected_scores(visual, scores, lang, *, candidate=native_candidate):
    if len(visual) != len(scores) or not all(0 <= x <= 1 and math.isfinite(x) for x in scores):
        raise ValueError("Invalid character scores")
    logical = candidate(visual, lang) if lang in CONTROLS else None
    if logical is None:
        return visual, scores
    aligned = scores[::-1]
    for match in re.finditer(NUMBER, logical):
        start, end = match.span()
        aligned[start:end] = aligned[start:end][::-1]
    return logical, aligned


def probe(binary, model, image, mode, *, beam=False, arabic=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CRISPEMBED_TESSERACT_")}
    if mode is not None:
        env["CRISPEMBED_TESSERACT_RTL_ORDER"] = mode
    if beam:
        env["CRISPEMBED_TESSERACT_BEAM_WIDTH"] = "2"
    if arabic:
        env["CRISPEMBED_TESSERACT_ARABIC_ORDER"] = "1"
    log = subprocess.check_output([binary, model, image], text=True, env=env)
    text = re.search(r"^text=(.*)$", log, re.M)[1]
    scores = list(map(float, re.search(r"^scores=(.*)$", log, re.M)[1].split()))
    aggregate = tuple(map(float, re.search(r"^aggregate=(.*)$", log, re.M)[1].split()))
    if len(aggregate) != 2 or not all(0 <= x <= 1 for x in aggregate):
        raise ValueError("Invalid aggregate confidences")
    return text, scores, aggregate


def check_scores(lang, raw, off, on, beam, ordered, *, frozen_text=None):
    """Check all modes before retaining auditable score vectors."""
    if frozen_text is not None and raw[0] != frozen_text:
        raise ValueError("Default transcript differs from frozen recognition")
    if raw != off:
        raise ValueError("Explicit off differs from default")
    if on[:2] != expected_scores(*raw[:2], lang) or on[2] != raw[2]:
        raise ValueError("Greedy text, character scores or aggregate confidence changed unexpectedly")
    expected = (native_candidate(beam[0], lang) or beam[0]) if lang in CONTROLS else beam[0]
    if beam[1] or ordered != (expected, [], beam[2]):
        raise ValueError("Beam transcript or confidence changed unexpectedly")
    return dict(visual=raw[0], enabled=on[0], visual_scores=raw[1], enabled_scores=on[1],
                sequence=raw[2][0], word=raw[2][1], explicit_off_equal=True,
                beam_visual=beam[0], beam_enabled=ordered[0], beam_sequence=beam[2][0],
                beam_word=beam[2][1])


def audit(build, data, font, tmp):
    if not features.check("raqm"):
        raise RuntimeError("Pillow needs libraqm")
    frozen = json.loads((PANEL / "report.json").read_text())
    verify(font, frozen["font_sha256"])
    binary = build / "test-tesseract-rtl-order-scores"
    rows = []
    for lang, model in frozen["models"].items():
        source = data / f"{lang}.traineddata"
        verify(source, model["source_sha256"])
        inputs = []
        for i, line in enumerate(model["lines"]):
            image = PANEL / f"{lang}-{i}.png"
            verify(image, line["image_sha256"])
            inputs.append(("frozen", image, line["truth"], line["native"]))
        for i, truth in enumerate(CONTROLS.get(lang, [])):
            face = ImageFont.truetype(str(font), 44)
            left, top, right, bottom = face.getbbox(truth, direction="rtl")
            img = Image.new("L", (right - left + 32, bottom - top + 16), 255)
            ImageDraw.Draw(img).text((16 - left, 8 - top), truth, font=face, fill=0, direction="rtl")
            image = tmp / f"{lang}-control-{i}.png"
            img.save(image)
            inputs.append(("simple" if i < 4 else "mixed_or_marked", image, truth, None))
        for precision in ("f32", "f16"):
            dest = tmp / f"{lang}-{precision}.gguf"
            subprocess.run([sys.executable, ROOT / "models/convert-tesseract-to-gguf.py",
                            "--model", source, "--output", dest,
                            *(["--fp16"] if precision == "f16" else [])], check=True)
            verify(dest, model["files"][precision]["sha256"])
            for group, image, truth, native in inputs:
                args = binary, dest, image
                raw = probe(*args, None)
                off = probe(*args, "0")
                on = probe(*args, "1")
                beam = probe(*args, None, beam=True)
                ordered = probe(*args, "1", beam=True)
                try:
                    if lang in CONTROLS and probe(*args, "1", arabic=True) != on:
                        raise ValueError("Unexpected second reordering with both flags enabled")
                    evidence = check_scores(lang, raw, off, on, beam, ordered,
                                            frozen_text=native[precision]["text"] if native else None)
                except ValueError as exc:
                    raise ValueError(f"{image.name} {precision}: {exc}") from exc
                rows.append(dict(group=group, image=image.name, sha256=sha(image), truth=truth,
                                 precision=precision, **evidence))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "data", "font", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        result = audit(args.build.resolve(), args.data.resolve(), args.font, Path(work))
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
