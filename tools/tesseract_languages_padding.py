"""Measure border sensitivity without changing any glyph pixels or production defaults."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw, ImageFont, ImageOps, features, __version__ as pillow_version

from tesseract_languages import sha
from tesseract_languages_native_order import diff, verify
from tesseract_languages_order import PANEL, ROOT, logical_candidate, native_candidate
from tesseract_languages_scores import CONTROLS, check_scores, probe

# Fixed before the run. The two axes vary independently, in source pixels.
BORDERS = ((16, 8), (4, 8), (16, 4), (4, 4))
NEW = {
    "heb": ("בוקר טוב", "מסמך 314", "שלום.", "שעה 10:25"),
    "fas": ("صبح بخیر", "سند ۳۱۴", "سلام.", "ساعت 10:25"),
}


# Independent follow-up to the border sweep. Keep punctuation and mixed
# scripts in the denominator even though the ordering rule is conservative.
HOLDOUT = {
    "heb": ("ירושלים", "שנת לימודים", "חדר 286", "פרק 73 בספר", "תודה.", "מחיר 12.50", "תיק XYZ"),
    "fas": ("شیراز", "روز خوب", "اتاق ۲۸۶", "فصل 73 کتاب", "ممنون.", "قیمت 12.50", "پرونده XYZ"),
}
SIZES = (28, 44, 64)


def cases(lang, holdout):
    if holdout:
        for size in SIZES:
            for i, truth in enumerate(HOLDOUT[lang]):
                name = f"{lang}-holdout-{size}-{i}.png"
                yield name, truth, "simple" if i < 4 else "complex", size, BORDERS[:2]
    else:
        controls = CONTROLS[lang]
        for i, truth in enumerate([*controls, *NEW[lang]]):
            group = ("simple" if i < 4 else "mixed_or_marked") if i < len(controls) else "new"
            yield f"{lang}-control-{i}.png", truth, group, 44, BORDERS


def reframe(original, x, y):
    """Replace the original 16 x 8 border only if it is entirely white."""
    w, h = original.size
    core = original.crop((16, 8, w - 16, h - 8))
    if ImageOps.expand(core, (16, 8), fill=255).tobytes() != original.tobytes():
        raise ValueError("Nonwhite source border")
    return ImageOps.expand(core, (x, y), fill=255)


def field(log, label):
    matches = re.findall(r"^" + re.escape(label) + r": '(.*)'$", log, re.M)
    if len(matches) != 1:
        raise ValueError(f"Expected one {label} transcript")
    return matches[0]


def run(build, data, font, tmp, holdout=False, score_changes=False):
    if not features.check("raqm"):
        raise RuntimeError("The fixed line renderer requires libraqm")
    frozen = json.loads((PANEL / "report.json").read_text())
    baseline = {(r["image"], r["precision"]): r for r in json.loads((PANEL / "scores.json").read_text())}
    verify(font, frozen["font_sha256"])
    binary = build / "test-tesseract-lstm-diff"
    result = dict(pillow=pillow_version, tesseract=subprocess.check_output(
        ["tesseract", "--version"], text=True).splitlines()[0], rows=[])
    for lang in CONTROLS:
        model = frozen["models"][lang]
        source = data / f"{lang}.traineddata"
        verify(source, model["source_sha256"])
        weights = {}
        for prec in ("f32", "f16"):
            dest = tmp / f"{lang}-{prec}.gguf"
            subprocess.run([sys.executable, ROOT / "models/convert-tesseract-to-gguf.py",
                            "--model", source, "--output", dest,
                            *(["--fp16"] if prec == "f16" else [])], check=True)
            verify(dest, model["files"][prec]["sha256"])
            weights[prec] = dest
        for name, truth, group, size, borders in cases(lang, holdout):
            face = ImageFont.truetype(str(font), size)
            left, top, right, bottom = face.getbbox(truth, direction="rtl")
            original = Image.new("L", (right - left + 32, bottom - top + 16), 255)
            ImageDraw.Draw(original).text((16 - left, 8 - top), truth, font=face, fill=0, direction="rtl")
            for x, y in borders:
                image = tmp / name
                reframe(original, x, y).save(image)
                previous = not holdout and group != "new" and (x, y) == BORDERS[0]
                if previous:
                    verify(image, baseline[name, "f32"]["sha256"])
                ref = tmp / "ref.gguf"
                ref.unlink(missing_ok=True)
                output = subprocess.check_output([sys.executable, ROOT / "tools/dump_tesseract_reference.py",
                                                  "--model", source, "--image", image, "--output", ref], text=True)
                numpy = field(output, "CrispEmbed decode")
                row = dict(image=name, group=group, truth=truth, border=[x, y], sha256=sha(image),
                           official=field(output, "Tesseract decode"), numpy=numpy, native={})
                for prec, dest in weights.items():
                    args = binary, dest, ref, image
                    default = diff(*args, None, None, numpy)
                    raw = default["text"]
                    if previous and raw != baseline[name, prec]["visual"]:
                        raise ValueError(f"Changed reference recognition for {name} {prec}")
                    enabled = native_candidate(raw, lang) or raw
                    ordered = diff(*args, "1", enabled, numpy)
                    if ordered["stages"] != default["stages"]:
                        raise ValueError(f"Numerical drift in {name} {prec}")
                    stages = default["stages"]
                    worst = min(stages, key=lambda key: stages[key]["cos_min"])
                    row["native"][prec] = dict(raw=raw, enabled=enabled, worst_stage=worst,
                                               cos_min=stages[worst]["cos_min"], max_abs=max(
                                                   m["max_abs"] for m in stages.values()),
                                               raw_exit=default["exit_code"], enabled_exit=ordered["exit_code"])
                    if score_changes and enabled != (logical_candidate(raw, lang, integers_only=True) or raw):
                        inputs = build / "test-tesseract-rtl-order-scores", dest, image
                        on = probe(*inputs, "1")
                        if on[0] != enabled or probe(*inputs, "1", arabic=True) != on:
                            raise ValueError(f"Score probe and diff disagree for {name} {prec}")
                        row["native"][prec]["scores"] = check_scores(
                            lang, probe(*inputs, None), probe(*inputs, "0"), on,
                            probe(*inputs, None, beam=True), probe(*inputs, "1", beam=True),
                            frozen_text=raw)
                result["rows"].append(row)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "data", "font", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--holdout", action="store_true", help="Run the independent text-size comparison")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        result = run(args.build.resolve(), args.data.resolve(), args.font, Path(work), args.holdout)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
