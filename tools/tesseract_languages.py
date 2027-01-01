"""Generate clean line controls and compare native GGUFs with NumPy and Tesseract."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont, features

REVISION = "e12c65a915945e4c28e237a9b52bc4a8f39a0cec"
LINES = {
    "pol": ["Dzień dobry", "Łódź 2026", "Zażółć gęślą jaźń", "Numer faktury 123"],
    "heb": ["שלום עולם", "מספר 123", "תל אביב", "שנת 2026"],
    "fas": ["سلام دنیا", "شماره ۱۲۳", "شهر تهران", "سال 2026"],
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(build, data, out, font):
    if not features.check("raqm"):
        raise RuntimeError("Pillow needs libraqm for bidirectional shaping")
    out.mkdir(exist_ok=True, parents=True)
    report = dict(revision=REVISION, font_sha256=sha(font), models={})

    def run(*cmd):
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=180)
        with (out / "evaluation.log").open("a") as log:
            print(*cmd, file=log)
            print(result.stdout, file=log)
        result.check_returncode()
        return result.stdout

    for lang, lines in LINES.items():
        source = data / (lang + ".traineddata")
        model = report["models"][lang] = dict(source_sha256=sha(source), files={}, lines=[])
        try:
            for precision in ("f32", "f16", "q8_0", "q4_k"):
                dest = out / f"tesseract-{lang}-{precision}.gguf"
                if precision.startswith("f"):
                    run(sys.executable, "models/convert-tesseract-to-gguf.py", "--model", source,
                        "--output", dest, *(["--fp16"] if precision == "f16" else []))
                else:
                    run(build / "crispembed-quantize", out / f"tesseract-{lang}-f32.gguf", dest, precision)
                model["files"][precision] = dict(bytes=dest.stat().st_size, sha256=sha(dest))
            for i, truth in enumerate(lines):
                face = ImageFont.truetype(str(font), 40 if i < 2 else 48)
                left, top, right, bottom = face.getbbox(truth)
                img = Image.new("L", (right - left + 24, bottom - top + 12), 255)
                ImageDraw.Draw(img).text((12 - left, 6 - top), truth, font=face, fill=0)
                path = out / f"{lang}-{i}.png"
                img.save(path)
                ref = out / f"{lang}-{i}.ref.gguf"
                dump = run(sys.executable, "tools/dump_tesseract_reference.py", "--model", source,
                           "--image", path, "--output", ref)
                row = dict(truth=truth, image_sha256=sha(path), reference_sha256=sha(ref),
                           official=re.search(r"^Tesseract decode: '(.*)'$", dump, re.M)[1],
                           numpy=re.search(r"^CrispEmbed decode: '(.*)'$", dump, re.M)[1], native={})
                model["lines"].append(row)
                for precision in model["files"]:
                    try:
                        log = run(build / "test-tesseract-lstm-diff", out / f"tesseract-{lang}-{precision}.gguf", ref, path)
                        passed = True
                    except subprocess.CalledProcessError as error:
                        log, passed = error.stdout, False
                    text = re.search(r"^C\+\+ result: '(.*)'$", log, re.M)
                    stages = {name: float(score) for name, score in re.findall(r"^  (\w+) +cos_min=([-0-9.]+)", log, re.M)}
                    row["native"][precision] = dict(text=text[1] if text else None, cosine=stages,
                        parity=passed and "9 PASS, 0 FAIL, 0 SKIP" in log and len(stages) == 9)
                ref.unlink()
        except Exception as error:
            model["error"] = str(error)
        (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    if any("error" in model for model in report["models"].values()):
        raise RuntimeError("Incomplete evaluation, see report.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "data", "out", "font"):
        parser.add_argument(key, type=Path)
    evaluate(**vars(parser.parse_args()))
