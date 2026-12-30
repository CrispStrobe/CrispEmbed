"""Replay the frozen line panel through the native diff with ordering off and on."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from tesseract_languages_order import ALPHABETS, PANEL, ROOT, logical_candidate


STAGES = ("input_image", "after_convolve", "after_conv_fc", "after_maxpool",
          "after_lstm_0", "after_lstm_1", "after_lstm_2", "after_lstm_3", "logits")


def parse_stages(log):
    stages = {}
    for name, fields in re.findall(r"^  (\w+) +(cos_min=.*)$", log, re.M):
        metrics = {k: float(v) for k, v in re.findall(r"(\w+)=(\S+)", fields)}
        if (name in stages or not all(math.isfinite(v) for v in metrics.values())
                or metrics.get("cos_min", 0) < 0.99 or not {"max_abs", "mean_abs"} <= metrics.keys()):
            raise ValueError(f"Invalid numerical stage {name}")
        stages[name] = metrics
    if tuple(stages) != STAGES:
        raise ValueError(f"Unexpected numerical stages {tuple(stages)}")
    return stages


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected digest for {path.name}")


def diff(binary, model, ref, image, mode, wanted, numpy_text):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CRISPEMBED_TESSERACT_")}
    if mode is not None:
        env["CRISPEMBED_TESSERACT_RTL_ORDER"] = mode
    proc = subprocess.run([binary, model, ref, image], env=env, text=True,
                          capture_output=True)
    log = proc.stdout + "\n" + proc.stderr
    if wanted is None:
        candidates = re.findall(r"^C\+\+ result: '(.*)'$", proc.stdout, re.M)
        if len(candidates) != 1:
            raise RuntimeError(f"Missing or ambiguous native result for {image.name}")
        wanted = candidates[0]
    mismatch = bool(numpy_text) and wanted != numpy_text
    # The reference stores visual order. Preserve the harness's nonzero exit
    # for any decode mismatch, including intentional logical-order changes.
    if ("9 PASS, 0 FAIL, 0 SKIP" not in log
            or f"C++ result: '{wanted}'" not in log.splitlines()
            or (numpy_text and f"Py  result: '{numpy_text}'" not in log.splitlines())
            or proc.returncode != int(mismatch) or ("decoded output mismatch:" in log) != mismatch):
        raise RuntimeError(f"Unexpected diff for {model.name} {image.name} mode={mode}\n{log}")
    return dict(text=wanted, matches_visual_reference=wanted == numpy_text, exit_code=proc.returncode,
                stages=parse_stages(log))


def replay(build, data, tmp):
    subprocess.run([build / "test-tesseract-rtl-order"], check=True)
    frozen = json.loads((PANEL / "report.json").read_text())
    rows = []
    for lang, model in frozen["models"].items():
        source = data / f"{lang}.traineddata"
        verify(source, model["source_sha256"])
        for precision in ("f32", "f16"):
            dest = tmp / f"{lang}-{precision}.gguf"
            subprocess.run([sys.executable, ROOT / "models/convert-tesseract-to-gguf.py",
                            "--model", source, "--output", dest,
                            *(["--fp16"] if precision == "f16" else [])], check=True)
            verify(dest, model["files"][precision]["sha256"])
        for index, line in enumerate(model["lines"]):
            image = PANEL / f"{lang}-{index}.png"
            verify(image, line["image_sha256"])
            ref = tmp / f"{lang}-{index}.ref.gguf"
            subprocess.run([sys.executable, ROOT / "tools/dump_tesseract_reference.py",
                            "--model", source, "--image", image, "--output", ref], check=True)
            for precision in ("f32", "f16"):
                raw = line["native"][precision]["text"]
                expected = (logical_candidate(raw, lang) or raw) if lang in ALPHABETS else raw
                args = build / "test-tesseract-lstm-diff", tmp / f"{lang}-{precision}.gguf", ref, image
                default = diff(*args, None, raw, line["numpy"])
                off = diff(*args, "0", raw, line["numpy"])
                on = diff(*args, "1", expected, line["numpy"])
                if default != off or default["stages"] != on["stages"]:
                    raise ValueError(f"Changed default or numerical stage for {image.name} {precision}")
                rows.append(dict(image=image.name, precision=precision, truth=line["truth"],
                                 default=default, explicit_off_equal=True, enabled=on))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "data", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        result = replay(args.build.resolve(), args.data.resolve(), Path(work))
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
