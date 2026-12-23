"""Export archived OvisOCR3 plain-OCR comparisons and check page geometry without running a model."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "tests/results/qwen35-ocr/ovisocr3-native-model.json"
ANNOTATIONS = "a45cd84b04ad8b793e775089640e6b681209abea33ead54c1828ddca35fae496"


def stages(receipt):
    coverage = receipt["independent_review"]["arm_coverage"]
    for arm, expected in coverage.items():
        if "raw_declarations" not in expected:
            continue
        command = receipt["producer"]["commands"][arm]
        count = 0
        for line in command["metric_lines"]:
            match = re.match(r"(PASS|FAIL|TRACE) ([\w.]+):? (.*)", line)
            if not match:
                continue
            status, name, rest = match.groups()
            values = dict(re.findall(r"(\w+)=([-\d.e+/]+)", rest))
            if "max_abs" not in values or "norms" not in values:
                continue
            mine, ref = values["norms"].split("/")
            count += 1
            yield dict(arm=arm, index=count, stage=name, status=status,
                       cos_min=values.get("cos_min", ""), cos_global=values.get("cos_global", values.get("cos")),
                       max_abs=values["max_abs"], mean_abs=values.get("mean_abs", ""),
                       native_norm=mine, reference_norm=ref,
                       above_absolute_002=float(values["max_abs"]) > 0.002)
        if count != expected["raw_declarations"]:
            raise ValueError(f"{arm}: unexpected metric count {count}")


def patches(width, height):
    """Match planned_size in src/qwen35_image.cpp before any optional fit."""
    w, h = round(width / 32) * 32, round(height / 32) * 32
    if w * h > 2880**2:
        beta = math.sqrt(width * height / 2880**2)
        w, h = (max(32, math.floor(n / beta / 32) * 32) for n in (width, height))
    elif w * h < 448**2:
        beta = math.sqrt(448**2 / (width * height))
        w, h = (math.ceil(n * beta / 32) * 32 for n in (width, height))
    return w * h // 256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--omnibench", type=Path, help="Pinned OmniDocBench.json annotations")
    args = parser.parse_args()
    rows = list(stages(json.loads(RECEIPT.read_bytes())))
    with args.csv.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Exported {len(rows)} measurements including repeated controls and diagnostic traces")
    if args.omnibench:
        data = args.omnibench.read_bytes()
        if hashlib.sha256(data).hexdigest() != ANNOTATIONS:
            raise ValueError("Unexpected OmniDocBench annotation bytes")
        pages = [row["page_info"] for row in json.loads(data)]
        counts = [patches(page["width"], page["height"]) for page in pages]
        print(dict(pages=len(counts), within_native_limit=sum(n <= 1024 for n in counts),
                   minimum=min(counts), median=statistics.median(counts), maximum=max(counts)))


if __name__ == "__main__":
    main()
