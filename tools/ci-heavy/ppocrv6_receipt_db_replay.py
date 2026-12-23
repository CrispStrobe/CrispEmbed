#!/usr/bin/env python3
"""Replay the frozen receipt and isolate its missing DB box on one probability map."""

import ast
import hashlib
import json
import os
import subprocess
import urllib.request

import numpy as np
from PIL import Image

from ppocrv6_qualification import (
    MODELS, OUT, PADDLE_REV, ROOT, SCRATCH, decode_stdout, require_command, save, sha, text_metrics,
)

RECEIPT = ROOT / "tests/regression/images/cc0/commons_example_receipt.png"
RECEIPT_SHA256 = "0b9d3b590e617f331d17cf4a622f2088693ad58ac4654a9e297afc0d8881840f"
PADDLE_DB_URL = f"https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/{PADDLE_REV}/ppocr/postprocess/db_postprocess.py"
PADDLE_DB_SHA256 = "a7123cfab47c9f326f9442f4e3ec963694c53a12556fc13eb541169a8e66b67f"


def fetch_weight(key, name):
    repo, rev, files = MODELS[key]
    target = SCRATCH / name
    with urllib.request.urlopen(f"https://huggingface.co/{repo}/resolve/{rev}/{name}", timeout=60) as source:
        target.write_bytes(source.read())
    if sha(target) != files[name]:
        raise ValueError(f"{name} has a different SHA-256 from the qualification")
    return target


def paddle_db():
    with urllib.request.urlopen(PADDLE_DB_URL, timeout=60) as source:
        original = source.read()
    if hashlib.sha256(original).hexdigest() != PADDLE_DB_SHA256:
        raise ValueError("Pinned Paddle DB source differs")
    (OUT / "paddle-db.py").write_bytes(original)
    tree = ast.parse(original)
    # boxes_from_bitmap takes NumPy directly. Paddle is needed only by __call__'s tensor adapter.
    tree.body = [node for node in tree.body if not (isinstance(node, ast.Import)
                 and len(node.names) == 1 and node.names[0].name == "paddle")]
    namespace = {}
    exec(compile(tree, PADDLE_DB_URL, "exec"), namespace)
    return namespace["DBPostProcess"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    if sha(RECEIPT) != RECEIPT_SHA256:
        raise ValueError("Receipt pixels differ from the qualification fixture")
    detector = fetch_weight("detector", "PP-OCRv6_tiny_det-f16.gguf")
    recognizer = fetch_weight("recognizer", "PP-OCRv6_tiny_rec-q8-head.gguf")
    frozen = json.loads((RECEIPT.parent / "ground_truth.json").read_text(encoding="utf-8"))
    gold = next(row["text"] for row in frozen["records"] if row["file"] == RECEIPT.name)
    build = SCRATCH / "build"
    env = dict(os.environ, LD_LIBRARY_PATH=str(build), CRISPEMBED_PPOCRV6_FORCE_CPU="1",
               CRISPEMBED_PPOCRV6_DET_GPU="0", CRISPEMBED_PPOCRV6_DET_GPU_LOAD="0",
               CRISPEMBED_PPOCRV6_DESKEW="0", OMP_NUM_THREADS="2")
    report = {
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "ggml_commit": subprocess.check_output(["git", "-C", "ggml", "rev-parse", "HEAD"], cwd=ROOT,
                                               text=True).strip(),
        "image_sha256": RECEIPT_SHA256,
        "weights": {weight.name: sha(weight) for weight in (detector, recognizer)},
        "paddle_db_sha256": PADDLE_DB_SHA256,
        "scope": "DB postprocess on one native probability map and the frozen receipt",
        "pages": {},
        "map_replay": {},
        "source_quality_qualified": False,
    }
    try:
        require_command("configure", ["cmake", "-S", ROOT, "-B", build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
                        "-DGGML_NATIVE=OFF", "-DCRISPEMBED_NATIVE=OFF", "-DGGML_BLAS=OFF", "-DGGML_OPENMP=OFF",
                        "-DGGML_CUDA=OFF", "-DGGML_VULKAN=OFF", "-DGGML_METAL=OFF",
                        "-DCRISPEMBED_BUILD_PPOCRV6_QUALIFICATION=ON"])
        require_command("build", ["cmake", "--build", build, "--target", "ppocrv6-qualification",
                        "test-ppocrv6-det-live", "ocr-detect-postprocess-dump", "test-ocr-detect-score", "--parallel", "2"])
        require_command("geometry", [build / "test-ocr-detect-score"], env)
        for arm, axis in (("rotated", "0"), ("axis", "1"), ("adaptive", "0")):
            result = require_command(arm + "-page", [build / "ppocrv6-qualification", "page", detector,
                                     recognizer, RECEIPT], dict(env, CRISPEMBED_OCR_DETECT_AXIS_BOXES=axis,
                                                     CRISPEMBED_PPOCRV6_ADAPTIVE_BOXES=str(int(arm == "adaptive"))))
            text = decode_stdout(result)
            regions = sum(line.startswith("REGION ") for line in result.stdout.decode().splitlines())
            metrics = text_metrics(text, gold)
            report["pages"][arm] = {"regions": regions, "text": text, "metrics": metrics,
                                    "within_current_cer_gate": metrics["cer"] <= 0.03}
        live = require_command("native-map", [build / "test-ppocrv6-det-live", detector, recognizer, OUT, RECEIPT],
                               dict(env, CRISPEMBED_OCR_DETECT_AXIS_BOXES="0"))
        row = next(line for line in live.stdout.decode().splitlines() if line.startswith("CASE 0 "))
        _, _, height, width, _ = row.split()
        height, width = int(height), int(width)
        map_path = OUT / "0-prob.bin"
        prob = np.fromfile(map_path, dtype="<f4").reshape(height, width)
        with Image.open(RECEIPT) as image:
            src_width, src_height = image.size
        report["probability_map"] = {"width": width, "height": height, "sha256": sha(map_path),
                                     "source_width": src_width, "source_height": src_height}
        paddle = paddle_db()
        for threshold in (0.6, 0.0):
            key = str(threshold)
            compare = report["map_replay"][key] = {}
            for arm, axis in (("rotated", "0"), ("axis", "1")):
                replay = require_command(f"{arm}-{key}", [build / "ocr-detect-postprocess-dump", map_path,
                    height, width, 0.2, threshold, 1.4, 0], dict(env, CRISPEMBED_OCR_DETECT_AXIS_BOXES=axis))
                compare[arm] = [json.loads(line) for line in replay.stdout.decode().splitlines() if line.startswith("{")]
            post = paddle(thresh=0.2, box_thresh=threshold, max_candidates=3000, unclip_ratio=1.4,
                          use_dilation=False, score_mode="fast", box_type="quad")
            boxes, scores = post.boxes_from_bitmap(prob, prob > 0.2, width, height)
            compare["paddle"] = [{"quad": box.tolist(), "score": float(score)}
                                 for box, score in zip(boxes, scores, strict=True)]
        adaptive = report["pages"]["adaptive"]
        if not adaptive["within_current_cer_gate"] or adaptive["regions"] != 42:
            raise ValueError("Adaptive receipt must retain 42 regions and meet the 3% CER gate")
        report["status"] = "complete"
    except Exception as error:
        report.update(status="execution_failure", error=str(error))
        raise
    finally:
        save("receipt-db-replay.json", report)


if __name__ == "__main__":
    main()
