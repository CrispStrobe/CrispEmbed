#!/usr/bin/env python3
"""Quantization sweep for the two HeOCR page-level helpers (UVDoc + scan-table detector).

Quantizes the F16 GGUFs with ``crispembed-quantize`` and compares every recipe
against the ONNX reference archive through the native diff drivers, recording
the final decoded grid / boxes, stage cosines and the actual tensor types
written into each GGUF (requested k-quants silently fall back on rows that are
not 256-aligned and the quantizer keeps ``downsample`` convs and small rows).

Usage:
  python3 tools/sweep_heocr_page_helpers_quant.py \
      --uvdoc-gguf uvdoc-f16.gguf --uvdoc-ref uvdoc-ref.gguf --uvdoc-image page.png \
      --table-det-gguf table-det-f16.gguf --table-det-ref table-det-ref.gguf --table-image page.png \
      --out tests/results/heocr-page-helpers/20270101/quant-sweep.json
"""

import argparse
import collections
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ["F16", "q8_0", "q6_k", "q5_k", "q4_k", "q4_0", "iq4_nl", "q5_0"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_types(path):
    import gguf

    r = gguf.GGUFReader(str(path))
    return dict(collections.Counter(str(t.tensor_type.name) for t in r.tensors))


def parse_diff(text):
    stages = []
    extras = {}
    for line in text.splitlines():
        m = re.match(r"(\S+)\s+cos_min=([-0-9.e+]+)\s+cos_global=([-0-9.e+]+)\s+max_abs=([-0-9.e+]+)\s+rms=([-0-9.e+]+)",
                     line)
        if m:
            stages.append({
                "name": m.group(1),
                "cos_min": float(m.group(2)),
                "cos_global": float(m.group(3)),
                "max_abs": float(m.group(4)),
                "rms": float(m.group(5)),
            })
            continue
        m = re.match(r"boxes_vs_ref\s+count=(\d+)\s+ref=(\d+)\s+max_abs=([-0-9.e+]+)\s+(PASS|FAIL)", line)
        if m:
            extras["boxes"] = {"count": int(m.group(1)), "ref_count": int(m.group(2)),
                               "max_abs": float(m.group(3)), "pass": m.group(4) == "PASS"}
            continue
        m = re.match(r"link_logits_vs_ref\s+n=(\d+)\s+max_abs=([-0-9.e+]+)\s+(PASS|FAIL)", line)
        if m:
            extras["link_logits"] = {"n": int(m.group(1)), "max_abs": float(m.group(2)),
                                     "pass": m.group(3) == "PASS"}
            continue
        m = re.match(r"bend_deg\s+mine=([-0-9.e+]+)\s+ref=([-0-9.e+]+)\s+(PASS|FAIL)", line)
        if m:
            extras["bend_deg"] = {"mine": float(m.group(1)), "ref": float(m.group(2)),
                                  "pass": m.group(3) == "PASS"}
            continue
    return stages, extras


def run_diff(binary, model, ref, image, cache):
    env = dict(os.environ, CRISPEMBED_DIFF_COS_THRESHOLD="0.000001")
    p = subprocess.run([str(binary), str(model), str(ref), str(image)], capture_output=True, text=True, env=env)
    (cache / f"diff-{Path(model).name}.txt").write_text(p.stdout + p.stderr)
    return p.stdout + p.stderr


def sweep_one(name, quantize, f16_gguf, ref, image, binary, out_dir):
    entries = {}
    for recipe in RECIPES:
        row = {}
        if recipe == "F16":
            gguf_path = Path(f16_gguf)
        else:
            gguf_path = out_dir / f"{name}-{recipe}.gguf"
            p = subprocess.run([str(quantize), str(f16_gguf), str(gguf_path), recipe.lower()],
                               capture_output=True, text=True)
            if p.returncode != 0 or not gguf_path.exists():
                row["error"] = (p.stderr or p.stdout)[-400:]
                entries[recipe] = row
                continue
        row["bytes"] = gguf_path.stat().st_size
        row["sha256"] = sha256(gguf_path)
        row["tensor_types"] = tensor_types(gguf_path)
        text = run_diff(binary, gguf_path, ref, image, out_dir)
        stages, extras = parse_diff(text)
        row["stages"] = len(stages)
        row["stages_below_0.999"] = sum(1 for s in stages if s["cos_min"] < 0.999)
        if stages:
            row["min_cos_global"] = min(s["cos_global"] for s in stages)
            row["min_cos_min"] = min(s["cos_min"] for s in stages)
        grid = [s for s in stages if s["name"] == "grid"]
        if grid:
            row["grid_cos_min"] = grid[0]["cos_min"]
            row["grid_cos_global"] = grid[0]["cos_global"]
            row["grid_max_abs"] = grid[0]["max_abs"]
        gp = [s for s in stages if s["name"] == "grid_pixels"]
        if gp:
            row["grid_pixels_max_abs"] = gp[0]["max_abs"]
        for key in ("boxes", "link_logits", "bend_deg"):
            if key in extras:
                row[key] = extras[key]
        entries[recipe] = row
        print(f"{name} {recipe}: bytes={row.get('bytes')} stages={row.get('stages')} "
              f"below={row.get('stages_below_0.999')} min_cos_global={row.get('min_cos_global')}")
    return entries


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quantize", default=str(ROOT / "build/crispembed-quantize"))
    ap.add_argument("--uvdoc-bin", default=str(ROOT / "build/test-uvdoc-diff"))
    ap.add_argument("--table-det-bin", default=str(ROOT / "build/test-heocr-table-det-diff"))
    ap.add_argument("--uvdoc-gguf", required=True)
    ap.add_argument("--uvdoc-ref", required=True)
    ap.add_argument("--uvdoc-image", required=True)
    ap.add_argument("--table-det-gguf", required=True)
    ap.add_argument("--table-det-ref", required=True)
    ap.add_argument("--table-image", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    result = {
        "date": "2027-01-01",
        "source": "F16 GGUF produced by discover_models/convert-*-to-gguf.py",
        "recipes": RECIPES,
        "models": {
            "uvdoc": sweep_one("uvdoc", args.quantize, args.uvdoc_gguf, args.uvdoc_ref, args.uvdoc_image,
                               args.uvdoc_bin, work),
            "heocr_table_det": sweep_one("heocr_table_det", args.quantize, args.table_det_gguf,
                                         args.table_det_ref, args.table_image, args.table_det_bin, work),
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
