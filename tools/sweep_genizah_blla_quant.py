#!/usr/bin/env python3
"""Run the Kraken BLLA crispembed-diff stage comparison over GGUFs and real
page crops, summarising a quantization sweep as JSON.

Inputs:
  --ggufs DIR     directory with GGUFs named <recipe>.gguf (f32, f16, q8_0, ...)
  --images DIR    page images (*.png); for each <stem>.png a reference archive
                  <refs>/ref_<stem>.gguf from tools/dump_kraken_blla_reference.py
  --refs DIR      reference archives (real kraken 7 TorchVGSL intermediates)
  --diff BIN      build/test-kraken-blla-diff
  --out JSON      summary path

Per recipe records the actual tensor types (from a GGUF reader), per-image
class-map argmax mismatches over every heatmap pixel, final-logits (`l_16`)
cos_min/cos_global, stage failures and the stage table counts.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

STAGE_RE = re.compile(
    r"^(\S+)\s+cos_min=(\S+) cos_global=(\S+) max_abs=(\S+) rms=(\S+) mine=(\S+) ref=(\S+) (PASS|FAIL)"
)
ARGMAX_RE = re.compile(r"^class_argmax\s+mismatches=(\d+)/(\d+)\s+(PASS|FAIL)")


def run_diff(diff_bin, gguf, ref, image):
    proc = subprocess.run([diff_bin, gguf, ref, image], capture_output=True, text=True)
    stages = {}
    argmax = None
    for line in proc.stdout.splitlines():
        m = STAGE_RE.match(line)
        if m:
            stages[m.group(1)] = {
                "cos_min": float(m.group(2)),
                "cos_global": float(m.group(3)),
                "max_abs": float(m.group(4)),
                "rms": float(m.group(5)),
                "pass": m.group(8) == "PASS",
            }
            continue
        m = ARGMAX_RE.match(line)
        if m:
            argmax = (int(m.group(1)), int(m.group(2)), m.group(3) == "PASS")
    last = stages.get("l_16", {})
    return {
        "rc": proc.returncode,
        "stages": stages,
        "stage_fail_count": sum(1 for s in stages.values() if not s["pass"]),
        "stage_count": len(stages),
        "argmax_mismatches": argmax[0] if argmax else None,
        "argmax_total": argmax[1] if argmax else None,
        "argmax_pass": argmax[2] if argmax else None,
        "logits_cos_min": last.get("cos_min"),
        "logits_cos_global": last.get("cos_global"),
    }


def tensor_types(gguf_path):
    try:
        import gguf
    except ImportError:
        return None, None
    reader = gguf.GGUFReader(str(gguf_path))
    counts = {}
    non_f32 = []
    for t in reader.tensors:
        name = t.tensor_type.name
        counts[name] = counts.get(name, 0) + 1
        if name != "F32":
            non_f32.append(f"{t.name}:{name}")
    return counts, non_f32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ggufs", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--diff", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--recipes", help="comma list of recipe names (default: all .gguf in --ggufs)")
    args = ap.parse_args()

    gguf_dir = Path(args.ggufs)
    images = sorted(Path(args.images).glob("*.png"))
    refs = Path(args.refs)
    recipes = args.recipes.split(",") if args.recipes else sorted(p.stem for p in gguf_dir.glob("*.gguf"))
    result = {"images": [i.name for i in images], "recipes": {}}
    for recipe in recipes:
        gguf_path = gguf_dir / f"{recipe}.gguf"
        if not gguf_path.exists():
            print(f"skip {recipe}: {gguf_path} missing", file=sys.stderr)
            continue
        per_image = []
        for image in images:
            ref = refs / f"ref_{image.stem}.gguf"
            if not ref.exists():
                print(f"skip {recipe}/{image.name}: reference {ref} missing", file=sys.stderr)
                continue
            r = run_diff(args.diff, str(gguf_path), str(ref), str(image))
            stages = r.pop("stages")
            r["image"] = image.name
            r["failed_stages"] = {k: v["cos_min"] for k, v in stages.items() if not v["pass"]}
            r["min_stage_cos_global"] = min((v["cos_global"] for v in stages.values()), default=None)
            per_image.append(r)
        if not per_image:
            continue
        argmax_mis = sum(r["argmax_mismatches"] or 0 for r in per_image)
        argmax_tot = sum(r["argmax_total"] or 0 for r in per_image)
        logits_cos_min = [r["logits_cos_min"] for r in per_image if r["logits_cos_min"] is not None]
        logits_cos_glob = [r["logits_cos_global"] for r in per_image if r["logits_cos_global"] is not None]
        summary = {
            "gguf_bytes": gguf_path.stat().st_size,
            "images": len(per_image),
            "images_with_identical_class_map": sum(1 for r in per_image if r["argmax_mismatches"] == 0),
            "class_argmax_mismatches": f"{argmax_mis}/{argmax_tot}",
            "class_argmax_agree": 1.0 - argmax_mis / max(1, argmax_tot),
            "logits_cos_min": min(logits_cos_min) if logits_cos_min else None,
            "logits_cos_global_min": min(logits_cos_glob) if logits_cos_glob else None,
            "logits_cos_global_mean": sum(logits_cos_glob) / len(logits_cos_glob) if logits_cos_glob else None,
            "stage_fail_counts": [r["stage_fail_count"] for r in per_image],
            "stage_count": per_image[0]["stage_count"],
        }
        types, non_f32 = tensor_types(gguf_path)
        entry = {"summary": summary, "per_image": per_image}
        if types is not None:
            entry["tensor_types"] = types
            entry["non_f32_tensors"] = non_f32
        result["recipes"][recipe] = entry
        print(
            f"{recipe}: {summary['images_with_identical_class_map']}/{summary['images']} identical class maps, "
            f"argmax {summary['class_argmax_mismatches']}, logits cos_min {summary['logits_cos_min']}, "
            f"cos_glob_min {summary['logits_cos_global_min']}, stage fails {summary['stage_fail_counts']}"
        )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
