#!/usr/bin/env python3
"""Run the Muharaf crispembed-diff stage comparison over GGUFs/lines and
summarise a quantization sweep as JSON.

Inputs:
  --ggufs DIR     directory with GGUFs named <recipe>.gguf (f32, f16, q8_0, ...)
  --lines DIR     line images (*.png); for each <stem>.png a reference archive
                  <refs>/<stem>.gguf from tools/dump_muharaf_reference.py
  --refs DIR      reference archives (PyTorch intermediates)
  --diff BIN      build/test-muharaf-diff
  --out JSON      summary path

Per recipe the script records: tensor types actually written (from a GGUF
reader when available), per-line decoded-text equality against the archive
metadata, logits argmax mismatches, logits cos_min/cos_global, and per-stage
failures (rows below 0.999 on cos_min).
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

STAGE_RE = re.compile(r"^(\S+)\s+cos_min=(\S+) cos_global=(\S+) max_abs=(\S+) rms=(\S+) mine=(\S+) ref=(\S+) (PASS|FAIL)")
ARGMAX_RE = re.compile(r"^logits_argmax\s+mismatches=(\d+)/(\d+)\s+(PASS|FAIL)")
DECODED_RE = re.compile(r"^decoded_vs_ref\s+mine=(.*) ref=(.*) (PASS|FAIL)$")


def run_diff(diff_bin, gguf, ref, image):
    proc = subprocess.run([diff_bin, gguf, ref, image], capture_output=True, text=True)
    out = proc.stdout
    stages = {}
    argmax = None
    decoded_equal = None
    decoded = None
    for line in out.splitlines():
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
            continue
        m = DECODED_RE.match(line)
        if m:
            decoded_equal = m.group(3) == "PASS"
            decoded = m.group(1)
        if line.startswith("decoded="):
            decoded = line[len("decoded="):]
    return {
        "rc": proc.returncode,
        "decoded": decoded,
        "decoded_equal": decoded_equal,
        "argmax_mismatches": argmax[0] if argmax else None,
        "steps": argmax[1] if argmax else None,
        "argmax_pass": argmax[2] if argmax else None,
        "logits_cos_min": stages.get("logits", {}).get("cos_min"),
        "logits_cos_global": stages.get("logits", {}).get("cos_global"),
        "stages": stages,
    }


def tensor_types(gguf_path):
    try:
        import gguf
    except ImportError:
        return None
    reader = gguf.GGUFReader(str(gguf_path))
    counts = {}
    for t in reader.tensors:
        name = t.tensor_type.name
        counts[name] = counts.get(name, 0) + 1
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ggufs", required=True)
    ap.add_argument("--lines", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--diff", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--recipes", help="comma list of recipe names (default: all .gguf in --ggufs)")
    args = ap.parse_args()

    gguf_dir = Path(args.ggufs)
    lines = sorted(Path(args.lines).glob("*.png"))
    refs = Path(args.refs)
    recipes = args.recipes.split(",") if args.recipes else sorted(p.stem for p in gguf_dir.glob("*.gguf"))
    result = {"lines": [l.name for l in lines], "recipes": {}}
    for recipe in recipes:
        gguf_path = gguf_dir / f"{recipe}.gguf"
        if not gguf_path.exists():
            print(f"skip {recipe}: {gguf_path} missing", file=sys.stderr)
            continue
        per_line = []
        for image in lines:
            ref = refs / f"{image.stem}.gguf"
            if not ref.exists():
                print(f"skip {recipe}/{image.name}: reference {ref} missing", file=sys.stderr)
                continue
            r = run_diff(args.diff, str(gguf_path), str(ref), str(image))
            stages = r.pop("stages")
            fail_rows = {}
            total_rows = 0
            total_fail_rows = 0
            for name, st in stages.items():
                total_rows += 1
                if not st["pass"]:
                    fail_rows[name] = st["cos_min"]
                    total_fail_rows += 1
            r["stage_fail_stages"] = fail_rows
            r["stage_fail_count"] = total_fail_rows
            r["stage_count"] = total_rows
            r["line"] = image.name
            per_line.append(r)
        good = [r for r in per_line if r["decoded_equal"]]
        cos_glob = [r["logits_cos_global"] for r in per_line if r["logits_cos_global"] is not None]
        cos_min = [r["logits_cos_min"] for r in per_line if r["logits_cos_min"] is not None]
        argmax_total = sum(r["argmax_mismatches"] or 0 for r in per_line)
        steps_total = sum(r["steps"] or 0 for r in per_line)
        summary = {
            "gguf_bytes": gguf_path.stat().st_size,
            "lines_exact": len(good),
            "total": len(per_line),
            "bad_lines": [r["line"] for r in per_line if not r["decoded_equal"]],
            "argmax": f"{argmax_total}/{steps_total}",
            "argmax_mismatches": argmax_total,
            "steps": steps_total,
            "cos_min": min(cos_min) if cos_min else None,
            "cos_glob_min": min(cos_glob) if cos_glob else None,
            "cos_glob_mean": sum(cos_glob) / len(cos_glob) if cos_glob else None,
            "stage_fail_counts": [r["stage_fail_count"] for r in per_line],
            "stage_count": per_line[0]["stage_count"] if per_line else 0,
        }
        types = tensor_types(gguf_path)
        entry = {"summary": summary, "per_line": per_line}
        if types is not None:
            entry["tensor_types"] = types
        result["recipes"][recipe] = entry
        print(f"{recipe}: {summary['lines_exact']}/{summary['total']} exact, argmax {summary['argmax']}, "
              f"cos_min {summary['cos_min']}, cos_glob_min {summary['cos_glob_min']}, "
              f"cos_glob_mean {summary['cos_glob_mean']}, stage fails {summary['stage_fail_counts']}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
