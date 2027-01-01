#!/usr/bin/env python3
"""Run the medieval TrOCR crispembed-diff stage comparison over a set of
GGUFs/lines and summarise a quantization sweep as JSON.

Inputs:
  --ggufs DIR     directory with GGUFs named <recipe>.gguf (f32, f16, q8_0, ...)
  --lines DIR     line images (*.png/*.jpg); for each <stem> a reference archive
                  <refs>/<stem>.gguf from tools/dump_trocr_medieval_reference.py
  --refs DIR      reference archives
  --diff BIN      build/test-trocr-diff
  --out JSON      summary path
"""

import argparse
import collections
import json
import re
import subprocess
import sys
from pathlib import Path

STAGE_RE = re.compile(r"^(\S+)\s+cos_min=(\S+) cos_global=(\S+) max_abs=(\S+) rms=(\S+) mine=(\S+) ref=(\S+) (PASS|FAIL)")
ARGMAX_RE = re.compile(r"^logits_argmax\s+mismatches=(\d+)/(\d+)\s+(PASS|FAIL)")
TOKENS_RE = re.compile(r"^tokens_vs_ref\s+mismatches=(\d+)/(\d+)\s+PASS=(\d)\s+(PASS|FAIL)")
DECODED_RE = re.compile(r"^decoded_vs_ref\s+mine=(.*) ref=(.*) (PASS|FAIL)$")
LOGITS_RE = re.compile(r"^step\d+_logits$")


def tensor_census(path):
    try:
        import gguf
    except Exception:
        return None
    try:
        r = gguf.GGUFReader(str(path))
        counts = collections.Counter(str(t.tensor_type) for t in r.tensors)
        names = {"0": "F32", "1": "F16", "8": "Q8_0", "12": "Q4_K", "13": "Q5_K", "14": "Q6_K", "2": "Q4_0",
                 "6": "Q5_0", "20": "IQ4_NL", "19": "IQ4_XS"}
        return {names.get(k, k): v for k, v in counts.items()}
    except Exception:
        return None


def run_diff(diff_bin, gguf, ref, image):
    proc = subprocess.run([diff_bin, gguf, ref, image], capture_output=True, text=True)
    out = proc.stdout
    stages = {}
    argmax = None
    decoded_equal = None
    tokens = None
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
        m = TOKENS_RE.match(line)
        if m:
            tokens = (int(m.group(1)), int(m.group(2)), m.group(4) == "PASS")
            continue
        m = DECODED_RE.match(line)
        if m:
            decoded_equal = m.group(3) == "PASS"
            decoded = m.group(1)
            continue
        if line.startswith("decoded="):
            decoded = line[len("decoded="):]
    logits_stages = [v for k, v in stages.items() if LOGITS_RE.match(k)]
    return {
        "rc": proc.returncode,
        "decoded": decoded,
        "decoded_equal": decoded_equal,
        "tokens_mismatches": tokens[0] if tokens else None,
        "tokens_total": tokens[1] if tokens else None,
        "argmax_mismatches": argmax[0] if argmax else None,
        "steps": argmax[1] if argmax else None,
        "argmax_pass": argmax[2] if argmax else None,
        "logits_cos_min": min((s["cos_min"] for s in logits_stages), default=None),
        "logits_cos_global_min": min((s["cos_global"] for s in logits_stages), default=None),
        "logits_cos_global_mean": (sum(s["cos_global"] for s in logits_stages) / len(logits_stages)) if logits_stages else None,
        "stages": stages,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ggufs", required=True)
    ap.add_argument("--lines", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--diff", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--recipes", help="comma list of recipe names (default: all .gguf in --ggufs)")
    ap.add_argument("--local-cache", help="optional fast local dir: copy refs once and each GGUF before its 3 runs")
    args = ap.parse_args()

    import shutil

    gguf_dir = Path(args.ggufs)
    lines = sorted(list(Path(args.lines).glob("*.png")) + list(Path(args.lines).glob("*.jpg")))
    refs = Path(args.refs)
    if args.local_cache:
        lc = Path(args.local_cache)
        (lc / "refs").mkdir(parents=True, exist_ok=True)
        local_refs = lc / "refs"
        for image in lines:
            src = refs / f"{image.stem}.gguf"
            if src.exists() and not (local_refs / src.name).exists():
                shutil.copyfile(src, local_refs / src.name)
        refs = local_refs
    recipes = args.recipes.split(",") if args.recipes else sorted(p.stem for p in gguf_dir.glob("*.gguf"))
    result = {"lines": [l.name for l in lines], "recipes": {}}
    for recipe in recipes:
        gguf = gguf_dir / f"{recipe}.gguf"
        if not gguf.exists():
            print(f"skip {recipe}: {gguf} missing", file=sys.stderr)
            continue
        diffs = gguf
        if args.local_cache:
            diffs = Path(args.local_cache) / f"{recipe}.gguf"
            shutil.copyfile(gguf.resolve(), diffs)
        per_line = []
        for image in lines:
            ref = refs / f"{image.stem}.gguf"
            if not ref.exists():
                print(f"skip {recipe}/{image.name}: reference {ref} missing", file=sys.stderr)
                continue
            r = run_diff(args.diff, str(diffs), str(ref), str(image))
            stages = r.pop("stages")
            fail_rows = {n: st["cos_min"] for n, st in stages.items() if not st["pass"]}
            r["stage_fail_stages"] = fail_rows
            r["stage_fail_count"] = len(fail_rows)
            r["stage_count"] = len(stages)
            r["line"] = image.name
            per_line.append(r)
        good = [r for r in per_line if r["decoded_equal"]]
        if args.local_cache:
            try:
                diffs.unlink()
            except OSError:
                pass
        tok_good = [r for r in per_line if r["tokens_mismatches"] == 0]
        cos_glob = [r["logits_cos_global_min"] for r in per_line if r["logits_cos_global_min"] is not None]
        cos_min = [r["logits_cos_min"] for r in per_line if r["logits_cos_min"] is not None]
        argmax_total = sum(r["argmax_mismatches"] or 0 for r in per_line)
        steps_total = sum(r["steps"] or 0 for r in per_line)
        summary = {
            "gguf_bytes": gguf.stat().st_size,
            "lines_exact": len(good),
            "total": len(per_line),
            "bad_lines": [r["line"] for r in per_line if not r["decoded_equal"]],
            "tokens_exact_lines": len(tok_good),
            "argmax": f"{argmax_total}/{steps_total}",
            "argmax_mismatches": argmax_total,
            "steps": steps_total,
            "cos_min": min(cos_min) if cos_min else None,
            "cos_glob_min": min(cos_glob) if cos_glob else None,
            "cos_glob_mean": sum(cos_glob) / len(cos_glob) if cos_glob else None,
            "stage_fail_counts": [r["stage_fail_count"] for r in per_line],
            "stage_count": per_line[0]["stage_count"] if per_line else 0,
        }
        result["recipes"][recipe] = {
            "summary": summary,
            "tensor_types": tensor_census(gguf),
            "per_line": per_line,
        }
        print(f"{recipe}: {summary['lines_exact']}/{summary['total']} exact, argmax {summary['argmax']}, "
              f"cos_min {summary['cos_min']}, cos_glob_min {summary['cos_glob_min']}, "
              f"cos_glob_mean {summary['cos_glob_mean']}, stage fails {summary['stage_fail_counts']}, "
              f"types {result['recipes'][recipe]['tensor_types']}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
