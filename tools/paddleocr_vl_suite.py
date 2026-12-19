#!/usr/bin/env python3
"""PaddleOCR-VL original-versus-native suite (hosted CI / authorized hosts only).

For every case in tests/fixtures/paddleocr-vl/cases.json this freezes the
original reference first (tools/paddleocr_vl_validate.py reference), then runs
each native arm: the all-stage crispembed-diff (test-paddleocr-vl-stage-diff,
reference-patch-fed) and the decoded-output comparison
(test-paddleocr-vl-run via validate compare, with native preprocessing checked
against the original pixel_values). Arms differ only by environment gates; no
arm changes a default. Initial failures are retained in the evidence directory.

  python tools/paddleocr_vl_suite.py --snapshot ckpt --repository R --revision SHA \
    --gguf f32=paddleocr-vl-1.8-f32.gguf --gguf f16=paddleocr-vl-1.8-f16.gguf \
    --build build --evidence evidence
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
VALIDATE = ROOT / "tools" / "paddleocr_vl_validate.py"

# name -> (gates, plain_greedy). Every arm sets all three parity gates
# explicitly, so arms keep their meaning whatever the GGUF's runtime profile
# defaults are; "default" sets nothing and measures what users get.
# Template = GGUF paddleocr_vl.generation_prompt unless TEMPLATE_V15 is set.
I, P, X = "CRISPEMBED_PADDLEOCR_VL_INTERP_POS", "CRISPEMBED_PADDLEOCR_VL_PREPROC", "CRISPEMBED_PADDLEOCR_VL_EXACT_OPS"
ARMS = {
    "default": ({}, 1),
    "legacy": ({I: "0", P: "0", X: "0"}, 1),
    "interp-pos": ({I: "1", P: "0", X: "0"}, 1),
    "original": ({I: "1", P: "1", X: "0"}, 1),
    "original-exact-ops": ({I: "1", P: "1", X: "1"}, 1),
    "original-legacy-template": ({I: "1", P: "1", X: "0", "CRISPEMBED_PADDLEOCR_VL_TEMPLATE_V15": "0"}, 1),
    "default-production-decode": ({}, 0),
    # Actual production decode is now profile-aware. Keep an explicit n=3
    # legacy-policy comparison so historical adverse results remain reproducible.
    "default-ngram-3": ({"CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM": "3"}, 0),
    "default-ngram-8": ({"CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM": "8"}, 0),
}
STAGE_ARMS = ("default", "legacy", "interp-pos", "original-exact-ops")
REUSE_ARM = "default-reuse-decode-graph"
REUSE_GATE = "CRISPEMBED_PADDLEOCR_VL_REUSE_DECODE_GRAPH"
BENCH_GATE = "CRISPEMBED_QWEN2VL_BENCH"
GATE_NAMES = sorted({k for gates, _ in ARMS.values() for k in gates} | {REUSE_GATE, BENCH_GATE})


def render_input(case, out):
    """Committed image as-is, or a panel source rendered like the OCR quality
    panel (Pillow RGB, BICUBIC resize to the recorded size) so the original and
    native engines read identical bytes."""
    if "image" in case:
        return ROOT / case["image"]
    from PIL import Image
    path = out / "input.png"
    with Image.open(ROOT / case["source"]) as image:
        image = image.convert("RGB")
        if case.get("resize"):
            image = image.resize(tuple(case["resize"]), Image.Resampling.BICUBIC)
        image.save(path)
    return path


def run(label, command, env=None, log=None):
    print(f"[{label}] {' '.join(map(str, command))}", flush=True)
    process = subprocess.run([str(c) for c in command], env=env, text=True, encoding="utf-8", errors="replace",
                             capture_output=True)
    if log:
        Path(log).write_text(process.stdout + "\n--- stderr ---\n" + process.stderr, encoding="utf-8")
    return process


def clean_env(extra):
    env = {k: v for k, v in os.environ.items() if k not in GATE_NAMES}
    env.update(extra)
    env["QWEN2VL_OCR_FORCE_CPU"] = "1"
    return env


def same_native_decode(left, right):
    """Require actual native outputs (not just both arms' metric booleans)."""
    fields = ("grid_thw", "input_ids", "token_ids", "eos", "capped", "text", "raw_text")
    return all(key in left and key in right and left[key] == right[key] for key in fields)


def decode_graph_counts(stderr):
    """Prove the selected execution lane instead of trusting an environment flag."""
    return [
        {"reuse": int(reuse), "builds": int(builds), "steps": int(steps)}
        for reuse, builds, steps in re.findall(
            r"^\[qwen2vl-bench\] decode_graphs: reuse=([01]) builds=(\d+) steps=(\d+)$",
            stderr, re.MULTILINE)
    ]


def decode_graph_ab(left, right, left_counts, right_counts):
    """Count both resident runs, require actual graph reuse and stable output."""
    left_runs, right_runs = left.get("runs", []), right.get("runs", [])
    counts_pass = (
        0 < len(left_runs) == len(right_runs) == len(left_counts) == len(right_counts)
        and all(c["reuse"] == 0 and c["builds"] == c["steps"] and c["steps"] > 1 for c in left_counts)
        and all(c["reuse"] == 1 and 0 < c["builds"] < c["steps"] for c in right_counts)
        and all(a["steps"] == b["steps"] for a, b in zip(left_counts, right_counts))
    )
    decode_pass = (
        bool(left_runs) and left.get("eos") is True and left.get("capped") is False
        and same_native_decode(left, right)
        and all(same_native_decode(left, r) for r in left_runs)
        and all(same_native_decode(right, r) for r in right_runs)
    )
    return {"pass": counts_pass and decode_pass, "decode_equal": decode_pass,
            "graph_counts_pass": counts_pass, "baseline_counts": left_counts, "candidate_counts": right_counts}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--gguf", action="append", required=True, help="label=path (first is the stage-diff precision)")
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=ROOT / "tests/fixtures/paddleocr-vl/cases.json")
    parser.add_argument("--only", action="append", help="case id filter")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-abs", type=float, default=0.002)
    parser.add_argument("--min-cos", type=float, default=0.99999)
    parser.add_argument("--require-production-greedy-default", action="store_true",
                        help="fail if upstream-profile production decode differs from explicitly forced greedy")
    parser.add_argument("--decode-graph-ab", action="store_true",
                        help="opt-in persistent decode graph replay; fail on decoded mismatch or missing graph-count proof")
    args = parser.parse_args(argv)

    ggufs = []
    for item in args.gguf:
        label, _, path = item.partition("=")
        if not path or not Path(path).is_file():
            parser.error(f"--gguf {item!r} must be label=existing_path")
        ggufs.append((label, Path(path)))
    cases = json.loads(args.cases.read_text(encoding="utf-8"))["cases"]
    if args.only:
        cases = [c for c in cases if c["id"] in args.only]
    stage_bin = args.build / "test-paddleocr-vl-stage-diff"
    run_bin = args.build / "test-paddleocr-vl-run"
    args.evidence.mkdir(parents=True, exist_ok=True)
    summary = {"schema": "crispembed.paddleocr_vl.suite.v1", "repository": args.repository,
               "revision": args.revision, "budgets": {"max_abs": args.max_abs, "min_cos": args.min_cos},
               "arms": {k: {"gates": g, "plain_greedy": bool(p)} for k, (g, p) in ARMS.items()},
               "cases": []}

    for case in cases:
        cid = case["id"]
        out = args.evidence / cid
        out.mkdir(parents=True, exist_ok=True)
        record = {"id": cid, "image": case.get("image", case.get("source")), "task": case["task"], "arms": {}}
        gold_path = None
        if "gold" in case:
            gold_path = out / "gold.txt"
            gold_path.write_text(case["gold"], encoding="utf-8")
        elif "gold_file" in case:
            gold_path = ROOT / case["gold_file"]
        elif "gold_json" in case:  # OCR quality panel gold ({"text": ...})
            gold_path = out / "gold.txt"
            gold_path.write_text(json.loads((ROOT / case["gold_json"]).read_text(encoding="utf-8"))["text"],
                                 encoding="utf-8")
        image_path = render_input(case, out)
        record["input_sha256"] = hashlib.sha256(image_path.read_bytes()).hexdigest()
        max_tokens = int(case.get("max_tokens", args.max_tokens))
        arms = {k: v for k, v in ARMS.items() if k in case.get("arms", ARMS)}
        if args.decode_graph_ab:
            # Keep the existing default arm as the same-pixel/greedy control.
            arms["default"] = ({BENCH_GATE: "1"}, 1)
            arms[REUSE_ARM] = ({BENCH_GATE: "1", REUSE_GATE: "1"}, 1)
            summary["arms"]["default"] = {"gates": {BENCH_GATE: "1"}, "plain_greedy": True}
            summary["arms"][REUSE_ARM] = {"gates": {BENCH_GATE: "1", REUSE_GATE: "1"}, "plain_greedy": True}

        # 1. Freeze the original reference before any native comparison.
        ref_json, ref_gguf = out / "reference.json", out / "reference.gguf"
        p = run(f"{cid}:reference", [sys.executable, VALIDATE, "reference", "--model", args.snapshot,
                                     "--repository", args.repository, "--revision", args.revision,
                                     "--image", image_path, "--task", case["task"],
                                     "--max-tokens", str(max_tokens), "--threads", str(args.threads),
                                     "--repeat", "2", "--output", ref_json, "--dump-reference", ref_gguf],
                log=out / "reference.log")
        if p.returncode:
            record["reference_failed"] = p.returncode
            summary["cases"].append(record)
            continue
        ref = json.loads(ref_json.read_text(encoding="utf-8"))
        record["reference"] = {k: ref[k] for k in ["grid_thw", "eos", "capped", "text"]}
        record["reference"]["tokens"] = len(ref["token_ids"])
        record["reference"]["warm_ms"] = ref["timing"]["runs_ms"][1:]

        record["production_greedy_default"] = {}
        if args.decode_graph_ab:
            record["decode_graph_ab"] = {}
        for label, gguf in ggufs:
            decode_anchors = {}
            graph_counts = {}
            for arm, (gates, plain) in arms.items():
                key = f"{label}/{arm}"
                env = clean_env(gates)
                arm_out = out / label / arm
                arm_out.mkdir(parents=True, exist_ok=True)
                result = {}
                # 2. All-stage numerical comparison (vision gate only affects it).
                if arm in STAGE_ARMS:
                    p = run(f"{cid}:{key}:stages", [stage_bin, gguf, ref_gguf, str(args.threads), str(args.max_abs),
                                                   str(args.min_cos)], env=env, log=arm_out / "stages.log")
                    line = next((l for l in p.stdout.splitlines() if l.startswith("{")), None)
                    if line:
                        (arm_out / "stages.json").write_text(line + "\n", encoding="utf-8")
                        st = json.loads(line)
                        result["stages"] = {"pass": st["pass"], "first_failed_stage": st["first_failed_stage"],
                                            "first_argmax_equal": st["first_argmax_equal"],
                                            "worst": max(st["stages"], key=lambda s: s.get("max_abs", 0.0))["name"]}
                    else:
                        result["stages"] = {"returncode": p.returncode}
                # 3. Decoded output, preprocessing and timing.
                cmp_json = arm_out / "compare.json"
                command = [sys.executable, VALIDATE, "compare", "--reference", ref_json, "--native", run_bin,
                           "--gguf", gguf, "--image", image_path, "--stage-reference", ref_gguf,
                           "--plain-greedy", str(plain), "--output", cmp_json]
                if gold_path:
                    command += ["--gold", gold_path]
                p = run(f"{cid}:{key}:compare", command, env=env, log=arm_out / "compare.log")
                if cmp_json.is_file():
                    c = json.loads(cmp_json.read_text(encoding="utf-8"))
                    if "checks" in c:
                        if arm in ("default", "default-production-decode", REUSE_ARM):
                            decode_anchors[arm] = c["native"]
                        if args.decode_graph_ab and arm in ("default", REUSE_ARM):
                            stderr = Path(str(cmp_json) + ".native.stderr.log")
                            if stderr.is_file():
                                graph_counts[arm] = decode_graph_counts(stderr.read_text(encoding="utf-8", errors="replace"))
                        result["decode"] = {
                            "request_parity_pass": c["request_parity_pass"],
                            "input_ids_equal": c["checks"]["input_ids"],
                            "first_input_id_difference": c["first_input_id_difference"],
                            "token_ids_equal": c["checks"]["token_ids"],
                            "first_completion_id_difference": c["first_completion_id_difference"],
                            "reference_margin_at_first_difference": c.get("reference_margin_at_first_difference"),
                            "reference_min_margin": c.get("reference_min_margin"),
                            "native_eos": c["native"]["eos"], "native_capped": c["native"]["capped"],
                            "text_vs_reference": c["text_metrics"],
                            "preprocessing": c.get("preprocessing"),
                            "native_text": c["native"]["text"],
                            "native_warm_median_ms": c["native_warm_median_ms"],
                            "python_warm_median_ms": c["python_warm_median_ms"],
                        }
                        if "ground_truth" in c:
                            result["decode"]["gold"] = c["ground_truth"]
                    else:
                        result["decode"] = c
                record["arms"][key] = result
            if {"default", "default-production-decode"} <= arms.keys():
                record["production_greedy_default"][label] = same_native_decode(
                    decode_anchors.get("default", {}), decode_anchors.get("default-production-decode", {}))
            if args.decode_graph_ab:
                record["decode_graph_ab"][label] = decode_graph_ab(
                    decode_anchors.get("default", {}), decode_anchors.get(REUSE_ARM, {}),
                    graph_counts.get("default", []), graph_counts.get(REUSE_ARM, []))
        summary["cases"].append(record)
        (args.evidence / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n",
                                                    encoding="utf-8")

    # Markdown table for the job summary (numbers only; no verdict beyond the data).
    lines = ["| case | arm | stages | first failed | ids | tokens | EOS | CER vs orig | CER vs gold (native/orig) "
             "| preproc max_abs | native/python warm ms |", "|" + "---|" * 11]
    for record in summary["cases"]:
        if "reference_failed" in record:
            lines.append(f"| {record['id']} | — | reference failed ({record['reference_failed']}) |" + " |" * 8)
            continue
        for key, r in record["arms"].items():
            st, d = r.get("stages", {}), r.get("decode", {})
            gold = d.get("gold")
            pre = d.get("preprocessing") or {}
            lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                record["id"], key, st.get("pass", "—"), st.get("first_failed_stage", "—"),
                d.get("input_ids_equal", "—"), d.get("token_ids_equal", "—"), d.get("native_eos", "—"),
                f"{d['text_vs_reference']['cer']:.4f}" if "text_vs_reference" in d else "—",
                f"{gold['native']['cer']:.4f}/{gold['python']['cer']:.4f}" if gold else "—",
                pre.get("max_abs", "shape" if pre and not pre.get("same_shape") else "—"),
                f"{d['native_warm_median_ms']:.0f}/{d['python_warm_median_ms']:.0f}" if "native_warm_median_ms" in d
                else "—"))
    (args.evidence / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    # The diagnostic arms still record quality negatives as evidence. The
    # optional production-default check gates only the new profile policy.
    incomplete = [r["id"] for r in summary["cases"] if "reference_failed" in r or any(
        "returncode" in a.get("stages", {}) or a.get("decode", {}).get("status") == "native_failed"
        or "decode" not in a for a in r["arms"].values())]
    if incomplete:
        print(f"incomplete evidence: {incomplete}", file=sys.stderr)
    default_mismatches = []
    if args.require_production_greedy_default:
        default_mismatches = [
            (r["id"], label)
            for r in summary["cases"]
            for label, _ in ggufs
            if r.get("production_greedy_default", {}).get(label) is not True
        ]
        if not summary["cases"]:
            default_mismatches.append(("no cases", ""))
        if default_mismatches:
            print(f"production decode differs from explicit greedy or lacks evidence: {default_mismatches}",
                  file=sys.stderr)
    graph_mismatches = []
    if args.decode_graph_ab:
        graph_mismatches = [
            (r["id"], label)
            for r in summary["cases"]
            for label, _ in ggufs
            if r.get("decode_graph_ab", {}).get(label, {}).get("pass") is not True
        ]
        if not summary["cases"]:
            graph_mismatches.append(("no cases", ""))
        if graph_mismatches:
            print(f"persistent graph replay differs or lacks graph-count evidence: {graph_mismatches}", file=sys.stderr)
    return 1 if incomplete or default_mismatches or graph_mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
