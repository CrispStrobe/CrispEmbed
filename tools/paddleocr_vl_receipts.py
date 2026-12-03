#!/usr/bin/env python3
"""Build the PaddleOCR-VL-1.8 publication receipts from one hosted suite artifact.

    gh run download RUN --repo CrispStrobe/CrispEmbed -D ev
    python tools/paddleocr_vl_receipts.py --evidence ev/paddleocr-vl-1.8-<sha> --run RUN

Reads the evidence directory written by .github/workflows/paddleocr-vl.yml
(tools/paddleocr_vl_suite.py: source.txt, source-sha256.txt, gguf-metadata.txt,
suite/<case>/reference.json and suite/<case>/<label>/<arm>/compare.json) and
writes, in the shared schema that tools/ci-heavy/ocr_gguf_publish.py checks:

  tests/results/paddleocr-vl/1.8/hosted-parity.json     F32 `default` arm
  tests/results/paddleocr-vl/1.8/hosted-precision.json  F16 `default` arm

The gated arms are the `default` arm (no gate set, plain greedy): what a user
gets from an upstream-1.5-profile GGUF. A case is `ids_exact` only when the
native input IDs and completion IDs equal the original model's and the native
run reached EOS when the original did. Nothing is relaxed. The production decode
(`no_repeat_ngram=3`) is recorded separately as informational and is never a
gate input. With --check the receipts are only printed, not written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests/results/paddleocr-vl/1.8"
REVISION = "ca6cbfe01cd8f7a226fdc4d0fcfed35f81695e0f"
REPOSITORY = "PaddlePaddle/PaddleOCR-VL-1.8"
GATED_ARM = "default"
INFO_ARMS = ("original-exact-ops", "default-production-decode")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cases_order(commit):
    """Case ids of the fixture at the evidence's own source commit (the fixture may grow later)."""
    text = subprocess.run(["git", "-C", str(ROOT), "show", f"{commit}:tests/fixtures/paddleocr-vl/cases.json"],
                          check=True, capture_output=True, text=True).stdout
    return [c["id"] for c in json.loads(text)["cases"]]


def arm_record(case_dir, label, arm, ref):
    path = case_dir / label / arm / "compare.json"
    if not path.is_file():
        return {"exit": 1, "ids_exact": False, "ids": [], "missing": True}
    c = json.loads(path.read_text(encoding="utf-8"))
    if "checks" not in c:
        return {"exit": 1, "ids_exact": False, "ids": [], "status": c.get("status"),
                "report_sha256": sha(path)}
    n = c["native"]
    ids = n["token_ids"]
    input_equal = n["input_ids"] == ref["input_ids"]
    exact = input_equal and ids == ref["token_ids"] and bool(n["eos"]) == bool(ref["eos"])
    gold = c.get("ground_truth")
    stages_path = case_dir / label / arm / "stages.json"
    rec = {"exit": 0, "ids_exact": exact, "ids": ids,
           "input_ids_equal": input_equal, "first_completion_id_difference": c["first_completion_id_difference"],
           "text_exact": n["text"] == ref["text"], "eos": n["eos"], "capped": n["capped"],
           "cer_vs_original": c["text_metrics"]["cer"], "wer_vs_original": c["text_metrics"]["wer"],
           "gold_cer": None if not gold else {"native": gold["native"]["cer"], "original": gold["python"]["cer"]},
           "mean_confidence": n.get("mean_confidence"), "plain_greedy": n.get("plain_greedy"),
           "no_repeat_ngram_env": n.get("no_repeat_ngram_env"),
           # The runner reports core_env::on() of each variable, i.e. only gates set explicitly in the
           # environment, not the GGUF runtime-profile default; preprocessing_max_abs shows the effect.
           "runner_env_gates": n.get("gates"),
           "preprocessing_max_abs": (c.get("preprocessing") or {}).get("max_abs"),
           "native_warm_median_ms": c["native_warm_median_ms"], "python_warm_median_ms": c["python_warm_median_ms"],
           "gguf_sha256": c["gguf_sha256"], "native_executable_sha256": c["native_executable_sha256"],
           "report_sha256": sha(path)}
    if stages_path.is_file():
        st = json.loads(stages_path.read_text())
        rec["stages_strict_pass"] = st["pass"]
        rec["first_failed_stage_strict"] = st["first_failed_stage"]
    return rec


def build(evidence, run):
    evidence = Path(evidence)
    commit = (evidence / "source.txt").read_text().split()[0]
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise SystemExit(f"source.txt has no exact commit: {commit!r}")
    suite = json.loads((evidence / "suite/summary.json").read_text(encoding="utf-8"))
    if (suite["repository"], suite["revision"]) != (REPOSITORY, REVISION):
        raise SystemExit(f"evidence is for {suite['repository']}@{suite['revision']}, not the 1.8 pin")
    ggufs = {}
    for line in (evidence / "gguf-metadata.txt").read_text().splitlines():
        parts = line.split(" ", 2)
        if len(parts) == 3 and re.fullmatch("[0-9a-f]{64}", parts[1]):
            ggufs[parts[0]] = parts[1]
    provenance = {"workflow": "paddleocr-vl.yml", "run": run, "commit": commit,
                  "suite_summary_sha256": sha(evidence / "suite/summary.json"),
                  "source_sha256_manifest": dict(reversed(l.split()) for l in
                                                 (evidence / "source-sha256.txt").read_text().splitlines() if l.strip()),
                  "gguf_sha256": ggufs, "budgets": suite["budgets"], "arms": suite["arms"]}

    parity_cases, f16_rows, info = [], [], {}
    ref0 = None
    order = cases_order(commit)
    for cid in order:
        d = evidence / "suite" / cid
        if not (d / "reference.json").is_file():
            continue
        ref = json.loads((d / "reference.json").read_text(encoding="utf-8"))
        if ref["revision"] != REVISION:
            raise SystemExit(f"{cid}: reference revision {ref['revision']} differs from the pin")
        ref0 = ref0 or ref
        parity_cases.append({"id": cid, "reference_ids": ref["token_ids"], "reference_text": ref["text"],
                             "reference_eos": ref["eos"], "reference_capped": ref["capped"],
                             "reference_input_ids": len(ref["input_ids"]), "grid_thw": ref["grid_thw"],
                             "reference_sha256": sha(d / "reference.json"),
                             "arms": {"f32": arm_record(d, "f32", GATED_ARM, ref)}})
        a = arm_record(d, "f16", GATED_ARM, ref)
        f16_rows.append({"id": cid, **{k: v for k, v in a.items() if k != "ids"}, "tokens": len(a["ids"]),
                         "reference_tokens": len(ref["token_ids"])})
        for label in ("f32", "f16"):
            for arm in INFO_ARMS:
                r = arm_record(d, label, arm, ref)
                info.setdefault(f"{label}/{arm}", []).append(
                    {"id": cid, **{k: r.get(k) for k in ("exit", "ids_exact", "text_exact", "eos", "cer_vs_original",
                                                          "first_completion_id_difference")}})
    if ref0 is None:
        raise SystemExit("no reference captured in the evidence")
    complete = [c["id"] for c in parity_cases] == order
    common = {"commit": commit, "reference_revision": ref0["revision"], "reference_repository": ref0["repository"],
              "reference_versions": ref0["packages"], "max_new_tokens": ref0["max_tokens"],
              "gated_arm": GATED_ARM, "provenance": provenance}
    parity = {"schema": "crispembed.paddleocr_vl.hosted-parity.v1", **common, "completed": complete,
              "cases": parity_cases, "informational_arms": info}
    precision = {"schema": "crispembed.paddleocr_vl.hosted-precision.v1", **common, "completed": complete,
                 "arms": [{"name": "f16-cpu", "dtype": "f16", "arm": GATED_ARM,
                           "gguf_sha256": ggufs.get("f16"), "cases": f16_rows}]}
    return parity, precision


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--evidence", required=True, type=Path)
    ap.add_argument("--run", required=True, type=int)
    ap.add_argument("--check", action="store_true", help="print the per-case result without writing receipts")
    args = ap.parse_args(argv)
    parity, precision = build(args.evidence, args.run)
    exact = True
    for c in parity["cases"]:
        f32 = c["arms"]["f32"]
        f16 = next(r for r in precision["arms"][0]["cases"] if r["id"] == c["id"])
        exact &= bool(f32["ids_exact"] and f16["ids_exact"])
        print(f"{c['id']}: ref {len(c['reference_ids'])} tokens eos={c['reference_eos']} | "
              f"f32 ids_exact={f32['ids_exact']} | f16 ids_exact={f16['ids_exact']} tokens={f16['tokens']} "
              f"cer={f16.get('cer_vs_original')} eos={f16.get('eos')}")
    for name, rows in parity["informational_arms"].items():
        print(f"  info {name}: " + ", ".join(f"{r['id']}={r['ids_exact']}" for r in rows))
    print("completed:", parity["completed"], "| all gated cases exact:", exact)
    if not args.check:
        OUT.mkdir(parents=True, exist_ok=True)
        for name, data in (("hosted-parity.json", parity), ("hosted-precision.json", precision)):
            (OUT / name).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if exact and parity["completed"] else 1


if __name__ == "__main__":
    sys.exit(main())
