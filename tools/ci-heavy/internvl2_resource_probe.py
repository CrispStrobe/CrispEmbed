#!/usr/bin/env python3
"""Generate-only resource probe on retained fresh-comparison scratch tiles.

The normal fresh-comparison harness runs a teacher-forced full-vocabulary logits
pass before free-running generation. That is required for stage/logit parity,
but it is not the memory or timing profile of ordinary OCR generation. This
probe reuses the retained tiles/prompt/completion files from a
`internvl2_fresh_compare.py --keep-work` run, sets
`CRISPEMBED_INTERNVL2_COMPARE_GENERATE_ONLY=1`, and records isolated
generate-only timing, decoded output, and sampled host/GPU peak resources.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_compare_module():
    path = ROOT / "tools" / "ci-heavy" / "internvl2_fresh_compare.py"
    spec = importlib.util.spec_from_file_location("internvl2_fresh_compare", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=["cpu", "cuda", "vulkan"], default="cpu")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--probe", action="append", required=True,
                    help="page:label:precision_mode:gguf_path (repeatable)")
    args = ap.parse_args(argv)

    mod = load_compare_module()
    scratch = Path(args.scratch)
    out_dir = Path(args.out) / "resource-probes"
    out_dir.mkdir(parents=True, exist_ok=True)
    build = scratch / f"build-internvl2-fresh-{args.backend}"
    exe = build / "test-internvl2-fresh-compare"
    if not exe.is_file():
        raise SystemExit(f"missing built comparison executable: {exe}")

    env_base = {
        **os.environ,
        "OMP_NUM_THREADS": str(args.threads),
        "MKL_NUM_THREADS": str(args.threads),
        "OPENBLAS_NUM_THREADS": str(args.threads),
        "CRISPEMBED_INTERNVL2_GELU_ERF": "1",
        "CRISPEMBED_INTERNVL2_BENCH": "1",
        "CRISPEMBED_INTERNVL2_COMPARE_GENERATE_ONLY": "1",
        **mod.backend_env(args.backend),
    }

    def sha256_file(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    records = []
    for spec in args.probe:
        parts = spec.split(":", 3)
        if len(parts) != 4:
            raise SystemExit(f"invalid --probe {spec!r}; expected page:label:mode:gguf_path")
        page, label, mode, gguf = parts
        if mode not in mod.PRECISION_MODES:
            raise SystemExit(f"invalid precision mode {mode!r}")
        gguf_path = Path(gguf)
        if not gguf_path.is_file():
            raise SystemExit(f"missing GGUF: {gguf_path}")
        wdir = scratch / "work" / page
        tiles = wdir / "tiles.f32"
        prompt = wdir / "prompt.ids"
        completion = wdir / "completion.ids"
        for p in (tiles, prompt, completion):
            if not p.is_file():
                raise SystemExit(f"missing retained work file {p}; run fresh compare with --keep-work first")
        nout = out_dir / f"{page}-{label}-{mode}-generate-only.json"
        nlog = out_dir / f"{page}-{label}-{mode}-generate-only.log"
        env = {**env_base, **mod.ARMS["erf"]}
        env.pop("CRISPEMBED_INTERNVL2_PRECISION_MODE", None)
        env.pop("CRISPEMBED_INTERNVL2_F32_EXACT", None)
        env.update(mod.PRECISION_MODES[mode])
        cmd = [str(exe), str(gguf_path), str(tiles), str(prompt), str(completion),
               str(wdir / "unused-reference.gguf"), str(nout), str(args.max_new_tokens), str(args.threads)]
        print(f"[probe] {page} {label} {mode}", flush=True)
        result = mod.run_command(f"probe-{page}-{label}-{mode}", cmd, nlog, env=env,
                                 timeout=7200, sample_resources=True)
        if result["returncode"] != 0 or not nout.is_file():
            raise SystemExit(f"probe failed for {page}:{label}:{mode}; see {nlog.name}")
        native = json.loads(nout.read_text(encoding="utf-8"))
        records.append({
            "page": page,
            "label": label,
            "precision_mode": mode,
            "backend": args.backend,
            "gguf_file": gguf_path.name,
            "gguf_sha256": sha256_file(gguf_path),
            "elapsed_s": result["elapsed_s"],
            "resources": result.get("resources", {}),
            "bench": mod.parse_bench(result["stderr"]),
            "native": {
                "generate_only": native.get("generate_only"),
                "generate_ok": native.get("generate_ok"),
                "generate_eos": native.get("generate_eos"),
                "generate_capped": native.get("generate_capped"),
                "generate_ids": native.get("generate_ids"),
                "generate_text": native.get("generate_text"),
                "timings": native.get("timings"),
                "peak_rss_kib": native.get("peak_rss_kib"),
            },
        })

    report = {
        "schema": "crispembed.internvl2.generate-resource-probe.v1",
        "source_commit": args.source_commit,
        "native_backend": args.backend,
        "threads": args.threads,
        "max_new_tokens": args.max_new_tokens,
        "qualification": {
            "diagnostic_only": True,
            "model_publication": False,
            "default_changed": False,
        },
        "probes": records,
    }
    path = Path(args.out) / "internvl2-generate-resource-probe.json"
    path.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {path} ({len(records)} probes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
