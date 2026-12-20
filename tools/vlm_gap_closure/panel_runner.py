#!/usr/bin/env python3
"""Run the frozen six-page VLM panel on one backend and write a scored receipt.

This is a measurement harness only: it does not change defaults, aliases,
published artifacts or quantizer policies. Model artifacts are verified by
exact Hub revision, byte size and SHA-256 before any inference.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import subprocess
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = Path(__file__).with_name("manifest.json")
PAGE_ORDER = [
    "real_en-form-economic-journal-67.jpg",
    "real_de-degraded-freiligrath-46.jpg",
    "table.png",
    "de_prose.png",
    "en_prose.png",
    "real_de-antiqua-kafka-schloss-211.jpg",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def norm(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = html.unescape(text)
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.split())


def lev(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) > len(b):
        a, b = b, a
    prev = list(range(len(a) + 1))
    for i, ch in enumerate(b, 1):
        cur = [i]
        for j, other in enumerate(a, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ch != other)))
        prev = cur
    return prev[-1]


def score(text: str, page: Path) -> dict:
    gold_path = page.with_suffix(".txt")
    ref = norm(gold_path.read_text(encoding="utf-8")) if gold_path.exists() else ""
    got = norm(text)
    if not ref:
        return {"cer": None, "text_chars": len(got), "reference_chars": 0,
                "error": "gold missing: " + str(gold_path)}
    return {"cer": round(lev(got, ref) / len(ref), 4), "text_chars": len(got),
            "reference_chars": len(ref), "text_sha256": hashlib.sha256(text.encode()).hexdigest()}


def fetch_model(entry: dict, cache_dir: Path, overrides: dict[str, Path]) -> Path:
    if entry["id"] in overrides:
        path = overrides[entry["id"]]
    elif entry.get("artifact_path"):
        path = Path(entry["artifact_path"])
    elif not entry.get("repo") or not entry.get("filename") or not entry.get("revision"):
        raise RuntimeError(
            f"{entry['id']}: local-only unpublished artifact; pass --artifact {entry['id']}=/path/to/file.gguf "
            "(see manifest note/recipe)")
    else:
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(entry["repo"], entry["filename"], revision=entry["revision"],
                                    local_dir=str(cache_dir / entry["id"])))
    if entry.get("bytes") is not None and path.stat().st_size != int(entry["bytes"]):
        raise RuntimeError(f"{entry['id']}: byte size differs: {path.stat().st_size} != {entry['bytes']}")
    if entry.get("sha256"):
        got = sha256(path)
        if got != entry["sha256"]:
            raise RuntimeError(f"{entry['id']}: sha256 differs: {got}")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--cli", type=Path, required=True)
    ap.add_argument("--pages-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--backend", choices=["cpu", "cuda", "vulkan", "metal", "auto"], required=True)
    ap.add_argument("--only", action="append", default=[], help="model id filter (repeatable)")
    ap.add_argument("--cache-dir", type=Path, default=Path("/kaggle/temp/models"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--source-commit", default=None)
    ap.add_argument("--artifact", action="append", default=[], metavar="ID=PATH",
                    help="local GGUF override for one manifest model id (repeatable)")
    args = ap.parse_args()
    overrides: dict[str, Path] = {}
    for item in args.artifact:
        if "=" not in item:
            ap.error("--artifact must be ID=PATH")
        mid, raw_path = item.split("=", 1)
        if mid in overrides:
            ap.error("duplicate --artifact id: " + mid)
        overrides[mid] = Path(raw_path).resolve()

    manifest = json.loads(args.manifest.read_text())
    entries = manifest["models"]
    if args.only:
        wanted = set(args.only)
        entries = [e for e in entries if e["id"] in wanted]
    args.output.mkdir(parents=True, exist_ok=True)
    pages = sorted([p for p in args.pages_dir.iterdir() if p.suffix.lower() in (".png", ".jpg")],
                   key=lambda p: PAGE_ORDER.index(p.name) if p.name in PAGE_ORDER else 99)
    if not pages:
        raise SystemExit("no page images found")
    page_hashes = {p.name: sha256(p) for p in pages}
    commit = args.source_commit
    if commit is None:
        try:
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        except Exception:
            commit = None
    report = {
        "schema": "crispembed.vlm-gap-closure.panel.v1",
        "source_commit": commit,
        "backend": args.backend,
        "threads": args.threads,
        "max_tokens": args.max_tokens,
        "runs": args.runs,
        "pages": page_hashes,
        "cli": {"path": str(args.cli), "sha256": sha256(args.cli) if args.cli.exists() else None},
        "cases": [],
        "models": [],
        "completed": False,
    }

    def save() -> None:
        (args.output / "result.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")

    for entry in entries:
        model_started = time.monotonic()
        try:
            model = fetch_model(entry, args.cache_dir, overrides)
            report["models"].append({k: entry.get(k) for k in
                                      ("id", "repo", "filename", "revision", "sha256", "bytes", "note")} |
                                     {"resolved_path": str(model), "resolved_sha256": sha256(model)})
            save()
        except Exception as exc:
            report["cases"].append({"model": entry["id"], "error": repr(exc)[:1000]})
            save()
            continue
        env = dict(os.environ)
        env.update({str(k): str(v) for k, v in entry.get("env", {}).items()})
        backend_env = {str(k): str(v) for k, v in entry.get("env_by_backend", {}).get(args.backend, {}).items()}
        env.update(backend_env)
        env.update({"CRISPEMBED_VLM_MEM_REPORT": "1"})
        effective_env = {str(k): str(v) for k, v in entry.get("env", {}).items()} | backend_env
        for page in pages:
            for run in range(args.runs):
                tag = f"{entry['id']}--{page.name}--run{run}"
                case = {"model": entry["id"], "page": page.name, "run": run,
                        "page_sha256": page_hashes[page.name], "env": effective_env,
                        "args": entry.get("args", [])}
                cmd = [str(args.cli), "-m", str(model), "--gpu-backend", args.backend,
                       "--ocr", str(page), "--ocr-max-tokens", str(args.max_tokens),
                       "-t", str(args.threads), *entry.get("args", [])]
                started = time.monotonic()
                try:
                    proc = subprocess.run(cmd, capture_output=True, timeout=args.timeout, env=env)
                    text = proc.stdout.decode("utf-8", "replace")
                    stderr = proc.stderr.decode("utf-8", "replace")
                    case["rc"] = proc.returncode
                except subprocess.TimeoutExpired as exc:
                    text = (exc.stdout or b"").decode("utf-8", "replace")
                    stderr = (exc.stderr or b"").decode("utf-8", "replace")
                    case["rc"] = None
                    case["error"] = "timeout"
                case["seconds"] = round(time.monotonic() - started, 3)
                out_dir = args.output / "text" / entry["id"]
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / f"{page.name}.run{run}.txt").write_text(text, encoding="utf-8")
                (out_dir / f"{page.name}.run{run}.stderr").write_text(stderr, encoding="utf-8")
                case.update(score(text, page))
                case["stderr_tail"] = stderr[-1200:]
                report["cases"].append(case)
                save()
                print(json.dumps({k: case.get(k) for k in ("model", "page", "run", "rc", "seconds", "cer")}), flush=True)
        report["models"][-1]["model_seconds"] = round(time.monotonic() - model_started, 3)
        try:
            if not entry.get("artifact_path") and entry["id"] not in overrides:
                model.unlink(missing_ok=True)
        except Exception:
            pass
        save()
    report["completed"] = True
    save()


if __name__ == "__main__":
    main()
