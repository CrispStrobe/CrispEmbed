#!/usr/bin/env python3
"""Offline deterministic OCR sharding, worker timing receipts and reconciliation."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import os
import re
import shlex
import subprocess
import sys
import time

import paddle_evidence as paddle

SCHEMA = 1


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha_and_size(path):
    h = hashlib.sha256()
    n = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def ids_sha(ids):
    # Same encoding as benchmark.py.
    return sha(json.dumps(ids).encode())


def rank_for(rid, world):
    return int.from_bytes(hashlib.sha256(rid.encode("utf-8")).digest()[:8], "big") % world


def rank_name(rank):
    return f"rank-{rank:04d}"


def jsonl_bytes(rows):
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")


def jsonl(raw):
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, sort_keys=True)
        stream.write("\n")


def prepare(source, plan_dir, world):
    source, plan_dir = source.resolve(), plan_dir.resolve()
    root = source.parent
    if not 1 <= world <= 4096:
        raise ValueError("world must be between 1 and 4096")
    if plan_dir == root:
        raise ValueError("plan must be a new subdirectory below the source manifest")
    plan_dir.relative_to(root)
    raw = source.read_bytes()
    rows = jsonl(raw)
    if not rows:
        raise ValueError("empty source manifest")
    buckets = [[] for _ in range(world)]
    sizes = [0] * world
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("manifest row must be an object")
        rid = row.get("id")
        if not isinstance(rid, str) or not rid or rid in seen:
            raise ValueError(f"duplicate or empty id: {rid!r}")
        seen.add(rid)
        image = row.get("image")
        if not isinstance(image, str) or not image or Path(image).is_absolute():
            raise ValueError(f"path must be relative to source root: {rid}")
        img = (root / image).resolve()
        img.relative_to(root)
        img_sha, n = file_sha_and_size(img)
        if not n or row.get("sha256", img_sha) != img_sha:
            raise ValueError(f"empty image or SHA mismatch: {rid}")
        rank = rank_for(rid, world)
        folder = plan_dir / rank_name(rank)
        buckets[rank].append(dict(row, sha256=img_sha, image=os.path.relpath(img, folder)))
        sizes[rank] += n
    plan_dir.mkdir(parents=True, exist_ok=False)
    shards = []
    for rank, bucket in enumerate(buckets):
        name = rank_name(rank)
        folder = plan_dir / name
        folder.mkdir()
        manifest = folder / "manifest.jsonl"
        blob = jsonl_bytes(bucket)
        manifest.write_bytes(blob)
        shards.append({"rank": rank, "name": name, "manifest": f"{name}/manifest.jsonl",
                       "manifest_sha256": sha(blob), "selected_ids_sha256": ids_sha([r["id"] for r in bucket]),
                       "requests": len(bucket), "input_bytes": sizes[rank]})
    plan = {"schema": SCHEMA, "algorithm": "sha256-id-first-64-bits-big-endian-mod-world",
            "source_manifest": os.path.relpath(source, plan_dir), "source_manifest_sha256": sha(raw),
            "world": world, "requests": len(rows), "input_bytes": sum(sizes), "shards": shards}
    path = plan_dir / "shards.json"
    write_json(path, plan)
    return {"plan_path": str(path), "plan_sha256": sha(path.read_bytes()),
            "requests": len(rows), "nonempty_shards": sum(bool(b) for b in buckets)}


def load_plan(path, expected_sha):
    path = path.resolve()
    raw = path.read_bytes()
    if sha(raw) != expected_sha:
        raise ValueError("plan SHA256 mismatch")
    plan = json.loads(raw)
    world = plan["world"]
    if (plan.get("schema") != SCHEMA or plan.get("algorithm") != "sha256-id-first-64-bits-big-endian-mod-world"
            or type(world) is not int or world < 1 or len(plan["shards"]) != world):
        raise ValueError("invalid plan schema/world")
    expected = {}
    per_rank = {}
    for rank, spec in enumerate(plan["shards"]):
        name = rank_name(rank)
        if spec["rank"] != rank or spec["name"] != name or spec["manifest"] != f"{name}/manifest.jsonl":
            raise ValueError("invalid rank ordering/name")
        manifest = path.parent / spec["manifest"]
        manifest.resolve().relative_to(path.parent)
        raw = manifest.read_bytes()
        rows = jsonl(raw)
        if (len(rows) != spec["requests"] or sha(raw) != spec["manifest_sha256"]
                or ids_sha([r["id"] for r in rows]) != spec["selected_ids_sha256"]):
            raise ValueError(f"shard manifest identity mismatch: {name}")
        for row in rows:
            rid = row["id"]
            if not isinstance(rid, str) or not rid or rid in expected or rank_for(rid, world) != rank:
                raise ValueError(f"duplicate/wrong shard ID: {rid!r}")
            if not re.fullmatch(r"[a-f0-9]{64}", row["sha256"]):
                raise ValueError(f"invalid input SHA256: {rid}")
            expected[rid] = (rank, row)
        per_rank[rank] = (spec, rows, manifest)
    if len(expected) != plan["requests"] or sum(s["input_bytes"] for s in plan["shards"]) != plan["input_bytes"]:
        raise ValueError("plan totals do not reconcile")
    return plan, expected, per_rank


def good(row):
    return (row.get("error") is None and not row["truncated"]
            and (not row["empty"] or row["allow_empty"]) and row.get("prompt_applied") is not False)


LOCK_FIELDS = ("mode", "unit", "endpoint_kind", "model", "model_revision", "source_revision",
               "backend", "hardware", "profile", "prompt", "max_tokens", "timeout_s",
               "warmup_requests", "concurrency", "max_concurrency", "model_file_sha256")


def valid_record(record, source):
    if (record.get("sha256") != source["sha256"] or "error" not in record
            or record.get("allow_empty") is not source.get("allow_empty", False)
            or not isinstance(record.get("empty"), bool) or not isinstance(record.get("truncated"), bool)
            or (record["error"] is None and not isinstance(record.get("text"), str))
            or (record["error"] is not None and not isinstance(record["error"], str))):
        return False
    if not isinstance(record.get("completion_evidence", "unavailable"), str):
        return False
    try:
        # Even if the worker crashed before summary.json, reject invalid terminal claims.
        paddle.check_terminal(record, 8192)
    except ValueError:
        return False
    return all(source.get(key) == record.get(key) for key in ("reference", "class"))


def reconcile(plan_path, plan_sha, results, destination):
    plan, expected, per_rank = load_plan(plan_path, plan_sha)
    results, destination = results.resolve(), destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    errors, incomplete, timing_missing = [], [], []
    seen, invalid, accepted = set(), set(), {}
    timings = []
    config = None
    expected_names = {s["name"] for s, rows, _ in per_rank.values() if rows}
    if results.exists():
        for child in results.iterdir():
            if child.name.startswith("rank-") and (
                child.name.removesuffix(".timing.json").removesuffix(".claim.json") not in expected_names
            ):
                errors.append(f"unexpected shard artifact: {child.name}")
    for rank, (spec, rows, _) in per_rank.items():
        name = spec["name"]
        if not rows:
            continue
        folder = results / name
        received = []
        record_file = folder / "records.jsonl"
        if record_file.exists():
            for n, line in enumerate(record_file.read_bytes().splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    rid = record["id"]
                    if not isinstance(rid, str) or not rid:
                        raise ValueError("invalid ID")
                except (ValueError, KeyError, TypeError):
                    errors.append(f"{name}: malformed record line {n}")
                    continue
                if rid in seen:
                    errors.append(f"duplicate result ID: {rid}")
                    invalid.add(rid)
                    accepted.pop(rid, None)
                    continue
                seen.add(rid)
                if rid not in expected:
                    errors.append(f"unexpected result ID: {rid}")
                    continue
                intended, source = expected[rid]
                if rank != intended or not valid_record(record, source):
                    errors.append(f"wrong shard or record provenance/schema: {rid}")
                    invalid.add(rid)
                    continue
                accepted[rid] = record
                received.append(record)
        else:
            incomplete.append(f"{name}: records missing")
        summary_file = folder / "summary.json"
        if summary_file.exists():
            try:
                summary = json.loads(summary_file.read_bytes())
                want = {key: spec[key] for key in ("manifest_sha256", "selected_ids_sha256",
                                                   "requests", "input_bytes")}
                want.update(succeeded=sum(r["error"] is None for r in received),
                            failed=sum(r["error"] is not None for r in received),
                            good=sum(good(r) for r in received))
                if (summary.get("schema_version") != 1
                        or any(summary.get(k) != v for k, v in want.items())
                        or len(received) != len(rows)):
                    raise ValueError("summary identity/count mismatch")
                if any(k not in summary for k in LOCK_FIELDS):
                    raise ValueError("missing settings metadata")
                counts = Counter()
                for r in received:
                    try:
                        paddle.check_terminal(r, summary["max_tokens"])
                    except ValueError:
                        invalid.add(r["id"])
                        accepted.pop(r["id"], None)
                        errors.append(f"{name}: invalid terminal receipt: {r['id']}")
                        continue
                    counts[r.get("completion_evidence", "unavailable")] += 1
                if (any(counts[k] for k in paddle.RESULTS.values()) or "completion_evidence_counts" in summary):
                    if summary.get("completion_evidence_counts") != dict(counts):
                        raise ValueError("completion evidence count mismatch")
                if "paddle_gate_error" in summary:
                    raise ValueError("failed Paddle measurement gate")
                if counts["verified_eos"] and counts["verified_eos"] == len(received):
                    if summary.get("generated_tokens") != sum(r["completion_tokens"] for r in received):
                        raise ValueError("completion token count mismatch")
                paddle.validate_run(summary, counts["verified_eos"])
                settings = {k: summary[k] for k in LOCK_FIELDS}
                if summary.get("paddle_batch_slots") is not None:
                    settings.update(paddle_batch_slots=summary["paddle_batch_slots"],
                                    require_shared=summary["require_shared"], require_gpu=summary["require_gpu"],
                                    paddle_backend=summary["paddle_batch"]["measured"]["backend"])
                    if summary["require_gpu"]:
                        settings["paddle_device"] = summary["paddle_batch"]["measured"]["device_description"]
                if config is not None and settings != config:
                    raise ValueError("different benchmark settings")
                config = settings
            except (OSError, ValueError, TypeError, KeyError) as exc:
                errors.append(f"{name}: invalid summary ({exc})")
        else:
            incomplete.append(f"{name}: summary missing")
        receipt = results / f"{name}.timing.json"
        if receipt.exists():
            try:
                clock = json.loads(receipt.read_bytes())
                if (clock["schema"] != SCHEMA or clock["scope"] != "worker_process_wall"
                        or clock["plan_sha256"] != plan_sha or clock["rank"] != rank
                        or clock["manifest_sha256"] != spec["manifest_sha256"]
                        or type(clock["started_unix_ns"]) is not int
                        or type(clock["finished_unix_ns"]) is not int
                        or clock["started_unix_ns"] <= 0
                        or clock["finished_unix_ns"] < clock["started_unix_ns"]
                        or type(clock["returncode"]) is not int):
                    raise ValueError("timing identity/clock invalid")
                duration = (clock["finished_unix_ns"] - clock["started_unix_ns"]) / 1e9
                monotonic = clock.get("elapsed_monotonic_s")
                if monotonic is not None and (not isinstance(monotonic, (int, float))
                        or monotonic < 0 or abs(duration - monotonic) > max(2, 0.05 * monotonic)):
                    raise ValueError("worker wall/monotonic clock discrepancy")
                timings.append(clock)
                if clock["returncode"] != 0:
                    incomplete.append(f"{name}: worker exit {clock['returncode']}")
            except (OSError, ValueError, TypeError, KeyError) as exc:
                errors.append(f"{name}: invalid timing receipt ({exc})")
                timing_missing.append(rank)
        else:
            timing_missing.append(rank)
    missing = [rid for rid in expected if rid not in accepted]
    failed = [rid for rid, r in accepted.items() if r["error"] is not None]
    good_count = sum(good(r) for r in accepted.values())
    makespan = None
    if timings and not timing_missing:
        makespan = (max(c["finished_unix_ns"] for c in timings)
                    - min(c["started_unix_ns"] for c in timings)) / 1e9
        if makespan <= 0:
            errors.append("nonpositive worker makespan")
            makespan = None
    # Stable reconciled order equals shard-plan order. Every accepted ID once.
    ordered = [accepted[rid] for rid in expected if rid in accepted]
    (destination / "records.jsonl").write_bytes(jsonl_bytes(ordered))
    terminal_counts = Counter(r.get("completion_evidence", "unavailable") for r in ordered)
    report = {"schema": SCHEMA, "plan_sha256": plan_sha, "expected": len(expected),
              "completion_evidence_counts": dict(terminal_counts),
              "accepted": len(ordered), "failed_ids": failed, "missing_ids": missing,
              "invalid_ids": sorted(invalid), "integrity_errors": errors,
              "incomplete_shards": incomplete, "timing_missing_ranks": timing_missing,
              "good": good_count, "worker_makespan_s": makespan,
              "observed_good_rows_per_makespan_s": good_count / makespan if makespan and not errors else None,
              "worker_timing_scope": "worker_process_wall",
              "settings": config,
              "complete": not (missing or failed or errors or incomplete or timing_missing)}
    write_json(destination / "reconciliation.json", report)
    return report


def publish_worker_receipt(path, receipt):
    # Exclusive publication, compatible with ordinary files and bucket mounts.
    # A partial receipt cannot pass JSON and identity reconciliation.
    write_json(path, receipt)


def run_worker(plan_path, plan_sha, results, rank, benchmark_args):
    _, _, per_rank = load_plan(plan_path, plan_sha)
    if rank not in per_rank:
        raise ValueError("rank outside plan")
    spec, rows, manifest = per_rank[rank]
    if not rows:
        raise ValueError("do not launch empty shards")
    if any(v == "--limit" or v.startswith("--limit=") for v in benchmark_args):
        raise ValueError("worker may not limit its frozen shard manifest")
    results = results.resolve()
    results.mkdir(parents=True, exist_ok=True)
    name = spec["name"]
    dest = results / name
    receipt = results / f"{name}.timing.json"
    claim = results / f"{name}.claim.json"
    if dest.exists() or receipt.exists() or claim.exists():
        raise ValueError("worker destination exists: use a new run namespace")
    # Reserve once before launching to avoid a duplicate worker publishing a
    # competing receipt. A failed/interrupted shard keeps its claim; use a new
    # run namespace instead of silently retrying benchmark results in place.
    write_json(claim, {"plan_sha256": plan_sha, "rank": rank})
    started = time.time_ns()
    t = time.monotonic()
    code = 1
    try:
        command = [sys.executable, str(Path(__file__).with_name("benchmark.py")),
                   str(manifest), str(dest), *benchmark_args]
        code = subprocess.run(command).returncode
        return code
    finally:
        publish_worker_receipt(receipt, {"schema": SCHEMA, "scope": "worker_process_wall",
                                        "plan_sha256": plan_sha, "manifest_sha256": spec["manifest_sha256"],
                                        "rank": rank, "started_unix_ns": started,
                                        "finished_unix_ns": time.time_ns(),
                                        "elapsed_monotonic_s": time.monotonic() - t, "returncode": code})


def job_commands(plan_path, plan_sha, args, extra):
    plan, _, per_rank = load_plan(plan_path, plan_sha)
    if not re.fullmatch(r".+@sha256:[a-f0-9]{64}", args.image):
        raise ValueError("image digest required")
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", args.run_id) or args.run_id in (".", ".."):
        raise ValueError("invalid run namespace")
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+\.gguf", args.model_file):
        raise ValueError("model basename must be a GGUF")
    if not re.fullmatch(r"[a-f0-9]{64}", args.model_sha256) or not re.fullmatch(r"[a-f0-9]{40}", args.source_revision):
        raise ValueError("exact model SHA256 and source commit required")
    if any(v == "--limit" or v.startswith("--limit=") for v in extra):
        raise ValueError("cannot limit a frozen shard")
    # Dry-run commands cannot override managed volume/model/endpoint paths.
    allowed = {"--mode", "--concurrency", "--max-concurrency", "--prompt",
               "--max-tokens", "--warmup", "--timeout", "--startup-timeout",
               "--profile", "--max-image-bytes", "--paddle-batch-slots"}
    if (len(extra) % 2 or any(k not in allowed for k in extra[::2])
            or len(set(extra[::2])) != len(extra[::2])
            or any(v.startswith("--") for v in extra[1::2])):
        raise ValueError("benchmark options must be unique permitted key/value pairs")
    flags = dict(zip(extra[::2], extra[1::2]))
    if "--paddle-batch-slots" in flags and flags["--paddle-batch-slots"] not in map(str, range(1, 17)):
        raise ValueError("invalid Paddle slot count")
    root = (plan_path.resolve().parent / plan["source_manifest"]).resolve().parent
    remote_plan = "/input/" + plan_path.resolve().relative_to(root).as_posix()
    commands = []
    for rank, (spec, rows, _) in per_rank.items():
        if not rows:
            continue
        file = f"/model/{args.model_file}"
        command = ["hf", "jobs", "run", "--detach", "--flavor", "rtx-pro-6000",
                   "--timeout", args.job_timeout, "--name", f"ce-ocr-{args.run_id}-{spec['name']}",
                   "-v", f"{args.input_volume}:/input:ro", "-v", f"{args.model_volume}:/model:ro",
                   "-v", f"{args.output_volume}:/output:rw", args.image, "--",
                   "python", "/opt/benchmark/shard_manifest.py", "run-worker", remote_plan,
                   f"/output/{args.run_id}", str(rank), "--plan-sha256", plan_sha, "--",
                   "--unit", "page", "--model", args.model_file, "--model-revision", args.model_sha256,
                   "--model-file", file, "--model-sha256", args.model_sha256,
                   "--source-revision", args.source_revision, "--backend", "crispembed-ggml-cuda",
                   "--hardware", "RTX-PRO-6000", "--gpu-device", "0",
                   "--server-command", f"crispembed-server --host 127.0.0.1 --port 8080 --ocr {file}", *extra]
        commands.append(command)
    return commands


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw:
        i = raw.index("--")
        raw, extra = raw[:i], raw[i+1:]
    else:
        extra = []
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("source", type=Path)
    prep.add_argument("plan_dir", type=Path)
    prep.add_argument("--world", type=int, required=True)
    rec = sub.add_parser("reconcile")
    worker = sub.add_parser("run-worker")
    jobs = sub.add_parser("dry-run-hf")
    for p in (rec, worker, jobs):
        p.add_argument("plan", type=Path)
        p.add_argument("--plan-sha256", required=True)
    for p in (rec, worker):
        p.add_argument("results", type=Path)
    rec.add_argument("destination", type=Path)
    worker.add_argument("rank", type=int)
    for flag in ("image", "input-volume", "model-volume", "output-volume", "run-id",
                 "model-file", "model-sha256", "source-revision"):
        jobs.add_argument("--" + flag, required=True)
    jobs.add_argument("--job-timeout", default="1h")
    a = ap.parse_args(raw)
    if a.action in ("prepare", "reconcile") and extra:
        ap.error("unexpected benchmark options")
    if a.action == "prepare":
        print(json.dumps(prepare(a.source, a.plan_dir, a.world)))
    elif a.action == "reconcile":
        report = reconcile(a.plan, a.plan_sha256, a.results, a.destination)
        print(json.dumps(report))
        return 0 if report["complete"] else 1
    elif a.action == "run-worker":
        return run_worker(a.plan, a.plan_sha256, a.results, a.rank, extra)
    else:
        for cmd in job_commands(a.plan, a.plan_sha256, a, extra):
            print(shlex.join(cmd))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError, TypeError) as exc:
        sys.exit(f"sharding: {exc}")
