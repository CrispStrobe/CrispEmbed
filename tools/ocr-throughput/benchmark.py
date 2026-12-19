#!/usr/bin/env python3
"""Measure *sustained* OCR HTTP throughput, not latency of one image."""
from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import hashlib
import json
import mimetypes
import os
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import paddle_evidence as paddle


def digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest(path, limit, max_bytes):
    """Fingerprint inputs before benchmarking; read image payloads on demand."""
    raw = path.read_bytes()
    rows = []
    seen = set()
    for line in raw.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rid = row["id"]
        if not isinstance(rid, str) or not rid or rid in seen:
            raise ValueError(f"empty or duplicate id: {rid!r}")
        seen.add(rid)
        image = (path.parent / row["image"]).resolve()
        size = image.stat().st_size
        if not 0 < size <= max_bytes:
            raise ValueError(f"image size outside limit: {rid}")
        sha = digest(image.read_bytes())
        if row.get("sha256", sha) != sha:
            raise ValueError(f"sha256 mismatch: {rid}")
        for key in ("reference", "prompt"):
            if key in row and not isinstance(row[key], str):
                raise ValueError(f"{key} must be a string: {rid}")
        if "allow_empty" in row and not isinstance(row["allow_empty"], bool):
            raise ValueError(f"allow_empty must be boolean: {rid}")
        rows.append(dict(row, id=rid, image=str(image), sha256=sha, size=size))
        if limit is not None and len(rows) >= limit:
            break
    if not rows:
        raise ValueError("empty manifest")
    return rows, digest(raw)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def request_body(row, args):
    if args.route == "pipeline":
        return {"image": row["image"]}
    data = Path(row["image"]).read_bytes()
    if len(data) > args.max_image_bytes or digest(data) != row["sha256"]:
        raise ValueError("input changed after manifest validation")
    mime = mimetypes.guess_type(row["image"])[0] or "image/png"
    if not mime.startswith("image/"):
        raise ValueError("unsupported image extension")
    content = [{"type": "image_url", "image_url": {
        "url": f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"}}]
    prompt = row.get("prompt", args.prompt)
    if prompt:
        content.append({"type": "text", "text": prompt})
    return {"model": args.model, "messages": [{"role": "user", "content": content}],
            "max_tokens": args.max_tokens, "temperature": 0.0}


def decoded(row, body, args):
    """Do not invent token counts, finish status or confidence."""
    if not isinstance(body, dict) or body.get("error"):
        raise ValueError("server returned error object")
    if args.route == "chat":
        if not isinstance(body["choices"], list) or len(body["choices"]) != 1:
            raise ValueError("expected one completion")
        choice = body["choices"][0]
        text = choice["message"]["content"]
        finish = choice.get("finish_reason")
        usage = body.get("usage") or {}
        tokens = usage.get("completion_tokens")
        extra = body.get("crispembed", {})
        if not isinstance(extra, dict):
            raise ValueError("malformed metadata")
        prompt_applied = extra.get("prompt_applied")
        if prompt_applied is not None and type(prompt_applied) is not bool:
            raise ValueError("invalid prompt status")
        n_regions = None
        evidence = paddle.HEURISTIC if "crispembed" in body else "server_reported"
    else:
        text = body["text"]
        finish, tokens, prompt_applied = None, None, None
        n_regions = body.get("n_regions")
        evidence = "unavailable"
    if not isinstance(text, str):
        raise ValueError("non-string OCR result")
    if tokens is not None and (type(tokens) is not int or tokens < 0):
        raise ValueError("invalid completion token count")
    result = {"id": row["id"], "sha256": row["sha256"], "text": text,
              "finish_reason": finish, "completion_evidence": evidence, "completion_tokens": tokens,
              "prompt_applied": prompt_applied, "n_regions": n_regions,
              "empty": not text.strip(), "allow_empty": row.get("allow_empty", False),
              "truncated": finish == "length", "error": None,
              "regions": body.get("results") if args.route == "pipeline" else None}
    if args.route == "chat":
        paddle.capture(extra, result, getattr(args, "max_tokens", 8192))
        native = result["finish_reason_provenance"] == paddle.PROVENANCE
        if getattr(args, "paddle_batch_slots", None) and not native:
            raise ValueError("missing Paddle terminal evidence")
        if native and row.get("prompt", getattr(args, "prompt", "")) and prompt_applied is None:
            raise ValueError("missing native prompt acknowledgement")
    return result


def failed(row, reason, status=None):
    return {"id": row["id"], "sha256": row["sha256"], "text": None,
            "error": reason, "http_status": status, "empty": False,
            "truncated": False, "completion_tokens": None, "completion_evidence": "unavailable",
            "allow_empty": row.get("allow_empty", False)}


def http_one(row, args):
    start = time.perf_counter()
    status = None
    try:
        # Pipeline paths must refer to the same filesystem and should stay stable
        # through a benchmark. Check bytes independently of the remote server.
        if args.route == "pipeline" and digest(Path(row["image"]).read_bytes()) != row["sha256"]:
            raise ValueError("input changed after manifest validation")
        payload = json.dumps(request_body(row, args)).encode()
        headers = {"Content-Type": "application/json", **args.headers}
        request = Request(args.url, data=payload, headers=headers)
        with build_opener(NoRedirect()).open(request, timeout=args.timeout) as response:
            status = response.status
            body = json.loads(response.read())
        result = decoded(row, body, args)
    except HTTPError as exc:
        status = exc.code
        result = failed(row, f"HTTP {status}", status)
        exc.close()
    except (URLError, TimeoutError, ValueError, OSError, TypeError, KeyError, IndexError, AttributeError) as exc:
        # Never put arbitrary server message bodies or credentials in logs.
        result = failed(row, type(exc).__name__, status)
    result["latency_ms"] = (time.perf_counter() - start) * 1000
    return result


def good(row):
    return row.get("error") is None and not row["truncated"] and (
        not row["empty"] or row["allow_empty"]) and row.get("prompt_applied") is not False


class Controller:
    """Small bounded, completion-driven hill climber; not a model batcher.

    Learn from sustained completed good rows rather than submissions. Explore a
    wider window after improvement; on a plateau reduce to the last useful
    window. Periodically reprobe, and back off on admission/server pressure.
    """
    def __init__(self, initial, maximum):
        self.window, self.maximum = initial, maximum
        self.best_window, self.best_rate = initial, 0.0
        self.history = []
        self.probe = 0

    def observe(self, rate, pressure):
        old = self.window
        self.probe += 1
        if pressure:
            self.window = max(1, old // 2)
            self.best_rate, self.best_window = 0.0, self.window
        elif rate > self.best_rate * 1.03:
            self.best_rate, self.best_window = rate, old
            self.window = min(self.maximum, max(old + 1, int(old * 1.5)))
        elif self.best_window != old:
            self.window = self.best_window
        elif self.probe % 4 == 0:
            self.window = min(self.maximum, old + 1)
        self.history.append({"previous_window": old, "window": self.window,
                             "good_rows_per_s": rate, "pressure": pressure})


def execute(rows, args, emit):
    maximum = args.max_concurrency if args.mode == "adaptive" else args.concurrency
    controller = Controller(args.concurrency, maximum)
    pending = iter(rows)
    exhausted = False
    flights = set()
    start = epoch_start = time.perf_counter()
    epoch_rows = epoch_good = 0
    pressure = False
    with cf.ThreadPoolExecutor(max_workers=maximum) as pool:
        while flights or not exhausted:
            while not exhausted and len(flights) < controller.window:
                try:
                    row = next(pending)
                except StopIteration:
                    exhausted = True
                    break
                flights.add(pool.submit(http_one, row, args))
            if not flights:
                break
            done, flights = cf.wait(flights, return_when=cf.FIRST_COMPLETED)
            for future in done:
                result = future.result()
                emit(result)
                epoch_rows += 1
                epoch_good += int(good(result))
                code = result.get("http_status")
                pressure |= code == 429 or (code is not None and code >= 500) or result.get("error") in (
                    "URLError", "TimeoutError")
            if args.mode == "adaptive" and not exhausted and (
                pressure or epoch_rows >= max(8, 2 * controller.window)
            ):
                now = time.perf_counter()
                controller.observe(epoch_good / max(now - epoch_start, 1e-9), pressure)
                epoch_start = now
                epoch_rows = epoch_good = 0
                pressure = False
    return time.perf_counter() - start, controller.history


def execute_saturate(rows, args, emit, out):
    """Optional exact pinned third-party client; same inputs/prompt/endpoint."""
    from importlib.metadata import version
    if version("saturate") != "0.3.7":
        raise RuntimeError("install the pinned saturate==0.3.7")
    from saturate import Auto, pump, read_output
    import pyarrow as pa
    schema = pa.schema([
        ("id", pa.string()), ("error", pa.string()), ("sha256", pa.string()),
        ("text", pa.string()), ("finish_reason", pa.string()), ("completion_evidence", pa.string()),
        ("completion_tokens", pa.int64()), ("prompt_applied", pa.bool_()),
        ("finish_reason_provenance", pa.string()), ("status", pa.string()), ("eos_verified", pa.bool_()),
        ("terminal_token", pa.int32()), ("token_ids", pa.list_(pa.int32())),
        ("n_regions", pa.int64()), ("empty", pa.bool_()), ("allow_empty", pa.bool_()),
        ("truncated", pa.bool_()), ("regions", pa.null()),
    ])

    def parse(row, body):
        result = decoded(row, body, args)
        result.pop("id")
        result.pop("error")
        return result

    start = time.perf_counter()
    stats = pump(((r["id"], r) for r in rows),
                 lambda row: request_body(row, args), parse,
                 endpoint=args.endpoint.rstrip("/"), output=str(out / "saturate"),
                 headers=args.headers, window=Auto(initial=args.concurrency, min_limit=1,
                                                   max_limit=args.max_concurrency),
                 read_timeout=args.timeout, fail_fast=0,
                 prepare_workers=min(4, args.max_concurrency), schema=schema)
    elapsed = time.perf_counter() - start
    seen = set()
    expected = {r["id"]: r for r in rows}
    for rid, record in read_output(str(out / "saturate")):
        if rid not in expected or rid in seen:
            raise RuntimeError("saturate output ID reconciliation failed")
        seen.add(rid)
        emit(dict(record, id=rid, error=None, latency_ms=None))
    for row in rows:
        if row["id"] not in seen:
            emit(dict(failed(row, "unresolved saturate row; inspect Parquet"), latency_ms=None))
    return elapsed, [{"final_window": getattr(stats, "final_limit", None),
                      "reported_retry_count": getattr(stats, "retries", None)}]


def edit_distance(a, b):
    # Strip common prefix/suffix for OCR text (usually similar).
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    a, b = a[i:], b[i:]
    i = 0
    while i < min(len(a), len(b)) and a[-1-i] == b[-1-i]:
        i += 1
    if i:
        a, b = a[:-i], b[:-i]
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        curr = [i]
        for j, y in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[-1] + 1, prev[j-1] + (x != y)))
        prev = curr
    return prev[-1]


def percentile(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    idx = (len(xs) - 1) * p
    lo = int(idx)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (idx - lo)


def summarize(records, rows, elapsed):
    refs = {r["id"]: r["reference"] for r in rows if "reference" in r}
    counts = dict(succeeded=0, failed=0, empty=0, truncated=0, good=0,
                  prompt_rejected=0, unknown_finish=0)
    latencies, tokens = [], []
    completion_evidence_counts = {}
    char_errors = word_errors = ref_chars = ref_words = matched_refs = 0
    for result in records:
        ok = result.get("error") is None
        counts["succeeded" if ok else "failed"] += 1
        evidence = result.get("completion_evidence", "unavailable")
        completion_evidence_counts[evidence] = completion_evidence_counts.get(evidence, 0) + 1
        if ok:
            counts["empty"] += int(result["empty"])
            counts["truncated"] += int(result["truncated"])
            counts["good"] += int(good(result))
            counts["prompt_rejected"] += int(result.get("prompt_applied") is False)
            counts["unknown_finish"] += int(result.get("finish_reason") is None)
            if result["completion_tokens"] is not None:
                tokens.append(result["completion_tokens"])
            if result["id"] in refs:
                reference, text = refs[result["id"]], result["text"]
                matched_refs += 1
                char_errors += edit_distance(reference, text)
                ref_chars += len(reference)
                a, b = reference.split(), text.split()
                word_errors += edit_distance(a, b)
                ref_words += len(a)
        if result.get("latency_ms") is not None:
            latencies.append(result["latency_ms"])
    return dict(counts, requests=len(rows), elapsed_s=elapsed,
                rows_per_s=counts["succeeded"] / max(elapsed, 1e-9),
                good_rows_per_s=counts["good"] / max(elapsed, 1e-9),
                generated_tokens=sum(tokens) if tokens else None,
                generated_tokens_per_s=sum(tokens) / max(elapsed, 1e-9) if tokens else None,
                completion_token_samples=len(tokens),
                latency_ms={f"p{int(p*100)}": percentile(latencies, p) for p in (0.50, 0.95, 0.99)},
                latency_sample_count=len(latencies), completion_evidence_counts=completion_evidence_counts,
                quality={"reference_count": len(refs), "matched_reference_count": matched_refs,
                         "char_errors": char_errors, "reference_chars": ref_chars,
                         "word_errors": word_errors, "reference_words": ref_words,
                         "cer": char_errors / ref_chars if ref_chars else None,
                         "wer": word_errors / ref_words if ref_words else None})


class GPUSampler:
    """Optional device-wide nvidia-smi samples. Missing is not zero VRAM."""
    def __init__(self, device, destination):
        self.device = device
        self.destination = destination
        self.samples = []
        self.failure = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        started = time.monotonic()
        try:
            with self.destination.open("x", encoding="utf-8") as writer:
                while not self.stop.is_set():
                    output = subprocess.check_output(
                        ["nvidia-smi", "-i", self.device, "--query-gpu=memory.used,utilization.gpu",
                         "--format=csv,noheader,nounits"], text=True, timeout=5,
                        stderr=subprocess.DEVNULL).strip()
                    fields = output.split(",")
                    if len(fields) != 2:
                        raise ValueError("device selector must name a single GPU")
                    used, utilization = map(float, fields)
                    sample = {"seconds": time.monotonic() - started,
                              "vram_mib": used, "gpu_util_percent": utilization}
                    self.samples.append(sample)
                    writer.write(json.dumps(sample) + "\n")
                    writer.flush()
                    self.stop.wait(1)
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            self.failure = type(exc).__name__

    def result(self):
        self.stop.set()
        self.thread.join(timeout=6)
        result = {"gpu_sample_count": len(self.samples), "gpu_sampling_error": self.failure}
        if self.samples and not self.failure and not self.thread.is_alive():
            result["peak_vram_mib"] = max(s["vram_mib"] for s in self.samples)
            result["avg_gpu_util_percent"] = sum(s["gpu_util_percent"] for s in self.samples) / len(self.samples)
        return result


def wait_ready(args, process):
    # No remote probing for an already-running endpoint; only our own subprocess.
    deadline = time.monotonic() + args.startup_timeout
    url = args.endpoint.removesuffix("/v1").rstrip("/") + "/health/ready"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited before ready: {process.returncode}")
        try:
            with build_opener(NoRedirect()).open(url, timeout=1) as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError):
            pass
        time.sleep(0.25)
    raise RuntimeError("server startup timed out")


def paddle_health(args):
    url = args.endpoint.removesuffix("/v1") + "/health"
    with build_opener(NoRedirect()).open(Request(url, headers=args.headers), timeout=args.timeout) as response:
        state = json.load(response)["paddle_batch"]
    paddle.check_health(state, args.paddle_batch_slots)
    return state


def server_env(args):
    env = os.environ.copy()
    if args.paddle_batch_slots:
        env.update(CRISPEMBED_SERVER_OPENAI_CHAT="1", CRISPEMBED_PADDLE_BATCH="1",
                   CRISPEMBED_SERVER_PADDLE_BATCH="1", CRISPEMBED_SERVER_PADDLE_SLOTS=str(args.paddle_batch_slots))
    return env


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("output", type=Path, help="new directory (never overwrites)")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--route", choices=("chat", "pipeline"), default="chat")
    ap.add_argument("--unit", choices=("page", "crop"), required=True)
    ap.add_argument("--mode", choices=("fixed", "adaptive", "saturate"), default="fixed")
    ap.add_argument("--model", required=True, help="server model ID; report label for pipeline")
    ap.add_argument("--model-revision", required=True)
    ap.add_argument("--model-file", type=Path, help="optionally verify a local model before timing")
    ap.add_argument("--model-sha256", help="expected SHA256 of --model-file")
    ap.add_argument("--source-revision", required=True, help="engine source commit or image digest")
    ap.add_argument("--backend", default="unspecified", help="e.g. crispembed-ggml-cuda")
    ap.add_argument("--hardware", default="unspecified", help="exact device, VRAM and CPU")
    ap.add_argument("--paddle-batch-slots", type=int, choices=range(1, 17),
                    help="require native Paddle chat, verified EOS and local server telemetry; enable for managed startup")
    ap.add_argument("--require-shared", action="store_true", help="require measured shared decoder steps")
    ap.add_argument("--require-gpu", action="store_true",
                    help="require measured shared vision, prefill and decode groups with full monitored GPU placement")
    ap.add_argument("--gpu-device", help="sample local nvidia-smi for this single GPU index or UUID")
    ap.add_argument("--profile", default="unspecified", help="versioned benchmark configuration ID")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--max-concurrency", type=int, default=16)
    ap.add_argument("--max-image-bytes", type=int, default=64 << 20)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--warmup", type=int, default=0, help="first N inputs; excluded from measured run")
    ap.add_argument("--api-key-env", help="explicit name of optional bearer-token env var")
    ap.add_argument("--server-command", help="start local CrispEmbed server (argv parsed, never shell)")
    ap.add_argument("--startup-timeout", type=float, default=600)
    args = ap.parse_args(argv)
    if (args.concurrency < 1 or args.max_concurrency < args.concurrency or args.max_image_bytes < 1
            or args.max_tokens < 1 or args.warmup < 0 or args.timeout <= 0 or args.startup_timeout <= 0
            or args.limit is not None and args.limit < 1):
        ap.error("invalid positive limit/window/timeout")
    if args.route == "pipeline" and (args.mode == "saturate" or args.unit != "page" or args.prompt):
        ap.error("pipeline is page-only, with no request prompt or Saturate client")
    if any(not item.strip() for item in (args.model, args.model_revision, args.source_revision,
                                         args.backend, args.hardware, args.profile)):
        ap.error("model, revision and profile metadata cannot be empty")
    split = urlsplit(args.endpoint)
    if split.scheme not in ("http", "https") or not split.hostname or split.username or split.password or split.query or split.fragment:
        ap.error("endpoint must be an HTTP(S) URL without credentials, query or fragment")
    loopback = split.hostname in ("localhost", "127.0.0.1", "::1")
    if args.paddle_batch_slots and (not loopback or args.route != "chat" or split.path.rstrip("/") != "/v1"
                                    or args.max_tokens > 8192):
        ap.error("Paddle batch requires local /v1 chat and at most 8192 tokens")
    if (args.require_shared or args.require_gpu) and (args.paddle_batch_slots or 0) < 2:
        ap.error("shared/GPU evidence requires --paddle-batch-slots of at least two")
    if args.gpu_device and not loopback:
        ap.error("--gpu-device only samples a local GPU")
    if args.route == "pipeline" and not loopback:
        ap.error("pipeline path endpoint requires a local, shared filesystem")
    if args.server_command and (not loopback or not args.endpoint.rstrip("/").endswith("/v1")):
        ap.error("managed CrispEmbed server requires a loopback /v1 endpoint")
    if args.mode == "saturate" and args.route == "chat":
        from importlib.metadata import version, PackageNotFoundError
        try:
            if version("saturate") != "0.3.7":
                raise PackageNotFoundError("saturate==0.3.7")
        except PackageNotFoundError:
            ap.error("install optional requirements-saturate.txt")
    args.headers = {}
    if args.api_key_env:
        secret = os.environ.get(args.api_key_env)
        if not secret:
            ap.error("requested API key environment variable is empty")
        args.headers["Authorization"] = f"Bearer {secret}"
    args.endpoint = args.endpoint.rstrip("/")
    args.url = (args.endpoint + "/chat/completions" if args.route == "chat"
                else args.endpoint.removesuffix("/v1") + "/ocr/pipeline")
    if bool(args.model_file) != bool(args.model_sha256):
        ap.error("--model-file and --model-sha256 must be used together")
    if args.model_file:
        h = hashlib.sha256()
        with args.model_file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != args.model_sha256:
            ap.error("model SHA256 mismatch")
    rows, manifest_sha = manifest(args.manifest, args.limit, args.max_image_bytes)
    if args.route == "pipeline" and any(row.get("prompt") for row in rows):
        ap.error("per-row prompts unsupported in pipeline mode")
    if args.warmup > len(rows):
        ap.error("warmup exceeds selected rows")
    args.output.mkdir(parents=True, exist_ok=False)
    process = log = sampler = None
    if args.gpu_device:
        sampler = GPUSampler(args.gpu_device, args.output / "gpu.jsonl")
        sampler.thread.start()
    full_start = time.perf_counter()
    startup_s = None
    try:
        if args.server_command:
            log = (args.output / "server.log").open("wb")
            process = subprocess.Popen(shlex.split(args.server_command), stdout=log, stderr=subprocess.STDOUT,
                                       env=server_env(args))
            wait_ready(args, process)
            startup_s = time.perf_counter() - full_start
        t_warm = time.perf_counter()
        for row in rows[:args.warmup]:
            result = http_one(row, args)
            if result["error"] is not None:
                raise RuntimeError("warmup request failed")
        warmup_s = time.perf_counter() - t_warm
        before = paddle_health(args) if args.paddle_batch_slots else None
        record_path = args.output / "records.jsonl"
        with record_path.open("x", encoding="utf-8") as writer:
            metadata = {r["id"]: r for r in rows}
            def emit(row):
                src = metadata[row["id"]]
                if "reference" in src:
                    row["reference"] = src["reference"]
                if "class" in src:
                    row["class"] = src["class"]
                writer.write(json.dumps(row, ensure_ascii=False) + "\n")
                writer.flush()
            if args.mode == "saturate":
                elapsed, history = execute_saturate(rows, args, emit, args.output)
            else:
                elapsed, history = execute(rows, args, emit)
        all_s = time.perf_counter() - full_start
        receipt = {"before": before}
        gate_error = None
        if args.paddle_batch_slots:
            try:
                receipt["after"] = paddle_health(args)
                receipt["measured"] = paddle.placement(before, receipt["after"], args.paddle_batch_slots,
                                                       require_gpu=args.require_gpu)
            except (OSError, KeyError, ValueError, TypeError) as exc:
                # Preserve all records and the measured timings, even for an ineligible trial.
                gate_error = str(exc) if type(exc) is ValueError else type(exc).__name__
        sampling = sampler.result() if sampler else {}
        with record_path.open(encoding="utf-8") as stream:
            summary = summarize((json.loads(line) for line in stream), rows, elapsed)
        summary.update(schema_version=1, mode=args.mode, unit=args.unit, endpoint_kind=args.route,
                       model=args.model, model_revision=args.model_revision, source_revision=args.source_revision,
                       backend=args.backend, hardware=args.hardware, profile=args.profile,
                       model_file_sha256=args.model_sha256,
                       manifest_sha256=manifest_sha,
                       selected_ids_sha256=digest(json.dumps([r["id"] for r in rows]).encode()),
                       input_bytes=sum(r["size"] for r in rows), controller_history=history,
                       startup_s=startup_s, warmup_s=warmup_s, warmup_requests=args.warmup, elapsed_including_startup_s=all_s if startup_s else None,
                       good_rows_per_s_including_startup=summary["good"] / all_s if startup_s else None,
                       timeout_s=args.timeout, prompt=args.prompt, max_tokens=args.max_tokens,
                       concurrency=args.concurrency, max_concurrency=args.max_concurrency)
        summary.update(sampling)
        if args.paddle_batch_slots:
            summary.update(paddle_batch_slots=args.paddle_batch_slots, require_shared=args.require_shared,
                           require_gpu=args.require_gpu, paddle_batch=receipt)
            try:
                paddle.validate_run(summary, summary["completion_evidence_counts"].get("verified_eos", 0))
            except ValueError as exc:
                summary["paddle_gate_error"] = gate_error or str(exc)
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary))
        return 1 if summary["failed"] or summary["prompt_rejected"] or summary.get("paddle_gate_error") else 0
    finally:
        if sampler:
            sampler.stop.set()
            sampler.thread.join(timeout=6)
        if process:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if log:
            log.close()


if __name__ == "__main__":
    sys.exit(main())
