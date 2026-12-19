#!/usr/bin/env python3
"""Select a *development* OCR throughput candidate from recorded, repeated runs.

No network, inference, configuration writes or production profile promotion.
Requires fully referenced pages, terminal success and matched immutable input
identity; structured/layout quality must be qualified separately.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import paddle_evidence as paddle

IDENTITY = ("unit", "endpoint_kind", "model", "model_revision", "source_revision",
            "manifest_sha256", "selected_ids_sha256", "backend", "hardware",
            "prompt", "max_tokens", "timeout_s", "input_bytes", "warmup_requests")
PROFILE = ("mode", "concurrency", "max_concurrency")
HEX = re.compile(r"[0-9a-f]{64}\Z")


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def number(value, name, *, positive=False):
    require(type(value) in (float, int) and math.isfinite(value) and
            (value > 0 if positive else value >= 0), f"invalid {name}")
    return value


def bounded_distance(a: str, b: str, limit: int) -> int:
    """Exact Levenshtein when <= limit; otherwise return limit + 1."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    start = 0
    while start < min(len(a), len(b)) and a[start] == b[start]:
        start += 1
    a, b = a[start:], b[start:]
    end = 0
    while end < min(len(a), len(b)) and a[-1-end] == b[-1-end]:
        end += 1
    if end:
        a, b = a[:-end], b[:-end]
    if not a or not b:
        return min(limit + 1, max(len(a), len(b)))
    inf = limit + 1
    prev = {j: j for j in range(min(len(b), limit) + 1)}
    for i, x in enumerate(a, 1):
        lo, hi = max(0, i - limit), min(len(b), i + limit)
        curr = {}
        for j in range(lo, hi + 1):
            curr[j] = i if j == 0 else min(
                inf, prev.get(j, inf) + 1, curr.get(j - 1, inf) + 1,
                prev.get(j - 1, inf) + (x != b[j - 1]))
        if not curr or min(curr.values()) > limit:
            return inf
        prev = curr
    return prev.get(len(b), inf)


def load_run(path: Path, max_cer: float, max_vram_mib: float | None = None):
    s = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    require(s.get("schema_version") == 1, "unsupported summary schema")
    # The current pipeline route does not expose a terminal finish reason; fail
    # closed rather than treating unknown completion as good structured output.
    require(s.get("unit") == "page" and s.get("endpoint_kind") == "chat",
            "only complete page/chat OCR is eligible; layout needs its own gate")
    for key in IDENTITY + PROFILE + ("profile",):
        require(key in s, f"missing summary field {key}")
    for key in ("model", "model_revision", "source_revision", "backend", "hardware", "profile"):
        require(isinstance(s[key], str) and s[key].strip() and s[key] != "unspecified",
                f"unidentified {key}")
    for key in ("manifest_sha256", "selected_ids_sha256"):
        require(isinstance(s[key], str) and HEX.fullmatch(s[key]), f"invalid {key}")
    if s.get("model_file_sha256") is not None:
        require(isinstance(s["model_file_sha256"], str) and HEX.fullmatch(s["model_file_sha256"]),
                "invalid model file digest")
    require(s["mode"] in ("fixed", "adaptive", "saturate"), "unknown mode")
    for key in ("concurrency", "max_concurrency", "max_tokens", "input_bytes", "requests"):
        require(type(s.get(key)) is int and s[key] > 0, f"invalid {key}")
    require(s["concurrency"] <= s["max_concurrency"], "invalid concurrency budget")
    require(type(s["warmup_requests"]) is int and s["warmup_requests"] >= 0, "invalid warmup count")
    require(isinstance(s["prompt"], str), "invalid prompt")
    number(s["timeout_s"], "timeout", positive=True)
    elapsed = number(s.get("elapsed_s"), "elapsed", positive=True)
    if max_vram_mib is not None:
        peak = number(s.get("peak_vram_mib"), "peak VRAM", positive=True)
        require(peak <= max_vram_mib, "peak VRAM exceeds limit")
    for key in ("failed", "truncated", "unknown_finish", "prompt_rejected"):
        require(type(s.get(key)) is int and s[key] == 0, f"nonzero or missing {key}")
    for key in ("good", "succeeded"):
        require(type(s.get(key)) is int and s[key] == s["requests"], f"incomplete {key}")

    page = {}
    evidence_counts = Counter()
    native_tokens = 0
    with (path / "records.jsonl").open(encoding="utf-8") as source:
        for line in source:
            r = json.loads(line)
            rid, sha, label = r.get("id"), r.get("sha256"), r.get("class")
            require(isinstance(rid, str) and bool(rid) and rid not in page, "duplicate/invalid page ID")
            require(isinstance(sha, str) and HEX.fullmatch(sha), f"invalid page hash {rid}")
            require(isinstance(label, str) and bool(label.strip()), f"missing page class {rid}")
            reference, body = r.get("reference"), r.get("text")
            require(isinstance(reference, str) and isinstance(body, str), f"missing text/gold {rid}")
            evidence = r.get("completion_evidence")
            require(evidence is None or isinstance(evidence, str), f"invalid evidence {rid}")
            evidence_counts[evidence] += 1
            owned = paddle.check_terminal(r, s["max_tokens"])
            if owned or s["backend"].strip().lower().startswith("crispembed") or evidence == paddle.HEURISTIC:
                require(owned and evidence == "verified_eos", f"unverified native EOS {rid}")
                native_tokens += r["completion_tokens"]
            require("error" in r and r["error"] is None and r.get("truncated") is False
                    and r.get("finish_reason") == "stop" and r.get("prompt_applied") is not False,
                    f"failed, truncated or unknown finish {rid}")
            require(type(r.get("allow_empty")) is bool and type(r.get("empty")) is bool
                    and r["empty"] == (not body.strip()), f"inconsistent empty status {rid}")
            require(not r["empty"] or (r["allow_empty"] and not reference.strip()),
                    f"unexpected blank result {rid}")
            # Exact Unicode text, including historical long-s; no normalization
            # that could conceal character losses. Empty gold permits zero edits.
            denom = max(1, len(reference))
            limit = math.floor(max_cer * denom + 1e-12)
            errors = bounded_distance(reference, body, limit)
            require(errors <= limit, f"CER exceeds {max_cer:.6f}: {rid} ({label})")
            page[rid] = (sha, label, reference, r["allow_empty"], errors / denom)
    require(len(page) == s["requests"], "record count differs from requested pages")
    if evidence_counts["verified_eos"]:
        require(evidence_counts == {"verified_eos": len(page)}
                and s.get("completion_evidence_counts") == dict(evidence_counts)
                and s.get("generated_tokens") == native_tokens, "inconsistent EOS coverage")
    require("paddle_gate_error" not in s, "failed Paddle measurement gate")
    paddle.validate_run(s, evidence_counts["verified_eos"])
    q = s.get("quality") or {}
    require(q.get("reference_count") == len(page) == q.get("matched_reference_count"),
            "missing gold coverage in summary")
    require(any(p[2].strip() for p in page.values()), "all references blank")
    rate = len(page) / elapsed
    require(math.isclose(number(s.get("good_rows_per_s"), "reported rate", positive=True),
                         rate, rel_tol=1e-6), "inconsistent page rate")
    return s, page, rate


def compare(base, candidate, max_regression):
    s1, p1, _ = base
    s2, p2, _ = candidate
    require(all(s1[k] == s2[k] for k in IDENTITY) and
            s1.get("model_file_sha256") == s2.get("model_file_sha256"), "run identity mismatch")
    require(all(s1.get(k) == s2.get(k) for k in ("paddle_batch_slots", "require_shared", "require_gpu",
                                                   "completion_evidence_counts"))
            and all(s1.get("paddle_batch", {}).get("measured", {}).get(k) ==
                    s2.get("paddle_batch", {}).get("measured", {}).get(k)
                    for k in ("backend", "device_description")), "terminal or device mismatch")
    require(p1.keys() == p2.keys(), "selected page IDs differ")
    for rid in p1:
        require(p1[rid][:4] == p2[rid][:4], f"input/gold/class mismatch {rid}")
        require(p2[rid][4] <= p1[rid][4] + max_regression + 1e-12,
                f"page CER regression {rid}")


def select(baseline, paths, *, max_cer=.03, max_regression=.005, min_repeats=3,
           max_vram_mib=None):
    require(0 <= max_cer <= .03, "maximum CER must respect the 3% ceiling")
    require(0 <= max_regression <= max_cer, "invalid regression ceiling")
    require(type(min_repeats) is int and min_repeats >= 2, "at least two repetitions required")
    if max_vram_mib is not None:
        number(max_vram_mib, "VRAM bound", positive=True)
    base = load_run(baseline, max_cer, max_vram_mib)
    seen, groups, rejected, invalid_profiles = {baseline.resolve()}, defaultdict(list), [], set()
    unknown_failure = False
    for path in paths:
        resolved = path.resolve()
        require(resolved not in seen, f"duplicate run directory {path}")
        seen.add(resolved)
        profile = None
        try:
            # Identify the intended group before validation so a failing repeat
            # invalidates the entire profile; never cherry-pick survivors.
            raw = json.loads((path / "summary.json").read_text(encoding="utf-8"))
            profile = raw.get("profile")
            require(isinstance(profile, str) and profile.strip(), "missing profile")
            run = load_run(path, max_cer, max_vram_mib)
            compare(base, run, max_regression)
            groups[profile].append(run)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            if isinstance(profile, str):
                invalid_profiles.add(profile)
            else:
                unknown_failure = True
            rejected.append({"run": str(path), "profile": profile if isinstance(profile, str) else None,
                             "reason": str(exc)})
    eligible = []
    for profile, runs in groups.items():
        if unknown_failure or profile in invalid_profiles:
            rejected.append({"profile": profile, "reason": "failed repeat or unidentifiable failed artifact"})
            continue
        if len(runs) < min_repeats:
            rejected.append({"profile": profile, "reason": "insufficient repeats"})
            continue
        if any(tuple(r[0][k] for k in PROFILE) != tuple(runs[0][0][k] for k in PROFILE) for r in runs):
            rejected.append({"profile": profile, "reason": "runtime configuration differs between repeats"})
            continue
        rates = [r[2] for r in runs]
        eligible.append({"profile": profile, "repeats": len(rates),
                         "settings": {k: runs[0][0][k] for k in PROFILE},
                         "median_valid_pages_per_s": statistics.median(rates),
                         "min_valid_pages_per_s": min(rates), "max_valid_pages_per_s": max(rates),
                         "worst_page_cer": max(p[4] for r in runs for p in r[1].values())})
    eligible.sort(key=lambda e: (-e["median_valid_pages_per_s"], -e["min_valid_pages_per_s"], e["profile"]))
    return {"schema_version": 1, "scope": "development-text-quality-only-not-production-qualification",
            "baseline_valid_pages_per_s": base[2], "selected_profile": eligible[0]["profile"] if eligible else None,
            "eligible": eligible, "rejected": rejected,
            "limits": {"max_cer": max_cer, "max_page_cer_regression": max_regression,
                       "min_repeats": min_repeats, "max_vram_mib": max_vram_mib}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("baseline", type=Path)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--max-cer", type=float, default=.03)
    ap.add_argument("--max-regression", type=float, default=.005)
    ap.add_argument("--min-repeats", type=int, default=3)
    ap.add_argument("--max-vram-mib", type=float)
    args = ap.parse_args(argv)
    try:
        result = select(args.baseline, args.runs, max_cer=args.max_cer,
                        max_regression=args.max_regression, min_repeats=args.min_repeats,
                        max_vram_mib=args.max_vram_mib)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        ap.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["selected_profile"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
