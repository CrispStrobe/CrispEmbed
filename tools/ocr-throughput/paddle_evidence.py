"""Recheck the native server's Paddle terminal receipts at every consumer."""
from __future__ import annotations

PROVENANCE = "crispembed_paddle_terminal"
HEURISTIC = "crispembed_step_cap_heuristic"
EOS = 2  # src/qwen2vl_ocr.cpp paddle_supported() requires this exact profile.
RESULTS = {"eos": "verified_eos", "limit": "paddle_limit", "repeat": "paddle_repeat"}
FIELDS = ("finish_reason_provenance", "status", "eos_verified", "terminal_token", "token_ids")


def check_terminal(row, max_tokens):
    """Return whether this row has a well-formed native Paddle receipt.

    A row with no Paddle claim may be historical, external, pipeline or an error.
    Any partial or contradictory Paddle claim is invalid, even from a run whose
    caller-supplied backend label does not start with 'crispembed'.
    """
    provenance = row.get("finish_reason_provenance")
    evidence = row.get("completion_evidence")
    if provenance != PROVENANCE:
        if (provenance not in (None, HEURISTIC) or evidence in RESULTS.values()
                or any(row.get(k) is not None for k in ("terminal_token", "status", "token_ids"))
                or row.get("eos_verified") is not None and row["eos_verified"] is not False
                or provenance == HEURISTIC and evidence != HEURISTIC):
            raise ValueError("unexpected terminal evidence")
        return False

    ids, count = row.get("token_ids"), row.get("completion_tokens")
    status, terminal = row.get("status"), row.get("terminal_token")
    eos = status == "eos"
    if (row.get("error") is not None or not isinstance(status, str) or status not in RESULTS
            or evidence != RESULTS[status] or row.get("eos_verified") is not eos
            or row.get("finish_reason") != ("stop" if eos else "length")
            or row.get("truncated") is not (not eos)
            or type(terminal) is not int or terminal != (EOS if eos else -1)
            or type(count) is not int or type(max_tokens) is not int or not 1 <= count <= min(max_tokens, 8192)
            or not isinstance(ids, list) or len(ids) != count
            or any(type(token) is not int or not 0 <= token <= 2147483647 for token in ids)
            or EOS in ids[:-1] or (ids[-1] == EOS) != eos):
        raise ValueError("inconsistent Paddle terminal evidence")
    return True


def capture(extra, row, max_tokens):
    """Derive evidence from the wire response, never trust a supplied label."""
    for field in FIELDS:
        row[field] = extra.get(field)
    if row["finish_reason_provenance"] == PROVENANCE:
        if (extra.get("finish_reason") != row["finish_reason"]
                or type(extra.get("completion_tokens")) is not int
                or extra["completion_tokens"] != row["completion_tokens"]):
            raise ValueError("inconsistent native and chat completion metadata")
        status = row["status"]
        if not isinstance(status, str):
            raise ValueError("missing Paddle terminal status")
        row["completion_evidence"] = RESULTS.get(status)
    check_terminal(row, max_tokens)


def check_health(state, slots):
    """Reject missing telemetry instead of substituting zero counters."""
    if (not isinstance(state, dict) or state.get("available") is not True
            or type(slots) is not int or not 1 <= slots <= 16
            or type(state.get("slots")) is not int or state["slots"] != slots
            or not isinstance(state.get("backend"), str) or not state["backend"].strip()
            or any(type(state.get(k)) is not int or state[k] < 0 for k in
                   ("decode_steps", "shared_steps", "gpu_projection_steps", "decoded_tokens",
                    "peak_width", "peak_prefill_width", "cancelled_requests", "rejected_requests"))
            or not state["gpu_projection_steps"] <= state["shared_steps"] <= state["decode_steps"]
            or max(state["peak_width"], state["peak_prefill_width"]) > slots):
        raise ValueError("invalid or unavailable Paddle health telemetry")


# Same 11 counters as crispembed_paddle_placement_v1. The standalone
# benchmark container has no dependency on the repository's test validators.
PHASES = {"vision": ("projection", "attention"), "prefill": ("projection", "attention", "kv"),
          "decode": ("projection", "attention", "kv")}
SOFTWARE = ("llvmpipe", "lavapipe", "swiftshader", "softpipe", "swrast", "software rasterizer",
            "microsoft basic render driver")


def gpu_snapshot(state):
    device = state.get("device_description")
    if (not isinstance(device, str) or device.strip().lower() in ("", "cpu", "unknown")
            or state["backend"].strip().lower() in ("cpu", "unknown")
            or any(name in device.lower() for name in SOFTWARE)):
        raise ValueError("missing Paddle GPU hardware identity or software renderer")
    counts = state.get("placement")
    if not isinstance(counts, dict):
        raise ValueError("missing Paddle GPU placement counters")
    for phase, kinds in PHASES.items():
        total = counts.get(f"shared_{phase}_steps")
        if type(total) is not int or total < 0:
            raise ValueError(f"invalid shared {phase} counter")
        for kind in kinds:
            value = counts.get(f"gpu_{phase}_{kind}_steps")
            if type(value) is not int or not 0 <= value <= total:
                raise ValueError(f"invalid {phase} {kind} counter")
    if (counts["shared_decode_steps"] != state["shared_steps"]
            or counts["gpu_decode_projection_steps"] != state["gpu_projection_steps"]
            or counts["shared_vision_steps"] < counts["shared_prefill_steps"]
            or (counts["shared_prefill_steps"] > 0) != (state["peak_prefill_width"] >= 2)):
        raise ValueError("inconsistent Paddle GPU placement totals")
    return counts


def gpu_delta(before, after):
    """Only newly observed packed groups on the same hardware can qualify."""
    start, end = gpu_snapshot(before), gpu_snapshot(after)
    if before["device_description"] != after["device_description"]:
        raise ValueError("Paddle GPU device changed during measurement")
    delta = {}
    for phase, kinds in PHASES.items():
        key = f"shared_{phase}_steps"
        total = delta[key] = end[key] - start[key]
        if total <= 0:
            raise ValueError(f"no newly measured shared {phase} groups")
        for kind in kinds:
            key = f"gpu_{phase}_{kind}_steps"
            delta[key] = end[key] - start[key]
            if delta[key] != total:
                raise ValueError(f"incomplete shared GPU {phase} {kind} placement")
    if delta["shared_vision_steps"] < delta["shared_prefill_steps"]:
        raise ValueError("inconsistent measured packed groups")
    return delta


def placement(before, after, slots, *, require_gpu=False):
    """Use only the counter delta during this exclusive benchmark, excluding warmup."""
    check_health(before, slots)
    check_health(after, slots)
    delta = {key: after[key] - before[key] for key in
             ("decode_steps", "shared_steps", "gpu_projection_steps", "decoded_tokens",
              "cancelled_requests", "rejected_requests")}
    minimum_decode = delta["decode_steps"] + delta["shared_steps"]
    maximum_decode = delta["decode_steps"] + delta["shared_steps"] * (slots - 1)
    if (before["backend"] != after["backend"]
            or not 0 <= delta["gpu_projection_steps"] <= delta["shared_steps"] <= delta["decode_steps"]
            or any(v < 0 for v in delta.values())
            or not minimum_decode <= delta["decoded_tokens"] <= maximum_decode
            or delta["shared_steps"] and after["peak_width"] < 2):
        raise ValueError("inconsistent Paddle health counters")
    if require_gpu:
        delta["placement"] = gpu_delta(before, after)
        delta["device_description"] = after["device_description"]
    return dict(delta, slots=slots, backend=after["backend"])


def validate_run(summary, verified):
    """Check optional exclusive server counters and verified response coverage."""
    slots = summary.get("paddle_batch_slots")
    if slots is None:
        if summary.get("require_shared") or summary.get("require_gpu") or "paddle_batch" in summary:
            raise ValueError("missing Paddle batch configuration")
        return
    if any(type(summary.get(k)) is not bool for k in ("require_shared", "require_gpu")):
        raise ValueError("invalid Paddle gate settings")
    receipt = summary.get("paddle_batch")
    if not isinstance(receipt, dict):
        raise ValueError("missing Paddle batch receipt")
    delta = placement(receipt.get("before"), receipt.get("after"), slots, require_gpu=summary["require_gpu"])
    if delta != receipt.get("measured"):
        raise ValueError("Paddle measurement mismatch")
    if summary.get("require_shared") or summary.get("require_gpu"):
        if not delta["shared_steps"]:
            raise ValueError("no shared decoder steps observed")
    if summary["good"] != summary["requests"] or verified != summary["requests"]:
        raise ValueError("incomplete or unverified Paddle responses")
    # The first token of each request is sampled in prefill, outside decode_steps.
    if (delta["cancelled_requests"] or delta["rejected_requests"]
            or delta["decoded_tokens"] + verified != summary.get("generated_tokens")):
        raise ValueError("Paddle server counters disagree with exclusive client receipts")
