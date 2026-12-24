# Native OCR admission and PaddleOCR-VL scheduling

[CE-TH07](../OCR-THROUGHPUT-PLAN.md) adds an optional budget for active
requests in the [PaddleOCR-VL batch engine](../src/paddle_batch.h). The same
limits apply when the document parser or server uses that engine. The scalar
API and the default scheduling policy are unchanged.

## Configure an engine

Set the following before initializing a batch. Keep one resident engine per
device to apply one budget to all its work. Budgets are independent across
engines even if they use the same physical device.

```sh
export CRISPEMBED_PADDLE_BATCH=1
export CRISPEMBED_PADDLE_ADMISSION=1
```

With admission enabled, each engine reads the following optional limits once.
An empty value uses the default. A malformed, overflowing or zero limit fails
initialization. Supply positive decimal integers.

| Variable | Default | Active reservation per request |
|---|---:|---|
| `CRISPEMBED_PADDLE_ACTIVE_PIXELS` | 64,000,000 | Original width × height |
| `CRISPEMBED_PADDLE_ACTIVE_BYTES` | 268,435,456 | Original pixels × input channels |
| `CRISPEMBED_PADDLE_ACTIVE_TOKENS` | 16,384 | Requested maximum new tokens |

The engine also limits active requests to the configured slot count (1–16).
For example, four slots and a 4,096-token limit can run two 2,048-token
requests at once. A third waits even when a slot is free. When only one
priority class waits, the batch driver admits its oldest request first. If that
request fits alone but would exceed a limit alongside the current occupants, it
stays at the front while those occupants advance. The scheduler never reduces
image resolution or token caps to make a request fit.

## Priority classes

`crispembed_paddle_submit` queues bulk work (priority 0). The additive
`crispembed_paddle_submit_priority` call takes `CRISPEMBED_PADDLE_BULK` or
`CRISPEMBED_PADDLE_INTERACTIVE` (1) and rejects any other value. Order inside
each class is FIFO. When both classes have waiting requests, smooth weighted
round-robin chooses one class per admission: the interactive class receives
`CRISPEMBED_PADDLE_INTERACTIVE_WEIGHT` admissions for every one bulk admission
(default 3:1, range 1–64, read once when the batch initializes). Setting it to
1 alternates classes. Ties prefer interactive. The pattern advances only on an
actual admission; a class head blocked by an active budget keeps its turn
instead of being bypassed, and stays at the front until capacity frees. With
only one class waiting, ordering and behaviour match the plain FIFO path.

The classes select order, not compute cost: an admitted interactive request
still reserves its full pixel, byte and token cost, and the weighted share is
counted in admissions rather than pages, tokens or seconds. The queue limit
(2 × slots waiting requests and 256 MiB input bytes) is shared by both classes.
The server exposes the same choice through an optional `"priority"` request
field; see [the HTTP driver](paddle-server.md).

A single request exceeding any active limit returns `NULL` from either submit
call before copying pixels. It cannot block the queue.
The [document parser](paddle-document.md) records such a region as an error
and preserves the remaining results. The separate waiting queue still allows
up to twice the slot count and 256 MiB of input bytes, so all crops in a
staging wave can be submitted before decoding starts. Waiting and active
costs are additive. A cancelled waiter is reclaimed by the next submit or
driver turn. Once admitted, a request reserves its full cost through prefill
and decoding until its KV cache is released, including cancellation or failure.
Caller-owned output handles may outlive these reservations.

These are workload limits. Input bytes exclude weights, preprocessing,
prompt and image tokens, KV caches, graph buffers and output storage.
The snapshot cannot establish a RAM or VRAM limit. Size the slot count for
the device and measure peak memory separately.

## Read the snapshot

`crispembed_paddle_batch_admission(batch)` returns a thread-safe copy with
all fields zero when disabled. It exposes the configured limits and the
separate active and queued request, pixel, input-byte and token totals.
The lifetime counters track the following events.

- `admitted_requests` counts reservations made at the start of active work.
- `deferred_turns` counts turns blocked by an aggregate budget. An occupied
  slot by itself does not increment it. One request may cause multiple deferrals.
- `oversized_requests` counts otherwise well-formed submissions rejected by
  a single-request limit at the native API. Checks made before calling that
  API, such as a server rejecting an oversized image, have separate counters.
- `eos`, `truncated`, `cancelled` and `failed` count retired reservations.
  Truncation includes the repetition guard. A queued cancellation before
  admission never consumes a reservation. EOS proves the decoder sampled a
  terminal token. It supplies no accuracy or page-completeness judgment.

`crispembed_paddle_batch_schedule_v1(batch)` reports the separate priority
queues and class counters: waiting bulk and interactive counts, the configured
interactive weight, cumulative admissions per class, and how many admissions
were made while both classes had waiting work. The older admission snapshot
keeps its totals across both classes. Neither snapshot measures device memory,
latency or quality.

## Quality-aware controller

The [C++17 controller](../src/core/ocr_throughput_admission.h) implements
atomic reservations across four resource dimensions. It has no internal
queue. The caller chooses the unit of work and owns execution, cancellation,
quality checks and persistence. A move-only lease releases its budget once.
An abandoned lease counts as cancelled. For a page worker, reserve one page
per lease so mixed outcomes remain distinct. The batch engine uses one
reservation per crop, reports EOS as `outcome::unverified` and keeps the
window fixed. It cannot judge a whole page from a crop.

For a separate worker with externally validated pages, `try_admit` returns
a reservation or a rejection reason. Invalid or oversized costs require an
input or policy change. Hard-budget and window contention can clear as work
finishes. Supply the actual completion outcome when releasing each lease.
Only `outcome::valid` contributes to accepted throughput.

`observe_epoch(seconds, sustained_demand)` consumes accepted completions
and a real elapsed wall interval. Mark idle, tail or input-starved intervals
as unsustained. After enough clean intervals the controller probes an increase
of one page. It keeps the increase only if valid throughput improves by the
configured fraction. Unverified, failed, truncated, cancelled, quality-rejected
or insufficient results revert the trial and start a cooldown.
`signal_pressure()` or a `resource_pressure` completion immediately halves
the window down to its minimum. Existing work drains. Older completions
remain in lifetime counters and are excluded from the new window's rate.
Ordinary queue contention alone does not signal resource exhaustion.

## Caller-supplied device memory feedback

Optional controller configuration `memory_reserve_bytes`,
`memory_recover_bytes` and `memory_recover_samples` adds a hysteresis gate on
device free memory. A zero reserve disables it. When enabled, recovery must be
strictly above the reserve and the sample count at least one. The controller
never samples a device itself: the caller passes measured free bytes to
`observe_memory(available_bytes)`.

A sample below the reserve raises `memory_constrained`, performs one backoff
and rejection accounting starts refusing new admissions with
`rejection::memory_pressure`; leases admitted before the sample still finish
and release normally. Repeated low samples do not halve the window again.
Samples between the reserve and recover thresholds keep the constraint;
recovery needs `memory_recover_samples` consecutive samples at or above the
recover threshold, and a lower sample resets the streak. While constrained,
`observe_epoch` returns `held` and does not grow the window. The snapshot
reports `memory_constrained`, `memory_backoffs` and `memory_rejections`.
This is deterministic policy only; wiring a real RAM/VRAM sampler into the
native batch scheduler and measuring real loads remain open.

The native [continuous batch](paddleocr-vl.md#continuous-batching) wires the
hook: with `CRISPEMBED_PADDLE_ADMISSION=1`, the three environment settings
select the reserve, recover threshold and recovery samples when a batch
initializes. Callers report measured free device bytes through
`crispembed_paddle_batch_observe_memory`, and
`crispembed_paddle_batch_memory_v1` returns the configured thresholds plus
`constrained`, `backoffs` and `rejections`. While constrained, a turn admits
no queued work but already active requests finish; `deferred_turns` counts the
memory rejections at step time. Rust and Dart batch bindings expose the memory
configuration and device-query calls.
`crispembed_paddle_batch_sample_device_memory` (and
`crispembed_paddle_batch_device_memory`) query the selected backend device via
`ggml_backend_dev_memory`; with `CRISPEMBED_PADDLE_MEMORY_SAMPLE_DEVICE=1` the
driver feeds that free value before each step's admissions. The CPU backend
reports total system pages as free by ggml convention, so only GPU backends
report a device budget; a GPU load curve, a server-side sampler cadence and
real-device measurements remain open.

## Evidence and remaining checks

The host-only controls check all resource dimensions, concurrency, overflow,
lease lifetime, outcomes, probing, stale samples, cooldown, pressure and
caller-supplied memory feedback hysteresis.

```sh
c++ -std=c++17 -Wall -Wextra -Werror -pedantic -pthread -Isrc \
    tests/test_ocr_throughput_admission.cpp -o build/test-ocr-admission
build/test-ocr-admission
cmake --build build --target test-paddle-sequence
build/test-paddle-sequence
CRISPEMBED_KV_QUANT_QWEN2VL=f32 build/test-paddle-sequence
```

All 68 controller checks passed locally, including the deterministic memory
feedback reserve/recovery simulation. The generated GGUF controls passed
with F16 and F32 caches on CPU, including exact budget boundaries, FIFO
deferral, six staged crops, active and queued cancellation, mixed prefill
failure, result ownership, teardown and a cross-thread cancellation race.
Real-device memory measurements, a real RAM/VRAM sampler wired into the
runtime scheduler, quality-qualified adaptive feedback in the runtime and
representative throughput comparisons remain open.
