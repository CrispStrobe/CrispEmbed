# Native OCR throughput admission foundation

This weight-free C++17 component implements the **bounded admission and
adaptive-concurrency policy** portion of CE-TH07 in
[OCR-THROUGHPUT-PLAN.md](../OCR-THROUGHPUT-PLAN.md). It is an additive internal
foundation, **not** a new OCR model, inference queue, server setting, real device
memory monitor, shared GPU graph or claim of improved recognition throughput.
It is not wired into the production server, scalar ABI or desktop consumer yet;
existing OCR behavior is unchanged.

## Contract

`src/core/ocr_throughput_admission.h` exposes `core_ocr_admission::controller`.
The caller creates one controller per device/model/backend/profile and owns the
actual staging, execution, timeout/cancellation and durable result handling. An
explicit configuration supplies hard page, decoded-pixel, token and retained
byte limits plus a smaller initial page window. Reservations are atomic across
all four dimensions: even concurrent callers cannot cross any hard cap. Costs
must include the maximum expected concurrently retained allocations, including
resizing, decode token allowance and queued image/crop bytes where applicable.
Zero pages, pixels or retained bytes are rejected; zero token cost is valid only
for a known tokenless stage. Single work larger than the hard cap is rejected,
not retried endlessly; callers can explicitly split/schedule a smaller unit
without silently resizing input. Window/budget pressure returns a distinct
retry-later reason. There is deliberately **no queue** inside this component.

```cpp
using namespace core_ocr_admission;
controller admission({ { 16, 32000000, 64000, 256000000 }, 2, 1, 8, 3, 3, 0.05 });
auto job = admission.try_admit({ 1, 3000000, 2048, 9000000 });
if (job.reservation) {
    // Execute, validate and persist this one page before accepting it.
    // If cancelled, truncated, failed, or rejected by the quality gate, report
    // that outcome instead. Never classify receipt of an HTTP response as valid.
    job.reservation->finish(outcome::valid);
}
// Caller supplies its measured wall interval and sustained eligible-work demand.
// This example intentionally does not manufacture an interval or a speed score.
```

The returned lease is move-only, retains its controller state lifetime and
releases all budgets exactly once. Abandoned/moved-over leases are cancellations.
The controller is thread-safe; a given lease is owned by a single caller. A
lease is all-or-nothing for completeness; reserve **one page per lease** in a
worker that may complete some but not all pages. The supplied token/byte/pixel
costs are admission estimates, not measured VRAM. A production integration must
bound actual allocations, not rely on an estimate alone. It must not release a
reservation until the corresponding buffers/slots have actually been released.

## Feedback and metrics

`observe_epoch(seconds, sustained_demand)` consumes per-window valid page
completions and real elapsed wall time, never summed per-request latencies or
submitted requests. Call only at stable measurement boundaries; `false` marks
idle, input-starved, tail or otherwise non-comparable intervals. A configurable
minimum valid-page count and consecutive clean intervals are required before a
one-page probe. A trial is retained only when measured valid throughput gains
the configured fraction relative to the prior stable baseline; otherwise the
previous window is restored and a cooldown holds it. Any failed, truncated,
cancelled or quality-rejected page invalidates a trial. An inconclusive trial
also returns to its prior setting. `signal_pressure()` or an explicit
`resource_pressure` completion immediately halves the page window (bounded by
its minimum), resets the measurement, and holds a cooldown. Existing work is
not evicted; admission waits while it drains. Late completions from a previous
window or pre-pressure generation count in lifetime telemetry, not toward a
new window's sample. A hard-resource-cap rejection is not automatically OOM; a
caller must distinguish resource failure from expected occupancy or bad input.

`metrics` exposes admitted/rejected requests, reserved capacities, window,
probe/cooldown state, valid, failed, cancelled, truncated, quality-rejected and
resource-pressure pages, pressure events and stale completion pages. Lifetime
counts saturate rather than wrap. If the caller never calls `observe_epoch`, the
initial page window remains fixed except for explicit pressure backoff.

This simple policy is intentionally conservative and does not infer demand,
quality, VRAM or the availability of shared graph batching. A later opt-in
worker must establish real pipeline/backpressure semantics, record stable
profile identity and physical GPU allocation telemetry, compare fixed and
adaptive modes on the same held-out quality corpus/device, and connect native
worker cancellation with model/queue slot release. It may reuse this primitive
without changing the historical serialized HTTP path or claiming multi-sequence
GPU inference from multiple queued requests.

## Evidence

`tests/test_ocr_throughput_admission.cpp` includes 52 deterministic/host-only
controls: all budget dimensions and independent window, unsigned maximal
arithmetic, thread safety, RAII lease lifetime/moves/duplicate finish, every
outcome, sample rejection, stale completion handling, measured trial
improvement/reversion, cooldown and pressure/drain semantics. Run without model,
GGML, GPU or paid jobs:

```sh
c++ -std=c++17 -Wall -Wextra -Werror -pedantic -pthread -Isrc \
    tests/test_ocr_throughput_admission.cpp -o /tmp/test-ocr-admission
/tmp/test-ocr-admission
```

The dedicated GitHub Actions host-only controls exercise this translation unit.
Local strict C++17 compilation and all 52 controls passed; no model/quality,
physical memory or throughput experiment was run. Full CE-TH07 qualification
and core scheduler integration remain open.
