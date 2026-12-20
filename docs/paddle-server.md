# Continuous PaddleOCR-VL recognition over HTTP

Use the [native batch engine](paddleocr-vl.md#continuous-batching) to serve
overlapping image requests with one loaded recognizer. An explicit opt-in
selects it for the server's `--ocr` model. Start with a local, profile-marked
PaddleOCR-VL GGUF and an image directory you want the server to read.

```sh
CRISPEMBED_PADDLE_BATCH=1 CRISPEMBED_SERVER_PADDLE_BATCH=1 \
CRISPEMBED_SERVER_PADDLE_SLOTS=4 CRISPEMBED_SERVER_OPENAI_CHAT=1 \
CRISPEMBED_PADDLE_ADMISSION=1 CRISPEMBED_SERVER_MAX_INFLIGHT=8 \
  build/crispembed-server --offline --host 127.0.0.1 --port 8080 \
    --ocr paddle.gguf --image-root ./pages --ocr-max-tokens 2048
```

The worker starts with four active slots by default and supports 1–16.
Initialization fails if the native gate is off, the profile is incompatible
or the slot count is invalid. The scalar model remains the default with
`CRISPEMBED_SERVER_PADDLE_BATCH` unset. Server-side file routes can read
paths under the configured image root. Keep the listener local and use
only trusted clients.

## Sending work

- `POST /ocr/model` and its alias `/math/ocr` accept a server-side `image`,
  optional `prompt` and `max_tokens`. Read the text from `latex`, with
  `confidence` and `token_confidences` next to it. Accepts an optional
  `"priority"` of `"bulk"` (default) or `"interactive"`; see
  [priority classes](ocr-throughput-admission.md#priority-classes).
- `POST /v1/chat/completions` requires `CRISPEMBED_SERVER_OPENAI_CHAT=1`.
  Send one image as a base64 data URL and the task as text in the last
  user message. See the [example request](../README.md#quick-start).
  Remote and file URLs remain unsupported. Use greedy sampling with
  temperature zero. An optional top-level `"priority"` selects the same
  scheduling classes; any other shape returns HTTP 400.
- `POST /ocr/document` continues to prefer the existing orchestrator when
  configured. Its single-model fallback uses this worker and refuses a
  capped, failed or loop-stopped page. It processes one page at a time
  within each HTTP request and renders recognized text as a page-sized
  region. Use the [native document parser](paddle-document.md) for
  PP-DocLayoutV4 regions, tables and reading order.

The instruction defaults to `OCR:`. Startup options `--ocr-prompt` and
`--ocr-max-tokens` supply defaults for requests without overrides. Prompt
limits are 4,096 bytes with no embedded NUL. The generation cap is 1–8,192
new tokens per image, default 2,048. Native context limits can shorten it.
The server converts each input to RGB and checks the native image bounds
of 32,768 per side and 64 million pixels.

Each HTTP request owns its prompt, cap and terminal result. One driver
thread advances the [native FIFO](../src/paddle_batch.h). Submissions and
disconnect checks can continue during a graph step. A disconnected peer
cancels its own unfinished handle. Work already executing can finish the
current graph before the lane is reused. A fatal driver error marks the
worker unavailable and wakes pending HTTP callers.

## Interpreting responses

The `crispembed` object on successful chat and single-image responses
carries `finish_reason_provenance="crispembed_paddle_terminal"`,
`completion_tokens` and all sampled `token_ids`. Count EOS in this total.
Prompt-token usage stays unknown and is returned as zero. The server
checks the terminal status against the sampled IDs before replying.

| Native status | Chat finish reason | `terminal_token` | `eos_verified` | Interpretation |
|---|---|---:|---|---|
| `eos` | `stop` | 2 | true | Sampled EOS, including at the cap |
| `limit` | `length` | -1 | false | Partial output, token or context cap |
| `repeat` | `length` | -1 | false | Partial output, repetition guard |

Partial text can end mid-character. The response replaces incomplete UTF-8
with U+FFFD and retains the original sampled IDs. Recognition errors and
cancelled requests never return partial results as successes. The scalar
chat route reports `crispembed_step_cap_heuristic` with `eos_verified=false`.
A verified stop alone cannot establish transcription quality.

`paddle_batch` in `/health` includes the `schedule` snapshot: configured
`interactive_weight`, separate queued and cumulative admitted counts per class,
and `contention_admissions`. Its `memory` object reports the batch memory
feedback settings and counters (`reserve_bytes`, `recover_bytes`,
`recover_samples`, `constrained`, `backoffs`, `rejections`). Both are policy
snapshots, not a device memory or fairness measurement.

## Limits and measurements

The native waiting queue holds at most twice the slot count and 256 MiB of
RGB input. Optional [active budgets](ocr-throughput-admission.md) apply
separately. A request over an individual active budget receives HTTP 413.
A request the queue cannot accept receives HTTP 429. Use the existing
`CRISPEMBED_SERVER_MAX_INFLIGHT` to bound concurrent handlers as well,
including the time spent decoding image files before native admission.

`GET /capabilities` reports `modules.paddle_batch` when configured.
`GET /health` includes the backend, availability, slot count and lifetime
counters in `paddle_batch`. The usual Prometheus running gauge counts
model locks. Use the native counters for actual graph sharing.

- `device_description` identifies the device reported by the backend.
  `placement` records actual graph assignments. Each shared vision,
  prefill or decoder invocation increments the corresponding
  `shared_<phase>_steps` once. The parallel `gpu_<phase>_<operation>_steps`
  counters cover projections and attention, plus KV writes for prefill
  and decode. They advance only when all operations in that class ran on
  the selected hardware GPU. Known software renderers are excluded.
- `shared_steps` and `gpu_projection_steps` preserve the decoder totals.
  Compare before and after snapshots on an otherwise idle worker.
  These counters exclude single-sequence work, preprocessing, sampling
  and host transfers.
- `decoded_tokens` counts the lanes in decoder turns. The first sampled
  token of each sequence comes from prefill and is excluded here.
- `peak_prefill_width` and `peak_width` record separate maxima for prefill
  and decode. Neither measures throughput.
- `cancelled_requests` counts won cancellation races and `rejected_requests`
  counts active-budget or submission refusals. The optional `admission`
  object includes live workload reservations and cumulative outcomes.

Use the [benchmark](../tools/ocr-throughput/README.md#native-paddle-batch-evidence)
for interval counters and fixed-manifest comparisons.

## Reproduction

```sh
cmake --build build --target crispembed-server test-paddle-sequence test-server-load-control
build/test-server-load-control
python3 tests/test_server_paddle.py build/crispembed-server build/test-paddle-sequence
python3 tests/test_server_paddle_live.py build/crispembed-server paddle.gguf --threads 3
```

The first two checks run offline with no downloaded model. They cover
driver wakeups, failure and cancellation, concurrent prompt and cap
isolation, disconnect during decoding, slot reuse, the repetition guard,
admission refusal and recovery, document errors and startup gates. The
last check needs Python 3.11+ and the pinned F16 recognizer. Add
`--require-gpu` on a GPU build to require hardware placement for all
measured operation classes in every shared group. The live test starts
one formula request and queues two matching text images during its prefill.
The text requests must share vision and prefill, then decode alongside
the formula request. Missing or partial placement evidence fails the
[shared validation checks](../tools/paddle_batch_validate.py).

In the [three-thread CPU run](../tests/results/paddleocr-vl/1.8/http-cpu.json),
all three chat responses matched the [frozen upstream output](../tests/results/paddleocr-vl/1.8/hosted-parity.json)
exactly. The formula yielded 23 token IDs and each text request yielded 17.
All three sampled EOS on the last permitted token. The text pair shared one
vision pass and one prefill. The decoder shared 16 of 22 turns and reached
three simultaneous sequences. The final snapshot showed no active or queued
requests and zero GPU operations. These two fixtures establish HTTP parity
for these inputs only. Hardware GPU placement, sustained throughput and
page-level quality remain unmeasured.
