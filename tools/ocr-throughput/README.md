# Sustained OCR throughput (experimental, no model qualification)

Measure a **fixed manifest** against one already-running OCR backend or one
managed local CrispEmbed server, with constant concurrency, a bounded adaptive
client, or the optional pinned Apache-2.0 Saturate client. Python 3.11+ is enough
for fixed and adaptive; Saturate is an isolated benchmark dependency, never a
shipped runtime dependency. A concurrent HTTP client does **not** make a
single-context inference mutex continuous batching.

## Inputs and outputs

Prepare a JSONL manifest beside locally rendered PNG/JPEG pages or region
crops. Input count, IDs, SHA256, bytes, optional gold/reference and optional
class are fixed before requests. The harness verifies a supplied SHA256 (or
records the actual hash), rejects duplicate IDs, and loads only in-flight image
payloads in the HTTP driver.

```json
{"id":"book1:p0001","image":"pages/p0001.png","sha256":"<actual SHA256>","reference":"optional verified transcription","class":"historical"}
{"id":"book1:p0002","image":"pages/p0002.png","allow_empty":true,"reference":"","class":"blank"}
```

Omit `sha256` for a new exploratory manifest. Include it for a frozen protocol.
Image paths are relative to the manifest. Do **not** put sensitive documents in
a public bucket or send them to a remote endpoint without authorization. The
records contain the full OCR text and any supplied gold. This tool is intended
for authorized public or private workloads. Do not mix crop/page units:
a crop request is not a full-page OCR result. The pipeline route is same-host
file paths only; chat sends an encoded image.

Start the OCR server explicitly; the environment flag is already implemented
in CrispEmbed and enables the optional chat endpoint. Use a known, qualified
model/checkpoint and the actual model-specific OCR prompt:

```bash
CRISPEMBED_SERVER_OPENAI_CHAT=1 CRISPEMBED_SERVER_METRICS=1 \
  ./build/crispembed-server --host 127.0.0.1 --port 8080 --ocr /models/model.gguf
python tools/ocr-throughput/benchmark.py manifest.jsonl run-fixed \
  --mode fixed --concurrency 1 --max-concurrency 16 --unit page \
  --model model.gguf --model-revision VERIFIED_MODEL_REV --source-revision ENGINE_COMMIT \
  --backend crispembed-ggml-cuda --hardware RTX-PRO-6000 --profile baseline \
  --prompt 'OCR:' --max-tokens 2048
# Same inputs, warmup, prompt, cap, revision and hardware:
python tools/ocr-throughput/benchmark.py manifest.jsonl run-auto \
  --mode adaptive --concurrency 1 --max-concurrency 16 --unit page \
  --model model.gguf --model-revision VERIFIED_MODEL_REV --source-revision ENGINE_COMMIT \
  --backend crispembed-ggml-cuda --hardware RTX-PRO-6000 --profile baseline \
  --prompt 'OCR:' --max-tokens 2048
```

## Native Paddle batch evidence

Pass `--paddle-batch-slots 4` to benchmark a local Paddle recognition server.
For a managed process this sets `CRISPEMBED_SERVER_OPENAI_CHAT=1`,
`CRISPEMBED_PADDLE_BATCH=1`, `CRISPEMBED_SERVER_PADDLE_BATCH=1` and
`CRISPEMBED_SERVER_PADDLE_SLOTS=4` in the child. For an existing loopback
server set these beforehand. Slot count must be 1–16 and must match
`/health`. Keep the server exclusive to this run. Use the same slot setting
for serial and concurrent clients when comparing request windows.

```bash
python tools/ocr-throughput/benchmark.py manifest.jsonl run-paddle \
  --mode fixed --concurrency 4 --max-concurrency 4 --unit page \
  --model paddle-f16.gguf --model-revision "$MODEL_SHA" --source-revision "$SOURCE_REV" \
  --model-file /models/paddle-f16.gguf --model-sha256 "$MODEL_SHA" \
  --backend crispembed-cpu --hardware "$HARDWARE" --profile paddle-4 \
  --prompt 'OCR:' --max-tokens 2048 --warmup 1 --paddle-batch-slots 4 --require-shared \
  --server-command './build/crispembed-server --host 127.0.0.1 --port 8080 --offline --ocr /models/paddle-f16.gguf'
```

This mode requires every result to pass basic output checks and carry
consistent Paddle EOS evidence. It takes before/after health snapshots
around the measured interval, after warmup. It checks generated token
totals against the observed decoder delta plus one prefill sample per
request. Server cancellations or rejections invalidate the trial. A failed
post-run check sets `paddle_gate_error` and returns nonzero. Retain the
artifacts for diagnosis. `--require-shared` requires a measured shared
decode step.

The stricter `--require-gpu` gate requires at least one newly measured
shared group in **each** of vision, prefill and decode. Use compatible
input sizes and enough concurrent requests to exercise all phases.
Every shared group must place projections and attention on the GPU.
Prefill and decode must also place both KV writes on that GPU in every
layer. The gate checks a stable reported backend and device description,
rejects known software renderers and reconciles the counter deltas against
the older decoder totals. A projection-only receipt cannot qualify.
The measured interval excludes warmup. Peak widths in the raw snapshots
are process-wide. The receipt covers the monitored shared operations.
Host preprocessing, single-request graphs, transfers and sampling still
need separate measurement. Device names come from the trusted local
server and do not identify a unique physical board.

Exercise the managed CPU path with a generated tiny GGUF and no model
download. The same decoded text must fail at a one-token cap and pass at
a two-token cap where the last sampled ID is EOS. Optionally add
`--require-shared` to check scheduling overlap on the current host.

```bash
python tools/ocr-throughput/check_paddle_server.py build/crispembed-server build/test-paddle-sequence
```

## Other routes and measurements

For a local, full-page CrispEmbed orchestrator, start the existing server with
`--ocr-pipeline --ocr-engine ... --ocr-rec ... --image-root <manifest directory>`
as appropriate and add `--route pipeline` (without a prompt). This endpoint
does not expose decode token count or finish reason; the harness leaves those
unknown. Report pipeline class/structure quality separately. Do not compare
text-only recognition with two-stage layout+recognition as if equivalent.

For startup-inclusive timing, omit the separately started server and supply
`--server-command './build/crispembed-server --host 127.0.0.1 --port 8080 --ocr /models/model.gguf'`
with the same environment variables. Startup is measured from launch to
`/health/ready` and excluded from measured request throughput; prerendering and
model SHA verification are excluded even from startup-inclusive timing.
Optionally pass `--model-file /models/model.gguf --model-sha256 ACTUAL_SHA` to
enforce the checkpoint identity (the native pipeline may load several weights;
pin them all in your external run manifest). Use fresh output dirs for every run.
Use `--warmup N` explicitly and consistently; it repeats the first N inputs
outside the measured run, so disable result/vision caches for matched trials.

The harness emits `records.jsonl` (flushed per result) and a versioned
`summary.json` with actual decoded text, finish reason, errors, empty/capped
counts, prompt-rejection, token-count coverage, good pages/crops per wall
second, latency percentiles, and optional aggregate gold
CER/WER on successful reference-bearing rows. `good` excludes truncations,
disallowed empty results, explicit prompt rejection and HTTP failures; it is
**not** a quality-qualified page, and finish may be unknown. CER/WER does not
cover failures: retain counts and compare class-specific raw records against
gold. For chat, `completion_evidence` distinguishes the legacy
`crispembed_step_cap_heuristic`, external `server_reported` and native
`verified_eos`, `paddle_limit` and `paddle_repeat`. Pipeline and failed
records use `unavailable`. Only native terminal receipts with matching
chat and native counts and finish reasons, explicit status, verification
flag and the full sampled ID sequence ending in a single EOS (ID 2)
receive `verified_eos`. EOS can occur exactly at the configured cap.
Contradictory claims fail, including a bare verification flag. The
checks establish consistency of the supplied evidence and rely on a
trusted server. Reconcile retained IDs and counters separately from text
quality. All three client modes preserve these fields.

Adaptive mode measures requests as they complete, explores a larger in-flight
window only if good rows/s improves, drops the window on pressure, and limits
workers to `--max-concurrency`. It is a lightweight experimental scheduler,
without retries in fixed/adaptive (failures are counted), not equivalent to
Saturate's controller. Stage wall time includes request preparation, transport,
server work and result flush; summary quality scoring is outside that interval.
Optionally add `--gpu-device 0` (or an NVIDIA GPU UUID) for one-second
device-wide nvidia-smi samples, including startup; `gpu.jsonl` is separate and
the summary reports the observed peak VRAM / mean GPU utilization only if the
sampler succeeded. This is device usage, not isolated process VRAM or an
unsampled true peak. Run exclusive jobs and record the correct device mapping.
Capture DCGM/server metrics separately for engine queue, prefill/decode and
CPU I/O.

## Compare with Saturate and external engines

```sh
python3 -m venv .venv-throughput
. .venv-throughput/bin/activate
pip install -r tools/ocr-throughput/requirements-saturate.txt
# Same arguments as the fixed arm, new directory, chat endpoint only:
python tools/ocr-throughput/benchmark.py manifest.jsonl run-saturate \
  --mode saturate --concurrency 1 --max-concurrency 16 --unit page \
  --model model.gguf --model-revision VERIFIED_MODEL_REV --source-revision ENGINE_COMMIT \
  --backend crispembed-ggml-cuda --hardware RTX-PRO-6000 --profile baseline \
  --prompt 'OCR:' --max-tokens 2048
```

The optional pinned client drives the same checked request body and records
its native Parquet receipts, reconciles every input ID and records unresolved
ones as failures. Unlike fixed/adaptive it retries and natively supports
resumption. This **benchmark** starts a fresh directory; use the upstream
Saturate recipe for durable resumable production jobs. Its local summary lacks
per-request latency samples rather than inventing estimates. The actual pinned optional client and its Parquet schema
have been exercised against a local mock HTTP service; real native/vLLM model
throughput has not been measured. Run against your authorized real endpoint
before relying on this path.

For vLLM/llama.cpp and other OpenAI-compatible servers, provide the explicit
`--endpoint` and model ID, pin their revisions, and choose a **crop** manifest
when using a region-only model. The same payload and decode cap should apply
to all arms; any engine-specific sampling/cache defaults must also be
controlled and recorded in the protocol. To reproduce the complete
Britannica workflow, use
[PaddleOCR-VL-1.8-Saturate](https://huggingface.co/datasets/uv-scripts/ocr/blob/main/paddleocr-vl-1.8-saturate.py)
with `saturate==0.3.7` and its documented container
`cr.hf.co/uv-scripts/paddleocr-vl-1.8:1.8-vllm-0.34.0`.
The [dataset receipt](https://huggingface.co/datasets/davanstrien/britannica-1st-3rd-ocr-1771-1797)
reports 3.31–3.35 pages/s/GPU compute-only (layout + OCR), 2.49–2.53 all-in,
0 recorded page failures but 199 truncated crops. Our client timer is not that
compute-only denominator. Use the same pre-rendered/resized input and
layout/structured output contract; generated OCR is not proofread ground truth.

## CUDA container and opt-in Hugging Face Job

The benchmark-only Dockerfile follows the CUDA build/link stub approach in
`.github/workflows/release.yml`. It is a **prepared recipe, not yet GPU-built
or performance-qualified**. Build from a clean immutable repository checkout
including recursively initialized submodules, not arbitrary vendor main.
Use compatible CUDA devel/runtime Ubuntu 24.04 image digest references
(the runtime needs Python >=3.11, CUBLAS, and a matching CUDA driver;
the optional locked Saturate layer assumes Python 3.12).
Choose CUDA architectures appropriate for the device (RTX PRO 6000 defaults
to sm_120; A10G = 86). The source revision and model identities are explicit;
resolve and record base image digests, apt package inventory and output image
digest. The optional Linux x86_64 Python 3.12 client dependency versions from
the local mock test are recorded in `requirements-saturate-linux-py312.lock.txt`;
a fully hashed lock remains future work. A digest-pinned base alone does not
freeze mutable apt indexes, or the unlocked portable optional client dependencies.

```bash
git submodule update --init --recursive
SOURCE_REV="$(git rev-parse HEAD)"
docker build -f tools/ocr-throughput/Dockerfile \
  --build-arg CUDA_DEVEL_IMAGE="$PINNED_CUDA_DEVEL" \
  --build-arg CUDA_RUNTIME_IMAGE="$PINNED_CUDA_RUNTIME" \
  --build-arg SOURCE_REVISION="$SOURCE_REV" \
  --build-arg INSTALL_SATURATE=1 \
  -t crispembed-ocr-bench:"$SOURCE_REV" .
docker run --rm --gpus all \
  -v "$PWD/inputs:/input:ro" -v "$PWD/models:/models:ro" -v "$PWD/results:/output" \
  crispembed-ocr-bench:"$SOURCE_REV" \
  python /opt/benchmark/benchmark.py /input/manifest.jsonl /output/local-001 \
  --unit page --model model.gguf --model-revision "$MODEL_SHA" \
  --model-file /models/model.gguf --model-sha256 "$MODEL_SHA" \
  --source-revision "$SOURCE_REV" --backend crispembed-ggml-cuda --hardware RTX-PRO-6000 \
  --server-command 'crispembed-server --host 127.0.0.1 --port 8080 --ocr /models/model.gguf'
```

After building and publishing an authorized container under your namespace,
`hf_job.sh` prepares a single RTX PRO 6000 Job (one-hour timeout) and **prints
only by default**. With the Hugging Face CLI's documented read-only volume
mounts, use a frozen public test input and private authorized result bucket;
all manifests, images and model files must already exist in those mounts.
Use `--submit` only with explicit budget authorization. Submission requires an
explicit model revision, matching mounted model path and SHA256, and positive
page limit; duplicate or managed option overrides fail closed. The Job timeout
is fixed at one hour.

```sh
tools/ocr-throughput/hf_job.sh \
  'cr.hf.co/ORG/ce-ocr-bench@sha256:ACTUAL64HEX' \
  'hf://buckets/ORG/frozen-test-input' 'hf://buckets/ORG/frozen-models' \
  'hf://buckets/ORG/private-results' run-001 model.gguf "$SOURCE_REV" \
  --model-revision "$MODEL_SHA" --model-file /model/model.gguf --model-sha256 "$MODEL_SHA" \
  --limit 128 --mode adaptive --concurrency 1 --max-concurrency 8
```

No HF Job is needed for the dependency-free control tests:

```bash
python tools/ocr-throughput/test_benchmark.py -v
bash -n tools/ocr-throughput/hf_job.sh
```
