# Offline multi-worker OCR throughput (experimental)

Run one independent model server per GPU and partition a frozen **page** or
**crop** manifest. Do not copy overlapping inputs or add per-worker page rates.
Each request retains its original immutable page/crop ID and source-byte
SHA256. This is a benchmark, not a distributed server, upload workflow, or
production retry ledger. The sharding helper has no cloud dependency.

## Prepare an exact, portable partition

Put the input manifest and pre-rendered images under one authorized corpus
directory. It may be uploaded/mounted as a single immutable input root. The
plan directory must be a new subdirectory below the input manifest's
directory. Absolute/outside-root image paths, image hash mismatches, empty
images, and duplicate or empty IDs fail preparation.

```bash
python tools/ocr-throughput/shard_manifest.py prepare corpus/manifest.jsonl corpus/shards \
  --world 4
# Save the printed plan_sha256 in the experiment receipt.
```

The stable algorithm is first 64 bits of SHA256 of the UTF-8 ID (big endian)
modulo world size. It is independent of manifest row order, GPU count must not
change during a run, and empty shards do not launch. Each shard manifest
rewrites image paths relative to its directory and records content SHA256;
the plan binds source manifest hash, exact shard manifest hashes, selected
ordered ID hashes, sizes and counts. Keep the **plan SHA256** externally; every
subsequent command refuses to proceed if the plan or a shard manifest changes.
The full source corpus and model files remain in their corresponding mounted
roots, not duplicated in shard directories.

## Local or remote independent workers

Each worker claims exactly one shard and a dedicated result directory.
Use distinct server ports or independent container namespaces and one
device per worker. Launch only the number of authorized workers, with the
same settings, model hash, prompt, cap, warm-up, and profile for every shard.
Example, rank 0 of four (select a free local GPU and port appropriate to your
deployment):

```bash
CUDA_VISIBLE_DEVICES=0 CRISPEMBED_SERVER_OPENAI_CHAT=1 \
python tools/ocr-throughput/shard_manifest.py run-worker corpus/shards/shards.json results 0 \
  --plan-sha256 "$PLAN_SHA" -- \
  --unit page --model model.gguf --model-revision "$MODEL_SHA" \
  --model-file /models/model.gguf --model-sha256 "$MODEL_SHA" \
  --source-revision "$SOURCE_COMMIT" --backend crispembed-ggml-cuda \
  --hardware RTX-PRO-6000 --profile matched-ocr \
  --endpoint http://127.0.0.1:8080/v1 \
  --server-command 'crispembed-server --host 127.0.0.1 --port 8080 --ocr /models/model.gguf'
```

The worker invokes the existing throughput harness, writes a per-rank
claim and a wall-clock receipt after subprocess exit. It declines to overwrite
existing output/claims or limit a frozen shard. Use one worker per assigned
rank; claims are exclusive on local filesystems, but object-store mount
semantics are provider-specific. Never run two instances for the same
rank/run namespace. A failed/interrupted shard retains its claim; a fresh
benchmark run requires a new output namespace. This preserves first-attempt
failures rather than silently mixing output from retries. A production
resumption/lease protocol is a separate task.

## HF Jobs multi-worker recipe — print only

Build the benchmark-only CUDA container as documented in [README.md](README.md),
including this helper; pin its image digest and the source commit. Prepare a
bounded sample first (e.g. form a fresh 128-page source manifest, then shard
it); the plan itself is the exact page cap. Mount the corresponding corpus
directory, model directory, and a **private authorized** result bucket. Do
not use private documents for an unauthorized cloud service.

```bash
python tools/ocr-throughput/shard_manifest.py dry-run-hf corpus/shards/shards.json \
  --plan-sha256 "$PLAN_SHA" \
  --image 'cr.hf.co/ORG/image@sha256:ACTUAL64HEX' \
  --input-volume hf://buckets/ORG/frozen-input \
  --model-volume hf://buckets/ORG/frozen-models \
  --output-volume hf://buckets/ORG/private-results \
  --run-id sample-001 --model-file model.gguf --model-sha256 "$MODEL_SHA" \
  --source-revision "$SOURCE_COMMIT" --job-timeout 1h -- \
  --mode adaptive --concurrency 1 --max-concurrency 8 --profile matched-ocr
```

This command **does not execute anything**: it prints shell-escaped,
independent, single-RTX-PRO-6000 `hf jobs run --detach` commands, one per
nonempty shard, with separate immutable output names. Manually launch those
commands only after inspecting the page count, model hash, job timeout,
container digest, private mounts, and explicitly authorizing the full budget;
there is no submit option here. Preserving paths when uploading/mounting the
corpus root is required. No cloud account, paid Job, CUDA build or GPU
performance claim is needed for the offline tests.

## Reconcile exact identities before reporting throughput

Bring back the result run directory with all rank subdirectories, timing
and claim receipts; also keep the exact local plan/shard manifests.

```bash
python tools/ocr-throughput/shard_manifest.py reconcile corpus/shards/shards.json \
  results/sample-001 merged-001 --plan-sha256 "$PLAN_SHA"
```

The report validates per-rank manifests, exact expected IDs, content hashes,
Gold reference/class metadata, summary counters/settings and worker receipts.
Duplicated IDs make every occurrence ambiguous and **exclude** that ID from
the merged unique row set; unexpected or wrong-rank rows and provenance
mismatches are recorded as integrity failures. Missing/failed IDs are listed
explicitly. Never silently interpret absent rows as successful. The merged
JSONL contains each accepted ID once, in frozen shard-plan order including any
explicit error rows. A nonzero result means the run is incomplete or invalid.
`complete` means ledger completion, not verified EOS or quality parity:
truncated/disallowed empty/rejected-prompt rows are not counted as good.

Pass `--paddle-batch-slots N` to the worker or the dry-run Job recipe
to require [native Paddle terminal evidence](README.md#native-paddle-batch-evidence)
and exclusive per-server telemetry. The merger rechecks retained sampled IDs,
recognition status, token counts, evidence counts and each rank's telemetry
against the worker summary. The merged `completion_evidence_counts` covers
accepted rows. The benchmark control tests include a four-rank synthetic
replay and a modified terminal token that reconciliation must reject.

The makespan is **max(worker finish) − min(worker start)** across all
nonempty ranks, never sum of worker durations or sum of individual rates. This
uses actual UTC Unix wall nanoseconds from synchronized worker clocks (with
per-worker monotonic durations for sanity). Its scope is the worker
subprocess including the benchmark's input/model verification, model startup
when managed, and result flushing. It excludes upstream job provisioning,
image pulls, and final transfer/merge; capture platform billing receipts
separately for truly all-in cost and time. If any clock receipt is absent or
invalid, the aggregate rate is unavailable, rather than fabricated. An
observed rate may be partial when workers fail; inspect missing/failed and
integrity flags before making a comparison. The report never substitutes
the sum of per-device throughput for measured makespan.

Run the offline controls (including a real Python worker subprocess
against the local mock HTTP service) with:

```bash
python tools/ocr-throughput/test_shard_manifest.py -v
```
