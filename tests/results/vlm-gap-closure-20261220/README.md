# VLM gap-closure evidence directory (20 December 2026)

This directory is the canonical committed location for compact evidence from the
document-VLM gap-closure lane. It does **not** replace the frozen 20 December
panel/triage receipts; it supplements them.

## Layout

```
tests/results/vlm-gap-closure-20261220/
  README.md                 this storage contract and current status
  inventory.json            machine-readable starting matrix and missing entries
  lightonocr2-input-contract.json  upstream/native prompt+geometry audit
  panel/<backend>/<run>.json  six-page quality + seconds/page receipts
  stages/<model>/<run>.json   original/native reference manifests and per-step parity
  stages/lightonocr2/degraded/  LightOnOCR-2 hooked degraded-page stage diff + raw manifest
  quant/<model>/<run>.json    F16 vs Q8/Q4 quality + stage-loss receipts
  perf/<backend>/<run>.json   cold/warm timing, memory and throughput receipts
```

Raw reference intermediates (`.npz`, `.safetensors`, full GGUF stage dumps and
full per-step `.f32` dumps) are **not committed** because they are large and often
multi-GB. They are retained in the hosted Kaggle/Colab/GitHub-artifact output
directories; each compact receipt records the exact tool/source commit, model
revision/SHA-256, input SHA-256, reference-dump SHA-256, workflow/run identity
and the per-step metrics. Small manifests and selected metrics are committed here.

## Backend/hardware naming

- `cpu`: Kaggle portable CPU (4 vCPU, `GGML_NATIVE=OFF`, `CRISPEMBED_NATIVE=OFF`)
  unless another machine is named.
- `cuda-t4`, `vulkan-t4`: hosted physical Tesla T4; record driver/backend and
  GGML/CUDA/Vulkan build hashes.
- `vulkan-rtxa1000`: local Windows RTX A1000 Vulkan (later); `cuda-rtxa1000`
  only when actually run on that GPU.
- `metal-m1`: local Apple M1 Metal (later).

Each receipt must distinguish a **cold CLI invocation** (includes model load) from
**warm per-page** timing and must state the token cap, precision, prompt and source
commit. Upstream reference receipts record the exact upstream runtime/version,
dtype, processor/prompt and sampling configuration.

## Initial inventory

See [`inventory.json`](inventory.json) for the starting matrix and the exact
missing evidence queue. No file in this directory promotes a model, alias,
default, published artifact, quantizer policy or app release.
