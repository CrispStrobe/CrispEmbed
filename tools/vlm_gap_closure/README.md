# VLM gap-closure harness

`panel_runner.py` executes the frozen six-page document-VLM panel against one
already-built `crispembed` CLI and one backend, verifies every model artifact by
exact Hub revision/bytes/SHA-256, records cold CLI seconds/page and writes a
compact JSON receipt with per-page CER and text hashes.

It is intended to be run inside hosted Kaggle/Colab workers (or locally on the
M1/Windows notebook later) after building `crispembed-cli` for the requested
backend. The manifest in `manifest.json` contains the current public pins and
the known unpublished local-policy points; unpublished entries require an explicit
local `artifact_path` override or a newly pinned public artifact.

```sh
python tools/vlm_gap_closure/panel_runner.py \
  --cli build/crispembed --pages-dir /kaggle/input/.../pages \
  --backend cpu --output /kaggle/working/vlm-gap/cpu \
  --only paddleocr-vl-1.8-f16 --threads 4 --max-tokens 1024
```

Outputs belong under `tests/results/vlm-gap-closure-20261220/panel/<backend>/`
(compact JSON/README only); raw full-page text/stderr directories remain in the
hosted job artifact and are referenced by SHA-256. No production defaults,
aliases, artifacts, recipes or app pins are modified by this harness.
