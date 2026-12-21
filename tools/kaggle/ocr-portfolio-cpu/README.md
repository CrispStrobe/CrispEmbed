# Hosted OCR portfolio replay

See [results and interpretation](../../../docs/ocr-portfolio-status.md).
Use a private CPU script with internet access. Copy `portfolio.py` and
`kernel-metadata.template.json` into a temporary upload folder. Rename the
metadata to `kernel-metadata.json`, substitute the account locally and
give each shard a distinct ID and title. Keep `code_file` as `portfolio.py`
and `enable_gpu` false. Set `SHARD` in the copy, then use
`kaggle kernels push -p <folder>`. No credentials belong in the source.
The first two runs used the optional compiler cache dataset. Remove it
from the array when unavailable. The pages, legacy, upstream and Granite shards need the
`crispembed-vlm-parity-pages` dataset with the six hashes in
[the original panel](../../../tests/results/vlm-runtime-panel-20261220.json).

| SHARD | Scope |
|---|---|
| portfolio | Original 35 manifest cases |
| precision | Archived references and tensor storage, 37 variants |
| recheck / consent | Historical detector retry / nine restricted probes |
| aliases / extended | Corrected pipeline, auxiliary models and additional VLMs |
| remaining | Texo-Distill Q8, InternVL2-1B Q8 and two Unlimited-OCR-2 variants |
| paddle | Default, position-only and four combined compatibility switches on five files |
| ovis / ovis3 | Plain Ovis pipeline and old FireRed files / OvisOCR3 reconstruction only |
| lines / recoder / fast | Best source, controlled decoder settings, fast source and selected corrected cases |
| recoded / repaired | CJK code composition and TeleOCR retry / Pix2Struct input and decoder controls and German short line |
| mixed | Restore selected original matrices in Q8 files, never publish the products |
| paired | Compare Q8, the restored group and original F16 on two inputs each |
| restore4 | Restore Q8_0 and K types within Q4_K files. This historical control misses the Q4_0 fallback and selects zero Granite tensors |
| restore40 | Include Q4_0 for TrOCR and Granite. Also test the Granite projector together with the vision tower |
| pages | Six fixed pages per model, four CPU threads, 1,024 generated tokens, 1,000 seconds per page |
| legacy / upstream | PaddleOCR-VL 0.9 and 1.6 Q8 and Q4_K with default positions / interpolated positions. The latter adds 1.6 F16 for comparison with pages |
| granite8 / granite4 / granite16 | Granite Vision Q8_0 / Q4_K / F16, nearest and bicubic on English and German prose. Keep transcripts private |

The runner checks out a specific code revision per experiment. The
historical shards intentionally preserve old failures. Set the revision
in the relevant branch to a new public commit to test a fix. Manifest
entries tracking main may move. Preserve the resolved model revisions
when repeating them. Run `inventory.py` from the checkout for a fresh
metadata-only inventory.

License settings start empty. In the private copy only, map exact case
names in `ACCEPTED` to the corresponding loader key in `worker` after
the operator accepts those terms for the intended use. Each case runs
in a new process. Verify the rendered names before upload. A blocked
loader is recorded separately from an accuracy failure.

## Collection

Monitor status and heartbeat output with the Kaggle CLI. Download only
the top-level logs and JSON files, including `index.jsonl`, into separate
folders. Omit the large model and reference files on constrained links.
Compare the index with the selected cases. A completed kernel can have
failed, skipped, blank or timed-out cases.

```sh
python -m pip install rapidfuzz==3.14.3
python test_collect.py
python collect.py portfolio portfolio.json
python collect.py lines lines.json --mode samples
python collect.py pages pages.json --mode samples
python collect.py legacy legacy.json --mode samples
python collect.py upstream upstream.json --mode samples
python collect.py restore4 restore4.json --mode controls
python collect.py restore4 paired4.json --mode samples
python collect.py restore40 restore40.json --mode controls
python collect.py restore40 paired40.json --mode samples
python collect.py mixed mixed.json --mode controls
python collect.py english easyocr.json --mode easyocr
python coverage.py
```

Run `coverage.py` after saving the reduced scorecards under
`tests/results/ocr-portfolio/`. It joins the checked-in series by exact
GGUF filename, keeping default and interpolated results separate.
Use the default mode for indexed case logs. Use samples for page and
line JSONL records, and controls for individual stage logs from mixed
or extracted CI artifacts. Zero regions and empty text have no scored
edit count. Report these as missing outputs. Counts refer to distinct
printed labels. Look at per-stage errors and decoded IDs even on a
successful process exit. Do not mix the original and rebaked references.

The CI replays live in [tools/ci-heavy](../../ci-heavy/). Qwen3-VL
supports `--firered` for the upstream FireRed Markdown prompt and
`--controls` for selective F16 substitutions. OMR supports `--controls`.
These runs write diagnostic dumps to temporary job artifacts. Retain
the source revisions and paired scores before those artifacts expire.
