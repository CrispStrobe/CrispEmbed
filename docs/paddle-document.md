# Native PaddleOCR-VL-1.8 document parser

The experimental parser connects the [PP-DocLayoutV4](pp-doclayout-v4.md) CPU
forward pass to a resident [PaddleOCR-VL-1.8](paddleocr-vl.md) recognizer.
Each call takes a single tightly packed RGB8 page. The library keeps original
layout order and returns owned blocks. It does not change the default OCR route.

## Reproduce

Use the [pinned layout snapshot](pp-doclayout-v4-weights.md) with its
`model.safetensors`, `config.json` and `preprocessor_config.json`. The loader
requires the runtime F32 GGUF. The source archive is a different file.
Use the published F16 recognizer for comparisons. The fetch helper verifies its
file SHA-256. The CLI separately checks recognizer name, architecture, source
checkpoint SHA-256 metadata and runtime profile.

```sh
python -m pip install 'gguf==0.17.1' 'numpy==2.2.6'
python models/convert-pp-doclayout-v4-to-gguf.py --source-dir snapshot \
  --runtime --output-dir layout-f32
python tools/fetch_paddle_batch_model.py paddle-f16.gguf
cmake --build build --target test-paddle-document test-paddle-document-run
build/test-paddle-document
python tests/test_paddle_document_validate.py

export CRISPEMBED_PP_DOCLAYOUT_V4=1 CRISPEMBED_PADDLE_BATCH=1
export CRISPEMBED_PADDLEOCR_VL_MMAP=1  # optional, keep the weights file unchanged
for slots in 1 2; do
  build/test-paddle-document-run --layout layout-f32/pp-doclayout-v4-f32.gguf \
    --model paddle-f16.gguf --image tests/regression/images/cc0/simple_table.jpg \
    --batch-size "$slots" --threads 2 --max-tokens 256 > "page-$slots.json"
done
python tools/paddle_document_validate.py --page page-2.json --serial page-1.json \
  --structure-json tests/fixtures/paddleocr-vl/simple-table.structure.json \
  --require-shared --output comparison.json
```

The example checks the title, ordered roles, six-row five-column grid and
same-input decoder agreement using the exact decoded RGB hash. The source
[annotation manifest](../tests/regression/images/cc0/ground_truth.json)
explicitly excludes this low-resolution table from transcription scoring.
For an annotated text page, run the CLI on `commons_test_ocr_document.jpg`
and add `--gold-json tests/regression/ocr-quality/two-column-page.gold.json`
to the validator in place of the `--structure-json` argument. It joins the raw OCR
strings with newlines in detected order and fails above 3% character error.
Pass `--require-gpu` to check measured shared operations on a physical GPU.
`--serial` compares a one-slot run through the same scheduler. The separate
`test-paddle-batch-live` exercises the original scalar recognizer.

## Optional page correction

Set `CRISPEMBED_PADDLE_RECTIFY=1` and pass `--rectify 1` to the CLI or
set `paddle_document::options::rectify` in C++. The environment variable
alone leaves existing callers unchanged. The other two gates above still apply.

The [PaddleX comparison](../tests/results/paddle-rectify/README.md)
checks page geometry and RGB crops independently of recognition.
The parser projects each raw quad through one page transform, preserves
area with a fourfold axis growth cap, and samples each region directly
from the original RGB. It masks outside the polygon in white. This avoids
allocating an entire resampled page. It uses a masked slice for low
confidence, a discrete rotation for a confident quarter turn, and a
homography for residual tilt, shear or perspective of at least two degrees.

With this option, `crop_method` is `paddlex_page`. The output identifies
`page_correction` as `plain`, `quarter_turn` or `homography`. A non-null
`page_homography` maps original pixels into the corrected page frame.
Each non-null `crop_matrix` maps original pixels into the local crop frame.
Matrices are row-major 3×3. The four `crop_quad` points are inverse-mapped
pixel centres and can be outside the page. Unrotated slices, including
fallbacks for a projected side below two rounded pixels, have a null local
matrix. Boxes and detected quads always stay in original coordinates.

For a live comparison, install Pillow 13.0.0 alongside the dependencies
above, build `test-paddle-batch-live` and `test-paddle-document-run`, and run

```sh
bash tools/check_paddle_document.sh build new-results --snapshot snapshot --model paddle-f16.gguf
```

Omit both local paths to fetch the pinned files. The script compares a
scalar and continuous batch, then one and two slots on the flat page, and
checks the title, grid and transforms for two corrected pages. Add
`--require-gpu` on a hardware build to pair the forced CPU batch with the
[GPU placement checks](paddleocr-vl.md#continuous-batching). Layout remains on CPU.

## Replay the retained CPU captures

The [test report](../tests/results/paddleocr-vl/1.8/continuous-cpu.json)
records file hashes and results. To check the saved CLI output without
loading weights, run the validator from the repository root.

```sh
results=tests/results/paddleocr-vl/1.8
python tools/paddle_document_validate.py --page "$results/simple-table-2.json" \
  --serial "$results/simple-table-1.json" --require-shared \
  --structure-json tests/fixtures/paddleocr-vl/simple-table.structure.json
```

The [two-column report](../tests/results/paddleocr-vl/1.8/two-column-cpu.json)
covers a full-resolution page with four slots, three CPU threads and a
512-token cap per block. All ten regions reached EOS with 173 shared steps.
All words matched in order. The 44 edits in 2,981 characters were line
breaks replaced by spaces (raw CER 1.48%). The capture predates a change
to admission after queued cancellation. No request was cancelled on this
page. The table controls above use the updated scheduler.

```sh
python tools/paddle_document_validate.py \
  --page tests/results/paddleocr-vl/1.8/two-column.json --require-shared \
  --gold-json tests/regression/ocr-quality/two-column-page.gold.json
```

## Output and limits

- [C++ API](../src/paddle_document.h) accepts an exclusively owned, idle
  batch engine. Use the same slot count at initialization and parsing.
  `--batch-size` controls concurrent sequences (1–16). The parser stages up
  to twice that count for refill, flushing at 48 MiB of staged RGB. A larger
  crop runs alone. The CLI reports peak prefill and decode widths separately.
- Each `crispembed.paddle_document.v1` page includes its original dimensions,
  warp parameters and a block array. The CLI adds decoded RGB SHA-256, model
  identities, backend and graph counts. Preserve each block's ID, query,
  reading rank, label ID/name, sigmoid score, quad and enclosing box. Two
  labels on one query can share a rank.
- By default, crops clamp the four points to pixel centres before projective sampling.
  The page roll selects a clockwise quarter turn when quadrant confidence
  reaches 0.9. The operation reads the original RGB once per crop. Residual
  roll, shear and perspective remain in page metadata. Enable page
  correction above to apply these parameters.
  There is no overlap suppression, adjacent-block merging or nested figure
  replacement. Coordinates and transforms are explicit for replay.
- Formulas use the formula prompt except for equation numbers. Tables keep
  raw OTSL in `text`. The strict renderer maps header tokens to ordinary
  cells for `table_html` and validates spans. Charts and seals default to
  layout-only blocks alongside images. Enable their prompts explicitly with
  `--charts 1` and `--seals 1`.
- Recognition results carry token IDs including EOS, the terminal ID, mean
  sampled-token confidence and status. Rejected crops, empty recognition,
  invalid tables, cancellations, repetition stops, token limits, errors and
  absent detections prevent complete-page success. The CLI emits available
  blocks for partial pages and exits 1. Usage errors exit 2. A layout-only
  page has no generation evidence and cannot pass the recognition validator.
  The validator also rejects mismatched reading order, IDs, decoded text or
  structure in paired captures, and confidence differences above 0.002.
  A passing structural check alone establishes neither transcription accuracy
  nor a corpus throughput figure.

## Resident C interface

Include [paddle_document_api.h](../src/paddle_document_api.h) and require
`crispembed_paddle_document_abi() == 1`. Build the `crispembed-shared` target
for runtime loading. Both opt-in variables above must be active. A single
`crispembed_paddle_document_init` creates the layout and recognition engines.
Verify the model digests before loading and keep the files unchanged.
For page correction, set `CRISPEMBED_PADDLE_RECTIFY=1` and call
`crispembed_paddle_document_init_ex` with the final argument set to 1.
The original initializer retains the clipped-quad method under either setting.
Inspect `crop_method`, `page_correction`, the page transform and the crop
coordinates to distinguish a corrected page from a plain one.

Call `crispembed_paddle_document_parse` with exactly three bytes per pixel.
Pass one page at a time per handle. Each non-null response owns an immutable
UTF-8 JSON buffer with its own length and per-page graph counters. Inspect
each block before accepting a page. The `placement` object records shared
vision, prefill and decode steps for this page only. A shared decode with
different input shapes can have zero shared vision or prefill steps.
Use the hardware validator before attributing work to a GPU. An image-only layout has no verified
recognition. A null result indicates a call failure. Use
`crispembed_paddle_document_json_free` once per buffer, even for partial
pages, and `crispembed_paddle_document_free` once for the idle engine.
The [test CLI](../tests/paddle_document_run.cpp) exercises this API and reads
the result after engine teardown.
