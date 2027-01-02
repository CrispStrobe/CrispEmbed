# HeOCR page helpers — UVDoc page flattening and scan-table detection

Two HeOCR **page-level helper models** with no text output (they are not
`ocr_orchestrator` line engines and add no engine enum). Each is a GGUF model
loaded by its own C runtime and exposed through the C ABI, CLI, HTTP server,
model registry and language bindings. Both flags are default-off:

| Helper | Upstream | Licence | Env gate | CLI | Server |
|---|---|---|---|---|---|
| UVDoc page flattening | `HeOCR/heocr-flatten-uvdoc` v1.0 (UVDoc, MIT) | MIT | `CRISPEMBED_UVDOC=1` | `--flatten-page MODEL FILE` | `POST /preprocess/flatten-page` |
| Scan-table detector + link head | `HeOCR/heocr-scan-table-detector` v1.3 (Apache-2.0) | Apache-2.0 | `CRISPEMBED_HEOCR_TABLE_DET=1` | `--table-detect MODEL FILE` | `POST /table/detect` |

## Upstream pins

| Item | Value |
|---|---|
| `HeOCR/heocr-scan-table-detector` revision | `cb91b9437bc4bde535e12232f04a9e10fe76c93b` |
| `heocr-scan-table-detector-v1.3.onnx` | 257,585 bytes, SHA-256 `18c081c0cfd0834b3e9a709f0eccd6e722bb6626fa74e1ea569b4a9b2e16dfaa` |
| `HeOCR/heocr-flatten-uvdoc` revision | `0ba4107b4c4fbd58336e398a102c027c9e6276af` |
| `heocr-flatten-uvdoc-v1.0.onnx` (= `uvdoc_flat_int8.onnx`) | 7,966,657 bytes, SHA-256 `a09e0eb4b4f1c046408b9c92c059c9c56cf6f15ab1ea454593b42ad86f558803` |
| UVDoc upstream source | `tanguymagne/UVDoc` @ `4c9b82b537057aff2526e6dd118a847cdd072e82`, MIT, Copyright (c) 2023 Tanguy MAGNE |
| Python reference | PyPI `heocr` 0.4.31 (`heocr/ocr/flatsheet.py`, `heocr/pdf/scantables.py`, `heocr/pdf/scanlinks.py`) |

The same values were recorded earlier as "not line readers" in
`tests/results/heocr/20261231/siblings-graph-check.json` and are reused here.

## UVDoc flatten-uvdoc v1.0

- **Graph**: input `image` float32 `[1,3,712,488]` RGB/255 -> UVDocnet
  (num_filter=32, kernel_size=5): two 5x5 stride-2 head convs (3->32, 32->32),
  3 residual blocks at 32 ch, layer2 downsample + 4 blocks at 64 ch, layer3
  downsample + 6 blocks at 128 ch, six dilated 3x3 bridge branches (dilations
  1 / 2 / 5 / 8-3-2 / 12-7-4 / 18-12-6) concatenated to 768 ch, 1x1 to 128 ->
  reflect-pad 2 -> 5x5 to 32 -> PRelu (single scalar slope) -> reflect-pad 2 ->
  5x5 to 2 -> `grid [1,2,45,31]` (x,y in [-1,1]).
- **Weights**: the ONNX file packs the larger initializers as int8 per output
  channel (`DequantizeLinear` axis 0); the converter reconstructs the exact
  float `(q - zp) * scale`. There is no activation quantization.
- **Preprocessing** (`heocr.ocr.flatsheet.Flattener.grid`): Pillow
  `convert("RGB")`, bilinear resize to `(488, 712)`, pixels `/255`,
  channel-first. The C++ implementation reproduces Pillow's 22-bit
  fixed-point bilinear resampler exactly.
- **Post-processing**: pixel grid `(grid+1)/2 * [w-1, h-1]`; `bend()` (degree
  spread of column-step angles, three-step row groups, 3/97 percentile);
  below `bent_deg = 7.5` the sheet is left as it lies; otherwise `around()`
  extrapolates 4 rows / 3 columns using 4-step edge slopes, output size is
  `round(w*1.2) x round(h*1.1818)`, and the MESH bicubic transform maps each
  output quad bilinearly to its source quadrilateral.
- **Native result vs upstream**: grid is exact (max_abs 6.6e-7 F32,
  cos_min = cos_global = 1.0000000 on all 61 stages). The flattened image uses
  Catmull-Rom bicubic sampling while Pillow's fixed-point two-pass resampler is
  different; on the bent fixture the same 960x1315 image differs by mean
  absolute 1.99/255 (max 40). The images have identical geometry; pixels at
  high-contrast edges differ slightly.

## Scan-table detector v1.3

- **Box head**: `page_ink` float32 `[pages,1,512,384]` -> nine convs with ReLU
  (3x3: 1->16, 16->24, 24->32, 32->48 stride 2; 48->64; 64->64 d2; 64->80 d3;
  80->80 d4; 1x1 80->64) -> center head 1x1 64->1 `center_logits [1,1,32,24]`
  and distance head 1x1 64->4 + Sigmoid `box_ltrb [1,4,32,24]`.
- **Link head**: `pair_features [pairs,68]` -> MatMul 68->240 + bias -> ReLU ->
  MatMul 240->1 + bias -> `continuation_logit [pairs,1]`. Upstream joins at
  logit >= 4.4017 and vetoes a rule join at <= -12.0; the C ABI returns logits
  and exposes `heocr_table_det_link_threshold()` / `_link_veto()`.
- **Weights**: the published ONNX graph is statically int8 quantized (weights,
  biases and activation Q/D pairs). The converter stores the exactly
  dequantized float weights, and the native runtime computes the
  dequantized-weight float graph — the reference dumper's default archive is
  the float-rewritten ONNX graph with ORT graph optimizations disabled
  (`ORT_ENABLE_ALL` fuses DequantizeLinear+MatMul with ~7e-3 drift). The
  published int8 graph remains available via `--original`.
- **Preprocessing / decoding** (`heocr.pdf.scantables`): PIL luma, letterbox
  scale `min(384/w, 512/h)` with Python `round`, bilinear resize centered on a
  384x512 canvas, ink `(255 - gray)/255`; scores sigmoid(clip(logit,-40,40)),
  3x3 max peak, score >= 0.25, stable descending sort (top 128), box
  back-projection with clamp, min size 5% width / 3% height, NMS IoU 0.45, at
  most 12 tables.

## Wiring

| Layer | UVDoc | Table detector |
|---|---|---|
| C runtime | `src/uvdoc.{h,cpp}` (arch `uvdoc`) | `src/heocr_table_det.{h,cpp}` (arch `heocr_table_det`) |
| C ABI (`src/crispembed.h`) | `crispembed_uvdoc_{init,free,grid,flatten,free_image}` | `crispembed_heocr_table_det_{init,free,detect,continuation}` + `crispembed_heocr_table_box` |
| CLI (`examples/cli/main.cpp`) | `--flatten-page MODEL FILE` (`CRISPEMBED_UVDOC=1`; emits PNG via `core_imgout`, page unchanged when already flat) | `--table-detect MODEL FILE` (`CRISPEMBED_HEOCR_TABLE_DET=1`; text or `--json`) |
| Server (`examples/server/server.cpp`) | `POST /preprocess/flatten-page` `{image, model}` | `POST /table/detect` `{image, model}` |
| Python (`python/crispembed/_binding.py`) | `CrispPreprocess.uvdoc_grid`, `.flatten_page` | `.table_detect`, `.table_continuation` |
| Rust (`crispembed-sys`, `crispembed`) | sys externs + `uvdoc_flatten_page` | sys `CrispembedHeocrTableBox` + `heocr_table_detect`, `heocr_table_continuation` |
| Dart (`flutter/crispembed`) | `uvdocGrid`, `flattenPage` | `tableDetect` (+ `CrispembedHeocrTableBoxFFI`) |
| Registry (`examples/cli/model_mgr.cpp`) | `uvdoc`, `uvdoc-q8_0`, `heocr-flatten-uvdoc` | `heocr-table-det`, `heocr-table-det-q8_0`, `heocr-table-detector` |
| CMake tests | `test-uvdoc`, `test-uvdoc-diff` | `test-heocr-table-det`, `test-heocr-table-det-diff` |
| Synthetic C++ | `exercise_uvdoc` in `tests/test_paddle_sequence.cpp` | `exercise_heocr_table_det` in `tests/test_paddle_sequence.cpp` |

These helpers are **not** wired into `ocr_orchestrator` as an OCR engine: they
produce no text and have no alphabet. Callers that want a page pipeline invoke
the C ABI before/around their line reader (flatten the photo, then detect
tables, then run the existing OCR engines on the page) — there is no implicit
preprocess hook inside the orchestrator and no change to line-OCR dispatch.
`src/dewarp.cpp` (classical) and `src/tps_locnet.cpp` (`--tps-dewarp`) remain
the other page-dewarp paths.

## Models on Hugging Face

| Model | Repo | F16 | Q8_0 |
|---|---|---|---|
| `heocr-scan-table-detector-v1.3` | `cstr/heocr-scan-table-detector-v1.3-GGUF` @ `7c2eed40b077eeeaa3b51e09381527b7f0900a01` | 435,616 B, `1a0ea75e…` | 344,736 B, `f91bf220…` |
| `heocr-flatten-uvdoc-v1.0` | `cstr/heocr-flatten-uvdoc-v1.0-GGUF` @ `687399ded7eb5808011386ef4d7a60d24adfeab0` | 15,798,400 B, `8c7afdb3…` | 8,645,952 B, `a301ae0c…` |

Private upload -> SHA-256 readback at the pinned revision -> public ->
anonymous readback, recorded in
`tests/results/heocr-page-helpers/20270101/publish.json`.

## Conversion and evidence

```bash
python3 models/convert-uvdoc-to-gguf.py --onnx heocr-flatten-uvdoc-v1.0.onnx \
    --output heocr-flatten-uvdoc-v1.0-f16.gguf --fp16 \
    --source HeOCR/heocr-flatten-uvdoc --source-revision 0ba4107b4c4fbd58336e398a102c027c9e6276af
python3 models/convert-heocr-table-det-to-gguf.py --onnx heocr-scan-table-detector-v1.3.onnx \
    --output heocr-scan-table-detector-v1.3-f16.gguf --fp16 \
    --source HeOCR/heocr-scan-table-detector --source-revision cb91b9437bc4bde535e12232f04a9e10fe76c93b
build/crispembed-quantize <model>-f16.gguf <model>-q8_0.gguf q8_0
```

Converters store conv kernels as 2-D `[OC, IC*KH*KW]` tensors whose flat bytes
are exactly ggml's `ne=[KW,KH,IC,OC]` kernel layout, so `crispembed-quantize`
can quantize them from the F16 artifact; the runtime dequantizes every weight
to a resident F32 tensor at load and reshapes it to 4-D.

Reference archives come from real ONNX Runtime intermediates
(`tools/dump_uvdoc_reference.py`, `tools/dump_heocr_table_det_reference.py`).
Fixtures are in `tests/data/heocr-page-helpers/` (provenance in `fixture.json`):

- `page51.png` — public-domain scan, The World Almanac and Encyclopedia (1918)
  page 51 "Moonlight Chart, 1918" (Wikimedia Commons
  `File:The_World_almanac_and_encyclopedia_(1918)_(14579564590).jpg`, Commons
  extmetadata: "No restrictions" / "No known copyright restrictions"),
  downscaled to 800x1113 8-bit grayscale PNG so Pillow and stb_image decode
  identical bytes.
- `bent-page.png` — synthetic curl of `page51.png` produced by
  `tools/make_uvdoc_bent_fixture.py` (bend 19.75 deg > 7.5 deg threshold).

Parity evidence (`tests/results/heocr-page-helpers/20270101/`):

| Run | Result |
|---|---|
| `table-det-parity-f32.txt` | 21/21 PASS; input bit-exact; page stages max_abs <= 8.6e-6; decoded box max_abs 1.2e-4 px; link logits exact |
| `table-det-parity-f16.txt` | 21/21 PASS; stage max_abs <= 3.9e-3; box max_abs 0.054 px; link logits max_abs 2.8e-5 |
| `uvdoc-world-almanac-1918-page51-parity-{f32,f16}.txt` | 63/63 PASS each; grid max_abs 6.6e-7 (F32), cos_min 1.0000000; bend 4.6283 vs 4.6281 |
| `uvdoc-bent-page-parity-{f32,f16}.txt` | 63/63 PASS each; bend 19.741 vs 19.755 (F16 y round); grid cos_min 1.0000000 |
| `quant-sweep.json` | F16, q8_0, q6_k, q5_k, q4_k, q4_0, iq4_nl, q5_0 on both models |

Quant sweep summary:

- **UVDoc**: F16 15.8 MB; Q8_0 8.65 MB (42 convs Q8_0; `head.0` 3x25 and the
  two `downsample` convs stay F16 via quantizer guards) grid cos_global
  0.9999992, pixel-grid max_abs 1.32 px on 800x1113, bend 4.50 vs 4.63 deg.
  Q6_K falls back to Q8_0 (41 Q8_0 + 1 Q6_K) with nearly identical error
  (1.83 px). Q5/Q4 recipes drift pixel grids by 9.9-30.7 px and bend to
  7-12 deg -> **unpublished**.
- **Table detector**: F16 435,616 B; Q8_0 344,736 B (4 weights Q8_0, 6 F16)
  keeps the table count (1) and link logits exact; box coordinates shift up to
  1.1 px. Q6_K == Q8_0. Q5/Q4 shift boxes 13.6-31.0 px -> **unpublished**.
- Recommended published recipes: **F16** (reference) and **Q8_0** (conservative
  quant). Q8_0 is not box/grid bit-identical; the shifts above are the coupling
  tolerance.

## Measured timings (local Apple Silicon, CPU, 4 threads)

- Table detector on the 800x1113 fixture: preprocess 8.4 ms, graph 339 ms,
  decode 0.02 ms (0.92 s wall including model load).
- UVDoc grid on the 800x1113 fixture: 6.4 s wall including load; bent-page
  `--flatten` 14.1 s wall (grid + mesh bicubic in scalar C++).

## Hosted gate coverage

- The hosted OCR consumer smoke (regression.yml dispatch run 53275545112,
  full-cpu, step `OCR registry auto-download consumer smoke`, 2 tests OK in
  19.1 s) downloads and runs all four helper aliases through the CLI:
  `heocr-flatten-uvdoc` and `uvdoc` (`--flatten-page`, PNG output checked)
  and `heocr-table-det` / `heocr-table-det-q8_0` (`--table-detect --json`).
  `--flatten-page` / `--table-detect` resolve registry aliases with the same
  pinned URL + SHA-256 verification as `-m` (PR #484).
- The WASM node smoke (run 53274192655) covers Waraqa and HeOCR line readers,
  not these page helpers; a browser/WASM helper demo remains open.
