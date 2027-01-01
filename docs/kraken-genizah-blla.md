# Kraken Genizah BLLA segmenter

[isaacmg/kraken-genizah-segmenter](https://huggingface.co/isaacmg/kraken-genizah-segmenter)
(Apache-2.0, revision `0f58d3f88bd0c5a17a493ebd1dde2ba3712952ae`) is a kraken 7
TorchVGSL baseline-line (BLLA) segmenter fine-tuned from kraken's BLLA 2026 base
model (Kiessling, Zenodo [10.5281/zenodo.22879549](https://doi.org/10.5281/zenodo.22879549),
Apache-2.0) on 2,000 Cairo Genizah pages (Hebrew, Aramaic and Judaeo-Arabic
literary manuscripts; KTIV line targets; 112 manuscripts held out). This page
records the native CrispEmbed port: safetensors converter, runtime, shared
preprocessing fixes, wiring-visible evidence and the publication.

## Model

| Property | Value |
|---|---|
| Checkpoint | `ktivseg_e10.safetensors` (5,054,432 B, SHA-256 `c4d29e841c2f1dbf9f712031c6b8cb839d4bfe363fb473e82c0dca4e40546488`); `ktivseg_e03/e09.safetensors` exist upstream with the same topology (not converted) |
| Licence | Apache-2.0 (upstream card; base BLLA 2026 Zenodo record); MiDRASH `Gen_01` recognition weights are CC BY-NC-SA and are not used or redistributed |
| Parameters | 1,261,540 upstream (1,260,516 after folding the two PyTorch LSTM biases into one) |
| Input | RGB page resized to height 1800, width `int(w * 1800 / h)` (Pillow LANCZOS), pixels `/255`, `tensor_invert = max - image` |
| VGSL | `[1,1800,0,3 Cr{C_0}7,7,64,2,2 Gn{Gn_1}32 Cr{C_2}3,3,128,2,2 Gn{Gn_3}32 Cr{C_4}3,3,128 Gn{Gn_5}32 Cr{C_6}3,3,256 Gn{Gn_7}32 Cr{C_8}3,3,256 Gn{Gn_9}32 Lbx{L_10}32 Lby{L_11}32 Cr{C_12}1,1,32 Gn{Gn_13}32 Lby{L_14}32 Lbx{L_15}32 O{l_16}2l4]` |
| Layers | 6 convs (7×7 s2, 3×3 s2, three 3×3 s1, 1×1) + ReLU, GroupNorm(32) after each conv, separable horizontal/vertical bidirectional LSTMs (hidden 32, two pairs around C_12 1×1), 1×1 4-class output head |
| Output | 4-class heatmap at 1/4 resolution (450 × ceil(width/4)); classes 0 `_start_separator`, 1 `_end_separator`, 2 `default` baseline, 3 `text` region. Upstream upsamples with nearest and applies sigmoid afterwards; sigmoid(nearest(x)) is pointwise identical to nearest(sigmoid(x)), so the runtime keeps the low-resolution probability map |
| GGUF tensors | 50 tensors `blla.l<idx>.{w,b}` / LSTM `{fwd,bwd}.{w_ih,w_hh,b}` with `blla.layer_specs` + `blla.layer_names` metadata (upstream 58 tensor entries include separate `bias_ih`/`bias_hh`) |
| GGUF size | F32 5,046,112 B; qualified F16 4,751,200 B (49 F32 + `blla.l4.w` F16); Q8_0 1,381,728 B |

The existing `kraken_blla` runtime (`src/kraken_blla.cpp`) is a metadata-driven
layer executor, so the 17-layer topology needed no new engine id, no changed
layer semantics and no new environment variable. The runtime changes in this
lane were:

- **Exact kraken 7 preprocessing**: Pillow 12 `Resampling.LANCZOS` uint8
  resize (22-bit fixed-point two-pass, shared with `src/pylaia_ocr.cpp`) at
  height 1800, `int(w * 1800 / h)` width, RGB order, `/255`, global
  `max - image` inversion. The previous bilinear preprocessing did not match
  kraken's `pil_fixed_resize`.
- **Stage parity harness**: `kraken_blla_diff()` / `build/test-kraken-blla-diff`
  (`tests/test_kraken_blla_diff.cpp`) compares the input canvas, every layer
  output, and the class-map argmax against a reference archive produced from
  the real kraken 7 model; dead-ReLU rows use the same absolute-error
  allowance as the other diff harnesses (`kDegenerateRowNorm` 2e-3,
  `kDegenerateRowAbs` 2e-3).

`CRISPEMBED_KRAKEN_BLLA` (existing default-on opt-out) and
`CRISPEMBED_BLLA_MAX_HEIGHT` (existing tuning override) are unchanged; no new
environment variables were added.

## Convert

```sh
python3 models/convert-kraken-safetensors-to-gguf.py \
  --input ktivseg_e10.safetensors \
  --output kraken-genizah-blla-f16.gguf
build/crispembed-quantize kraken-genizah-blla-f16.gguf \
  kraken-genizah-blla-q8_0.gguf q8_0
```

The converter needs only stdlib + numpy + gguf (no torch/kraken). It parses
`kraken_meta` (UUID prefix + VGSL spec), validates tensor shapes, maps
`<prefix>.nn.<Name>.co.{weight,bias}` and `.layer.{weight,bias}` to the
runtime layout, sums PyTorch `bias_ih + bias_hh` for each LSTM direction,
and stores the VGSL string, input geometry, class indices, `blla.layer_specs`
and `blla.layer_names` as metadata.

`--fp32` writes all 50 tensors F32. The default qualified F16 policy stores
only `blla.l4.w` (the C_4 3×3 128→128 conv, 147,456 weights) as F16 and the
other 49 tensors F32: on four real crops, standard body-wide F16 (`--f16-body`)
and single-tensor F16 variants C_0/C_2/C_6/C_8/C_12 each dip below the strict
0.999 per-row stage gate somewhere (C_8 rows cos 0.9980, Gn_13 rows cos
0.9943/0.9986); `--f16-glob GLOB` and `--keep-f32 GLOB` let you measure other
policies without editing the converter.

## Use

The model is reached through the existing BLLA C ABI (no CLI OCR engine id and
no `model_mgr` alias: segmentation is not in the unified registry/auto-download
path):

```c
kraken_blla_context * ctx = kraken_blla_init("kraken-genizah-blla-f16.gguf", 4);
const char * json = kraken_blla_segment(ctx, rgb, w, h, 3, 0.30f, 0.50f);
/* or crispembed_blla_init / crispembed_blla_segment / crispembed_blla_heatmap */
```

`build/test-kraken-blla <model.gguf> <page.png> [--dump-heatmap out.bin]`
prints the baseline/region JSON; `build/test-kraken-blla-diff <model.gguf>
<reference.gguf> <page.png>` prints the stage table and class argmax gate.
`tools/dump_kraken_blla_reference.py` (needs kraken>=7) dumps the real
TorchVGSL intermediates; `tools/parity_kraken_blla_page.py` compares the
upstream full-page probability map and vectorized baselines with the native
JSON/heatmap; `tools/sweep_genizah_blla_quant.py` runs the diff sweep.

## Published GGUFs

Publication receipt: `tests/results/genizah-blla/20261231/publish.json`.
`cstr/kraken-genizah-blla-GGUF` on Hugging Face, revision
`9fadff2e87dddb73c500b6aee62ab1485c33eb3d` (public, Apache-2.0 with `LICENSE`,
`NOTICE`, `UPSTREAM.md` and `manifest.json`). Built from
`isaacmg/kraken-genizah-segmenter` revision
`0f58d3f88bd0c5a17a493ebd1dde2ba3712952ae` (`ktivseg_e10.safetensors`):

| File | Recipe | Bytes | SHA-256 |
|---|---|---:|---|
| `kraken-genizah-blla-f16.gguf` | converter default qualified F16 (49 F32 + `blla.l4.w` F16) | 4,751,200 | `e1b1e076e43094fb21518180eca3bb2db5e2210132bfaaf909032061d574bd11` |
| `kraken-genizah-blla-q8_0.gguf` | `crispembed-quantize ... q8_0` from F16 | 1,381,728 | `8729621e9bc4cda835742bd7b71ab8689fcbf7cc9a6cf466c02f30ca4f6c2af3` |

Uploaded private, read back and SHA-256 verified, made public, then anonymous
no-token resolve downloads matched the same digests. Re-running the Q8_0
command on the published F16 file reproduces the Q8_0 file byte-for-byte.
Q6_K was measured (comparable) and is not published; 4-bit recipes are not
recommended. There is no registry alias for this segmentation model.

## Evidence (31 December 2026 – 1 January 2027, local CPU)

### Stage-by-stage parity with real kraken 7

`tools/dump_kraken_blla_reference.py` ran the real `TorchVGSLModel` loaded by
kraken 7.0.3 (`kraken.models.load_models`) with forward hooks, capturing the
preprocessed `input_canvas` and every one of the 17 VGSL layer outputs (18
tensors; `stage-parity-{f32,f16}.txt`). Four real page crops from public-domain
Genizah manuscript scans (one 350×4385 strip and three 800×–900×full-height
crops, resized to 1800 px height by both pipelines) were used; a lossless PNG
decoded once with Pillow fed both pipelines so the comparison is not confounded
by JPEG decoder differences.

- **F32** (`ktivseg_e10-f32.gguf`): all 72 stage/crop checks PASS at
  `cos_min >= 0.9999999` (`cos_global` 1.0000000); worst absolute values grow
  from 1.2e-7 at `input_canvas` to 3.2e-3 at `L_14`; class argmax identical on
  every pixel (0/16,200; 0/36,000; 0/49,500; 0/41,850).
- **F16** (`ktivseg_e10-f16.gguf`, qualified policy): all 72 stage/crop checks
  PASS at `cos_min >= 0.9995027`, `cos_global` 1.0000000, class argmax 0 on
  every pixel. (Standard body-wide F16 and the single-tensor C_0/C_2/C_6/C_8/C_12
  F16 variants failed at least one crop, so they are not the qualified policy.)

### Real-page BLLA parity (full Genizah page)

Source: Wikimedia Commons
[File:Ms. Heb. e. 39.78b.jpg](https://commons.wikimedia.org/wiki/File:Ms._Heb._e._39.78b.jpg)
(Public domain on Wikimedia Commons; Bodleian Libraries, Oxford MS Heb. e. 39/12 fol. 78b, Cairo
Genizah piyyutim; 3293×4385 JPEG; source and hashes in
`tests/results/genizah-blla/20261231/page-source.json`). The parity input is a
lossless PNG decoded once from that JPEG so both pipelines see identical
pixels; a small 640×640 crop is committed at
`tests/data/genizah/ms_heb_e39_78b_crop.jpg` with its own README.

`tools/parity_kraken_blla_page.py` compared upstream kraken 7 `net.predict`
(probability map + vectorized baselines) with `build/test-kraken-blla` output
(nearest-upsampled probability map + native JSON):

| Model | Probability map vs upstream | Class argmax | Baselines / regions | Polyline dist median / mean / p95 |
|---|---|---|---|---|
| F32 | `cos_global` 1.0000000, `max_abs` 6.7e-6 | 0/2,431,800 | 23/23, 1/1 | 2.58 / 3.12 / 7.07 px |
| F16 | `cos_global` 1.0000000, `max_abs` 6.2e-4 | 0/2,431,800 | 23/23, 1/1 | 2.58 / 3.12 / 7.07 px |
| Q8_0 | `cos_global` 0.9999923, `max_abs` 0.114 | 64/2,431,800 (99.9974 %) | 23/23, 1/1 | 2.56 / 3.09 / 7.05 px |
| Q6_K | `cos_global` 0.9999944, `max_abs` 0.131 | 48/2,431,800 | 23/23, 1/1 | 2.53 / 3.09 / 7.09 px |

The native baseline/region vectorizer is the existing simplified CrispEmbed
implementation, not kraken's `segmentation.py` polygonization: it matched the
upstream line and region counts and a median 2.6 px polyline distance on this
page, but midpoint-within-25 px was 69.6 %, so individual baseline endpoints
and polygons can differ. The probability/class maps are exact (F32/F16). A
JPEG fed directly through `stb_image` differs from Pillow/libjpeg by up to
2/255 on a test strip (`input_canvas` `cos_min` 0.99996; dead-ReLU rows can
fail the strict row gate even though final class argmax matched 0/16,200).

### Quantization with crispembed-quantize

Built from the F16 GGUF and evaluated on four real crops (143,550 heatmap
pixels total) via `tools/sweep_genizah_blla_quant.py`
(`tests/results/genizah-blla/20261231/quant-sweep.json`):

| Recipe | Size | Actual tensors | Class-map argmax mismatches | Class-map agreement | Logits `cos_global` min | Stage rows failing 0.999 (per image) |
|---|---:|---|---:|---:|---:|---|
| F32 | 4.81 MB | 50 F32 | 0/143,550 | 1.000000 | 1.000000 | 0 |
| F16 | 4.53 MB | 49 F32 + 1 F16 | 0/143,550 | 1.000000 | 1.000000 | 0 |
| `q8_0` | 1.32 MB | 28 F32 + 22 Q8_0 | 12/143,550 | 0.999916 | 0.999991 | 13–15 |
| `q8_0` + head F32 | 1.32 MB | 29 F32 + 21 Q8_0 | 10/143,550 | 0.999930 | 0.999991 | 13–15 |
| `q6_k` | 1.17 MB | 28 F32 + 19 Q8_0 + 3 Q6_K | 9/143,550 | 0.999937 | 0.999979 | 13–15 |
| `q6_k` + head F32 | 1.17 MB | 29 F32 + 18 Q8_0 + 3 Q6_K | 10/143,550 | 0.999930 | 0.999979 | 13–15 |
| `q5_k` | 0.87 MB | 28 F32 + 19 Q5_0 + 3 Q5_K | 49/143,550 | 0.999659 | 0.999450 | 15 |
| `q5_0` | 0.87 MB | 28 F32 + 22 Q5_0 | 56/143,550 | 0.999610 | 0.999439 | 15 |
| `q4_k` | 0.72 MB | 28 F32 + 19 Q4_0 + 3 Q4_K | 123/143,550 | 0.999143 | 0.997643 | 15 |
| `q4_0` | 0.72 MB | 28 F32 + 22 Q4_0 | 115/143,550 | 0.999199 | 0.997214 | 15 |
| `iq4_nl` | 0.72 MB | 28 F32 + 22 IQ4_NL | 89/143,550 | 0.999380 | 0.998636 | 15 |
| `q4_k` + conv F32 + LSTM Q8_0 | 4.42 MB | 34 F32 + 16 Q8_0 | 3/143,550 | 0.999979 | 0.999995 | 6–7 |
| `q4_k` + conv F16 + LSTM Q8_0 | 2.29 MB | 28 F32 + 6 F16 + 16 Q8_0 | 3/143,550 | 0.999979 | 0.999995 | 6–9 |
| `q8_0` + LSTM F16 | 1.44 MB | 28 F32 + 16 F16 + 6 Q8_0 | 5/143,550 | 0.999965 | 0.999998 | 12–15 |

Tensor-precision notes: 1-D biases and GroupNorm gamma/beta always stay F32
(28 F32 tensors in every quantized file); `blla.l0.w` (row 147, not a multiple
of 32) also stays F32, and `blla.l16.w` is Q8_0 unless overridden F32.
K-quant requests hit the usual row alignment fallback: `q6_k` stores only the
three 256-aligned rows (`blla.l8.w`, `blla.l10.{fwd,bwd}.w_ih`) as Q6_K and the
other 19 matrices as Q8_0; `q5_k`/`q4_k` analogously store 3 K-quant + 19
Q4_0/Q5_0. Plain `q8_0` keeps all 23 weight matrices quantized (rows 32–2304
all 32-aligned). Per-tensor overrides: locking conv weights F32 and LSTM Q8_0
reduces mismatches to 3/143,550 at 4.42 MB; head-F32 and LSTM-F16 variants do
not beat plain Q8_0 enough to justify an extra recipe.

Recommendation: F16 is the reference; plain `q8_0` is the deployment quant
(1.32 MB, 99.9974 % class-map agreement on the full page, same 23 baselines and
geometry). `q6_k` measured slightly better (9 vs 12 crop mismatches, 48 vs 64
full-page) but is 3 Q6_K + 19 Q8_0 and only 0.15 MB smaller, so it is not
published. Any 4-bit recipe (49–123 crop mismatches; class maps changed on all
four crops) is not recommended; a 4-bit publication would need its own
baseline/segmentation quality gate.

### Other checks

- `tests/test_kraken_blla.cpp --unit` still passes; the synthetic parity test
  (`tests/test_kraken_blla_parity.py`) now also builds a 17-layer Genizah-like
  synthetic GGUF and a non-model-height image (96→64, Pillow LANCZOS width
  `int(w*64/96)`) and matches the NumPy reference at `cos=1.0000000`
  (`max_abs` 5.96e-8), proving the new preprocessing and topology offline.
- Full-page native timing on 4 CPU threads: 7.3 s for 3293×4385 → heatmap
  4×450×338 (F32; F16 7.3 s; Q8_0 5.5 s).
- `tests/test_genizah_blla.py`: offline converter/runtime/diff/tool/doc/results
  wiring checks.

## Open gates

- `views.py` multi-view test-time search (scale padding and 90/180/270°
  rotations) is pure Python-side geometry and is **not** ported; all evidence
  here is single-view. The upstream reported multi-view recognition CER gains
  are not reproduced.
- Native baseline/region vectorization is approximate relative to kraken's
  `segmentation.py` polygonization (line/region counts and median geometry
  match, but endpoints/polygons and midpoint matching differ; see 69.6 %
  midpoint-within-25 px). Porting upstream vectorization/polygonization would
  be a separate lane.
- JPEG inputs: `stb_image` and Pillow/libjpeg can decode the same JPEG
  differently by ±2/255; exact parity evidence uses PNG. A JPEG decoder
  alignment or tolerance policy is open.
- No segmentation ground-truth panel (baseline F1/IoU or KTIV/PageXML
  evaluation), no downstream recognition CER re-measurement, no hosted CI or
  WASM run.
- Quantized GGUFs are dequantized to F32 at load in `src/kraken_blla.cpp`
  (disk-size win only; no RAM/speed claim).
- `ktivseg_e03.safetensors` / `ktivseg_e09.safetensors` were not downloaded or
  converted; the converter is epoch-agnostic (same metadata/topology) but this
  is untested.
- No registry/auto-download alias: the segmentation model is only exposed via
  the C ABI and test binaries.
