# PyLaia HOME-Alcar medieval Latin line OCR

[Teklia/pylaia-home-alcar](https://huggingface.co/Teklia/pylaia-home-alcar)
(MIT, revision `6eb4072a2251b5c1dcce6641afe51b8c351fff86`) is a PyLaia
`LaiaCRNN` line recognizer for medieval Latin handwriting, trained on Himanis
(French) and HOME-Alcar (Latin). This page records the native ggml port: the
converter, the runtime, the wiring and the evidence gathered so far.

## Model

| Property | Value |
|---|---|
| Parameters | 5,355,794 (34 tensors in GGUF: 17 matrices + 17 biases/conv biases) |
| Line height | 128 px (grayscale, Pillow `convert("L")`, `ImageOps.invert`, `/255`) |
| Width | exact crop width; frames `T = floor(W/8)`, runtime cap `pylaia.max_width=4096` |
| Classes | 130 (class 0 = `<ctc>` blank, 128 = `<unk>`, 129 = `<space>`) |
| GGUF sizes | F32 21.4 MB, F16 10.7 MB, Q8_0 5.8 MB |
| Licence | MIT |
| Upstream files | `weights.ckpt` 42,863,420 B (Lightning legacy pickle), `model` archive (topology kwargs), `syms.txt` |

Topology read from the pinned `model` archive (PyLaia `LaiaCRNN` kwargs) and
mirrored in the runtime:

| Layer | Detail |
|---|---|
| Conv blocks ×4 | 3×3 Conv2d (bias-free) + BatchNorm2d (eps 1e-5, folded into conv) + LeakyReLU(0.01); channels 1→12→24→48→48; max-pool 2×2, 2×2, **none**, 2×2 (height 128→64→32→32→16; width `W→floor(W/2)→floor(W/4)→same→floor(W/8)`) |
| Sequencer | `ImagePoolingSequencer("none-16", columnwise)`: `[W/8, 16, 48]` permuted to `[16, 48, W/8]` and reshaped to frames `[W/8, 768]` with feature index `c*16 + h` |
| RNN | 3 stacked bidirectional LSTMs, 256 units per direction, PyTorch gate order i, f, g, o; input widths 768, 512, 512; layer output `concat(fwd, rev)` (512) |
| Head | linear 512→130, logits `[T, 130]` |

### Upstream preprocessing and decoding

- **Preprocessing** (`laia/data/transforms/vision/transforms.py` at PyLaia
  `b95fcbb`): PIL `convert("L")` (integer luma `(r*19595 + g*38470 + b*7471 + 0x8000) >> 16`
  for RGB), `ImageOps.invert` (`255 - gray`), aspect-preserving resize to height
  128 (`w*128//h`, Pillow LANCZOS) when the crop is not already 128 px tall, then
  float `/255`. HOME-Alcar line crops are already 128 px tall, so the parity and
  benchmark numbers exercise only the identity-resize path; the runtime carries
  a Pillow-12-compatible LANCZOS kernel (22-bit fixed-point, verified against
  PIL on synthetic crops) for other heights, with aspect width `round(w*128/h)`
  for downscales rather than Pillow thumbnail's two-step `reducing_gap` path.
- **Decode** (`laia/decoders/ctc_greedy_decoder.py` + `laia/callbacks/decode.py`):
  log-softmax, argmax, collapse consecutive repeats keeping the first timestep
  of each run, drop class 0, map `<space>` to `' '`, join with `""`, `strip()`.
  Confidence is the mean softmax probability of the kept characters at those
  first timesteps. Greedy CTC only; the optional external 6-gram character LM
  (`language_model.arpa.gz`) is not part of the decoder.
- **Width** has no padding: the graph is built for the exact crop width, `T`
  timesteps are kept (trailing columns beyond the last full pool window do not
  produce a timestep), matching upstream's single-image decode.

## Convert

```sh
python3 models/convert-pylaia-to-gguf.py --checkpoint weights.ckpt --model model \
  --syms syms.txt --output pylaia-home-alcar-f16.gguf --fp16
# optional PyTorch <-> native parity check on one line crop:
python3 models/convert-pylaia-to-gguf.py --checkpoint weights.ckpt --model model \
  --syms syms.txt --output pylaia-home-alcar-f16.gguf --fp16 \
  --parity-image line.png --pylaia-src ../PyLaia --crispembed build/crispembed --parity-json parity.json
```

The converter loads the legacy Lightning checkpoint through torch with a
`laia` stub unpickler (no PyLaia install), validates the `model` archive
topology, folds each eval-mode BatchNorm into its convolution, keeps PyTorch
C-order weights (ggml's `ne` order is the reverse of the numpy shape, so
`ne0 = in`), and stores `pylaia.alphabet`, `pylaia.line_height`,
`pylaia.height_after_conv`, `pylaia.width_stride`, `pylaia.max_width`,
`pylaia.num_classes`, `pylaia.blank_index`, `pylaia.space_index`,
`pylaia.conv_channels`, `pylaia.conv_pools`, `pylaia.rnn_layers` and
`pylaia.rnn_units` in GGUF metadata.

## Use

Engine id 30 (`--ocr-engine pylaia`, server route, `CRISPEMBED_OCR_ENGINE_PYLAIA`),
requires `CRISPEMBED_PYLAIA_OCR=1` and a line GGUF in `--ocr-rec`; detection is
the DBNet stage as for other line recognizers. The line recognizer is also
reached through the unified OCR model path (`-m pylaia-home-alcar-f16.gguf` or
its registry alias) and the C API (`crispembed_ocr_model_*`) by its GGUF
architecture `pylaia`.

```sh
CRISPEMBED_PYLAIA_OCR=1 build/crispembed --ocr-pipeline page.png \
  --ocr-engine pylaia --ocr-rec pylaia-home-alcar-f16.gguf
build/crispembed -m pylaia-home-alcar-f16 --ocr line.png
build/crispembed -m pylaia-home-alcar-q8_0 --ocr line.png
build/test-pylaia pylaia-home-alcar-f16.gguf line.png --bench
```

`CRISPEMBED_PYLAIA_BENCH=1` prints preprocess/graph/decode timings to stderr
(`--bench` on `test-pylaia` prints the same plus the line confidence). Registry
aliases `pylaia-home-alcar` (default, F16), `pylaia-home-alcar-f16` and
`pylaia-home-alcar-q8_0` resolve the pinned Hugging Face URLs
(`cstr/pylaia-home-alcar-GGUF` revision
`7d5bf46b4643ad32b74c01bd2395790d627f7a4b`) with SHA-256 pins in
`examples/cli/model_hashes.h`; the exact URLs, source revisions and digests are
in `tests/results/pylaia/20261231/publish.json`.

## Published GGUFs

`cstr/pylaia-home-alcar-GGUF` on Hugging Face, revision
`7d5bf46b4643ad32b74c01bd2395790d627f7a4b` (public, MIT with the upstream
PyLaia `LICENSE`, `NOTICE`, `UPSTREAM.md` and `manifest.json`). Built from
`Teklia/pylaia-home-alcar` revision
`6eb4072a2251b5c1dcce6641afe51b8c351fff86` (`weights.ckpt` 42,863,420 B) with
the converter in `models/convert-pylaia-to-gguf.py`:

```sh
python3 models/convert-pylaia-to-gguf.py --checkpoint weights.ckpt --model model \
  --syms syms.txt --output pylaia-home-alcar-f16.gguf --fp16
build/crispembed-quantize pylaia-home-alcar-f16.gguf pylaia-home-alcar-q8_0.gguf q8_0
```

| File | Recipe | Bytes | SHA-256 |
|---|---|---:|---|
| `pylaia-home-alcar-f16.gguf` | converter `--fp16` (biases F32) | 10,740,768 | `8a66bc1ae65f929f44bab304e57e59ba43fc5c6e2866ccbcac353ac118ab1f52` |
| `pylaia-home-alcar-q8_0.gguf` | plain `crispembed-quantize ... q8_0` from F16 | 5,763,232 | `d92a30970c93fb946422494412f8b7da6319dc63e5499f7e0cee37be9c667525` |

Re-running the quantize command on the published F16 file with a CPU Release
build reproduces the Q8_0 bytes byte-for-byte; both files were read back from
the Hub and SHA-256-verified after upload (private upload, readback, then
public flip, 1 January 2027; anonymous readback of the pinned revision also
matches). The F32 conversion and the reference archives are not published.
No 4-bit file is published: see the sweep below.

## Evidence (1 January 2027, local CPU)

### Step-by-step parity with crispembed-diff

`tools/dump_pylaia_reference.py` loads the real `LaiaCRNN` class from a pinned
PyLaia checkout (`b95fcbb`) with the checkpoint weights, installs forward hooks
on the real modules and writes 19 stage tensors plus `pylaia.decoded` /
`pylaia.confidence`: `input_image`, `conv{0,1,3}_act` (LeakyReLU output before
pool; block 2 has no pool), `conv{0..3}` (block outputs), `seq` (sequencer
frames), `rnn_l{0..2}_fwd`, `rnn_l{0..2}_rev`, `rnn_l{0..2}` and `logits`. The
per-layer bidirectional stages come from real single-direction `torch.nn.LSTM`
modules built from the checkpoint's own weights, asserted equal to the stacked
`model.rnn` output. `tests/test_pylaia_diff.cpp`
(`build/test-pylaia-diff model.gguf ref.gguf line.png`) compares every named
native stage through `crispembed_diff::Ref` and checks decoded text and logits
argmax; any stage below cos_min 0.999, text difference or argmax mismatch makes
it exit nonzero.

Committed fixture `tests/data/pylaia/line00.png` (HOME-Alcar test row 0, 900×128,
`tests/data/pylaia/fixture.json`):

- F32 GGUF (`stage-parity-f32.txt`): all 21 entries PASS at cos_min =
  cos_global = 1.0000000, norms identical; `input_image` max_abs 0 (bit-exact
  preprocessing), conv0 4.2e-6, seq 5.2e-7, rnn_l2 3.2e-6, logits 9.9e-5
  (rms 1.6e-5); decoded `pud Regniacum in Valle vi¬` equals the reference;
  0/112 argmax mismatches.
- F16 GGUF (`stage-parity-f16.txt`): all 21 entries PASS (min cos_min
  0.9997785 at conv3, logits cos_min 0.9999999 / cos_global 1.0000000, max_abs
  5.5e-2); text identical; 0/112 argmax mismatches.
- All 40 HOME-Alcar panel lines decode identically to the PyTorch reference
  with the native F16 GGUF (same JPEG pixels read through stb_image vs Pillow).

### Quantization with crispembed-quantize

Built from the F16 GGUF, evaluated on nine real HOME-Alcar lines (test rows
0–8 converted losslessly to PNG; Latin handwriting is itself the nine-line
stress set). References are actual PyTorch intermediates per line (19 stages,
1472 total timesteps). `tests/results/pylaia/20261231/quant-sweep.json`:

| Recipe | Size | Lines equal to ref | Logits argmax mismatches | logits cos_global min / mean | Stage rows below 0.999 (total) |
|---|---:|---:|---:|---|---:|
| F32 | 21.4 MB | 9/9 | 0/1472 | 1.000000 / 1.000000 | 0 |
| F16 | 10.7 MB | 9/9 | 0/1472 | 1.000000 / 1.000000 | 0 |
| `q8_0` | 5.8 MB | 9/9 | 4/1472 | 0.999994 / 0.999995 | 5 |
| `q6_k` | 4.5 MB | 8/9 | 14/1472 | 0.999856 / 0.999958 | 31 |
| `q5_k` | 3.8 MB | 7/9 | 21/1472 | 0.998897 / 0.999808 | 70 |
| `q4_k` | 3.1 MB | 5/9 | 30/1472 | 0.999442 / 0.999644 | 83 |
| `q4_0` | 3.1 MB | 3/9 | 38/1472 | 0.998682 / 0.999421 | 83 |
| `iq4_nl` | 3.1 MB | 6/9 | 32/1472 | 0.999120 / 0.999588 | 83 |
| `q5_0` | 3.8 MB | 6/9 | 30/1472 | 0.999008 / 0.999784 | 82 |
| `q4_k` + `linear.weight=q8_0` | 3.1 MB | 6/9 | 25/1472 | 0.999534 / 0.999721 | 83 |
| `q4_k` + `linear.weight=f16` | 3.2 MB | 6/9 | 27/1472 | 0.999534 / 0.999724 | 83 |
| `q4_k` + `rnn.blk.*.weight_*=q8_0` | 5.7 MB | 8/9 | 11/1472 | 0.999907 / 0.999919 | 5 |
| `q4_k` + `linear.weight=f16` + all RNN `=q8_0` | 5.8 MB | 8/9 | 5/1472 | 0.999995 / 0.999996 | 5 |
| `q6_k` + `linear.weight=f16` | 4.6 MB | 8/9 | 15/1472 | 0.999861 / 0.999964 | 31 |
| `q8_0` + `linear.weight=f16` | 5.8 MB | 8/9 | 5/1472 | 0.999995 / 0.999996 | 5 |

Tensor precision notes: the quantizer guards keep the four 3×3 conv weights
F16 and the 17 bias tensors F32. Every RNN/linear matrix is 256-aligned
(`ne0` 768, 512, 256 for the LSTM layers; 512 for the head), so `q8_0`, `q6_k`,
`q5_k`, `q4_k`, `q4_0`, `iq4_nl` and `q5_0` land as requested on all 13
matrices — no k-quant block fallback. The model is more quant-sensitive than
Waraqa: only plain `q8_0` keeps all nine stress-line texts identical to the
reference (it still changes 4/1472 argmax decisions). `linear.weight` is the
most sensitive single tensor (`q4_k` + `linear.weight=q8_0`: 5/9→6/9 lines,
30→25 argmax), then the RNN matrices: restoring all `rnn.blk.*.weight_*` to
Q8_0 on a Q4_K base gives 8/9 lines, 11/1472 argmax and logits cos_global min
0.999907 at 5.7 MB, still below plain Q8_0. Protecting the head on Q8_0 makes
the stress set worse (9/9→8/9), so no override beats plain `q8_0`. The
borderline line is line03 (`communiri. Actum anno Domini ...`); line04 is the
near-tie line for `q8_0` + head F16. Recommendation: publish F16 (reference)
and Q8_0 (conservative quant); keep 4-bit and Q6_K unpackaged until a larger
CER panel exists.

### Real handwritten Latin benchmark vs Kraken PP-OCRv6

40 test lines of `Teklia/HOME-Alcar-line` (MIT) — the identical lines used for
the Kraken PP-OCRv6 comparison in `tests/results/htr/kraken/20261231/bench-alcar40.json` —
decoded on CPU with `crispembed -m <gguf> --ocr line.jpg` (greedy CTC, no LM).
Normalisation: NFKC + lowercase; `cer_np`/`wer_np` additionally remove Unicode
P* punctuation from both strings; the ground truth's `¬` (U+00AC, the
HOME-Alcar line-continuation mark, which the model also emits) is removed
first. Per-line records: `tests/results/pylaia/20261231/bench-alcar40.json`
and `bench-alcar40-samples.json`; driver `tools/bench_pylaia_alcar40.py`.

| Model | Mean CER | Micro CER | Mean WER | WER micro | CER no-punct | WER no-punct | Seconds / 40 lines |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyLaia F32 | 0.0972 | 0.0840 | 0.2862 | 0.2563 | 0.0862 | 0.2089 | 4.5 |
| **PyLaia F16** (published) | 0.0977 | 0.0845 | 0.2862 | 0.2563 | 0.0868 | 0.2089 | 5.1 |
| PyLaia Q8_0 (published) | 0.0986 | 0.0849 | 0.2945 | 0.2620 | 0.0877 | 0.2172 | 2.9 |
| PyLaia Q6_K | 0.0986 | 0.0845 | 0.2945 | 0.2620 | 0.0877 | 0.2172 | 3.1 |
| PyLaia Q4_K | 0.0958 | 0.0836 | 0.2914 | 0.2676 | 0.0838 | 0.2043 | 2.8 |
| `kraken-ppocrv6-tiny` | 0.2565 | 0.2715 | 0.6974 | — | 0.2392 | 0.6590 | 6.6 |
| `kraken-ppocrv6-small` | 0.2397 | 0.2534 | 0.6563 | — | 0.2232 | 0.6001 | 28.7 |
| `kraken-ppocrv6-medium` | 0.2290 | 0.2407 | 0.6334 | — | 0.2139 | 0.5766 | 98.8 |

`lines_equal_to_f16` on the panel: F32 39/40, Q8_0 35/40, Q6_K 33/40, Q4_K
23/40 — the differences are near-tie tokens and do not move CER on 40 lines.
Honest limits: greedy CTC without the upstream 6-gram LM; the upstream README
reports 8.35% CER greedy and 7.85% with the LM over all 6,932 test lines of
HOME-Alcar, and our 40-line subset (micro CER 8.45% greedy) is consistent with
the no-LM figure — it is not a with-LM result. The panel is one medieval Latin
test subset (no sentence/domain variation beyond HOME-Alcar), the model was
trained on HOME-Alcar train + Himanis, and timing is a heavily shared host
(`crispembed -m` startup included; 4 threads). Kraken numbers are from the
earlier lane on the same lines and host method; WER micro was not recorded for
Kraken, and seconds are wall time for 40 CLI invocations.

### Other checks

- Synthetic GGUF contract cases in `tests/test_paddle_sequence.cpp`
  (`exercise_pylaia`): metadata, 4 conv blocks + 3 tiny BiLSTM layers, CTC
  single-character decode, UTF-8 byte length, confidence, per-character
  confidence, logits shape `W/8 x 3`, RGB path, resized off-height crop and
  timing. `build/test-paddle-sequence` passes.
- `build/test-pylaia` on the F16 GGUF with the real fixture decodes
  `pud Regniacum in Valle vi¬` in ~0.4 s (load + graph build + compute,
  4 threads); `CRISPEMBED_PYLAIA_BENCH=1` reports per-stage times.
- `tests/test_pylaia.py`: offline wiring checks (stage selectors, registry
  entries and pinned hashes, converter/runtime/diff contracts, publish record,
  fixture provenance, env docs).
- `tools/list_env_vars.py --write/--check/--presence` pass for
  `CRISPEMBED_PYLAIA_OCR` and `CRISPEMBED_PYLAIA_BENCH`.

## Open gates

- Hosted OCR consumer smoke (regression.yml full-cpu, run 53208973428, step 'OCR registry auto-download consumer smoke') covers
  `pylaia-home-alcar-q8_0`; the F16 aliases (`pylaia-home-alcar`,
  `pylaia-home-alcar-f16`) and a WASM/browser build remain open.
- The optional upstream 6-gram character language model (`language_model.arpa.gz`,
  19.66 MB ARPA) and PyLaia's lexicon-based beam/LM decoder are not ported;
  only greedy CTC is measured here (upstream 8.35% vs 7.85% with LM over 6,932
  test lines). A larger held-out CER panel and a with-LM comparison remain
  open.
- 4-bit and Q6_K recipes are not published: they change 1–4 of 9 stress-line
  texts. Any 4-bit publication needs its own CER panel (the 40-line panel is
  too small to separate them: Q4_K CER 0.0836 vs F16 0.0845).
- Arbitrary-height crops use a Pillow-LANCZOS-compatible resize with
  `round(w*128/h)` width; Pillow thumbnail's two-step `reducing_gap` path is
  not reproduced, and only height-128 crops (as distributed) have parity and
  benchmark evidence.
- The upstream page helper (line segmentation) is not part of this recognizer;
  callers supply the line crop (DBNet or another detector). Timing on a quiet
  host, multi-line batching and GPU/Metal are not implemented (CPU-only like
  the other line recognizers).
