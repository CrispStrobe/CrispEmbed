# Nuqta on an unseen two-column Arabic form

The delivery register is a synthetic holdout. Its eight lines, five
label–number pairs, dimensions and two reading orders were frozen before
inference. The page has a title, two labeled columns with two rows each,
and a total. It tests table reading order and association of numbers with
their labels. It supplies no accuracy evidence for handwriting or
historical scans.

The published Nuqta readers received the 1248 × 1824 page after the
author's 2.4 MP preparation. The original PyTorch and experimental
CrispEmbed probes used the complete 416 × 608 downsample of the same
layout, which gives 988 raw patches and fits the probe's 1,024 limit.
Tesseract received frozen PNGs at both sizes. All CPU inference ran
remotely. The published worker ran with one thread. The native and
original reference jobs used four threads.

Scores retain line breaks and punctuation after NFC normalization. The
column-first reference reads the entire right column before the left.
The row-first reference reads right to left within each row. The
label–number score counts each exact pair once and accepts either order.
The line score requires a separate complete output line.


## Published readers

The pinned Q4_K_M decoding files and F16 projectors completed both
resolutions on one Colab CPU thread. The two sizes returned exactly the
same visible text at both resolutions, in row-first order with the seven
line boundaries replaced with spaces. All five label–number pairs
were present. The whole-page result was 7 character edits with the
row-first reference and 27 with the column-first reference, both out of
64 reference characters.

| Raster | System Tesseract automatic page | Published 0.8B time | Published 4B time |
|---|---|---:|---:|
| 1248 × 1824 | Empty output | 306.4 s | 1127.2 s |
| 416 × 608 | 38 edits by column, 45 by row, 0 exact label–number pairs | 28.5 s | 111.0 s |

A separate Tesseract pass with the supplied line boxes completed both
rasters. It correctly read three individual heading lines at each size
and scored 23 and 26 character edits respectively at the full and
bounded raster. The line boxes supplied the true column-first order.
These individual cold timings include model loading.

## Original 4B reference

On the bounded raster the pinned BF16 and eager F32 source matched all
38 token decisions through EOS exactly and returned the same text as the
published readers. The capture verified 2,785 F32 GGUF taps and 2,787
typed NPZ arrays. The oneDNN and other control results are in the original
capture manifest.

## Native F16 comparison on the bounded whole page

Kaggle replayed the same binary, F16 checkpoint and verified reference
with default arithmetic and with precise vision normalization. Both
matched the prepared pixels, all 293 prompt tokens and all 38 original
token decisions through EOS. The transcripts were identical to the
original model's. Each run covered 378 comparisons.

| Measurement | Default | Precise normalization |
|---|---:|---:|
| Strict failures | 75 | 31 |
| Calibrated failures | 70 | 16 |
| Vision layer 22 maximum absolute error | 0.008885 | 0.006409 |
| Vision layer 23 maximum absolute error | 0.878052 | 0.290283 |
| Vision merger maximum absolute error | 0.00018668 | 0.00009561 |
| Maximum score error | 0.00046122 | 0.00011778 |
| Cold wall time | 1475.5 s | 1331.3 s |
| Peak RSS | 16.99 GiB | 16.63 GiB |

Precise normalization brought layer 23 under this input's original
CPU calibration limit of 0.341844. The layer 22 result still exceeded
0.006349. Both runs first exceeded the strict limit at layer 10.
The remaining failures extend into decoder hidden states and KV
cache. Keep precise normalization in the diagnostic until further
work explains those differences. The full-resolution results above
measure the published pairs. The F16 native parity result applies to
the lower-resolution input.

## Reproduction

The [fixture manifest](fixtures/truth.json) records the font hash,
placement and image digests. `freeze.py` regenerates both PNGs with
Pillow, RAQM shaping and DejaVu Sans. Use the same [original source
and dependency pins](../printed.md) as the crop controls.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
page=tests/results/ocr-portfolio/nuqta/4b/delivery-page
python3 tools/nuqta_ocr_dump.py "$MODEL" "$UPSTREAM/src/nuqta" "$page/fixtures/bounded.png" "$OUT/page" --4b --limit 128
python3 tools/nuqta_ocr_verify.py "$OUT/page" --4b
```

The [source-capture receipt](source-capture.json) pins the prepared
image and reference files. The [runtime receipt](shipping.json) stores
the full texts, fail/empty results, numerical fields and alternate
order scores.

For the [native replay receipt](native.json), build and convert with the
[F16 instructions](../full-decoder.md#replay). Use the `prepared.png`
from this source capture as the input. Run the F16 native command
twice with the following switch and retain both verified logs.

```bash
for norm in 0 1; do
  CRISPEMBED_QWEN35_VISION_PRECISE_NORM=$norm \
    "$OUT/build/test-nuqta-ocr-diff" "$OUT/f16.gguf" "$OUT/page/official-delta.gguf" \
    --png "$MODEL/tokenizer.json" "$OUT/page/prepared.png" > "$OUT/page/norm-$norm.diff" || test $? = 1
  python3 tools/nuqta_ocr_report.py "$OUT/page/capture.json" "$OUT/page/norm-$norm.diff" f16 --4b
done
```
