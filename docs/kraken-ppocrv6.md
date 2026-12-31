# Kraken PP-OCRv6 multilingual line recognizers (named downloads)

Published GGUFs and registry aliases for the multilingual PP-OCRv6 CTC line
recognizers released for kraken by Benjamin Kiessling (ALMAnaCH, Inria Paris).
They read one line image (line height 96, 1,623 classes, 44 languages across 10
scripts: Latin, Hebrew, Arabic, Greek, Syriac, Cyrillic, Armenian, Georgian,
Ethiopic, Malayalam; handwritten and printed).

## Models and aliases

| Alias | File | Params | Size | Upstream |
|---|---|---:|---:|---|
| `kraken-ppocrv6-tiny` | `kraken-ppocrv6-tiny-f16.gguf` | ~0.69M | 1.7 MB | `small-models-for-glam/kraken-ppocrv6-tiny` (Zenodo 21788403) |
| `kraken-ppocrv6-small` | `kraken-ppocrv6-small-f16.gguf` | ~3.24M | 7.5 MB | `small-models-for-glam/kraken-ppocrv6-small` (Zenodo 21788405) |
| `kraken-ppocrv6-medium` | `kraken-ppocrv6-medium-f16.gguf` | ~15.92M | 34.7 MB | `small-models-for-glam/kraken-ppocrv6-medium` (Zenodo 21788410) |

Apache-2.0. Hosted at `cstr/kraken-ppocrv6-GGUF` revision
`5da1fff78ab01a0ef0a16e01108d9364b582f7a2`; SHA-256 pins are in
`examples/cli/model_hashes.h` (`tools/fetch_model_hashes.py`), provenance and
per-file hashes in `tests/results/htr/kraken/20261231/publish.json`.

## Use

```sh
build/crispembed -m kraken-ppocrv6-small --ocr line.png      # downloads and verifies
build/crispembed -m kraken-ppocrv6-medium --ocr line.png
# or a local conversion of the upstream safetensors:
python3 models/convert-ppocrv6-to-gguf.py --model-dir small.safetensors \
  --output kraken-ppocrv6-small-f16.gguf --source-repo small-models-for-glam/kraken-ppocrv6-small
```

The GGUF carries `ppocrv6.source_format=kraken`, `input_height=96`, 1,623 classes;
the runtime dispatches the Kraken preprocessing (RGB `tensor_invert`, dynamic
height, `CRISPEMBED_PPOCRV6_KRAKEN_PAD_X`, opt-out `CRISPEMBED_PPOCRV6_KRAKEN=0`).
For pages, pair with a PP-OCRv6/DBNet detector or Kraken BLLA line finding.

## Parity evidence (2026-12-25, unchanged)

From `tests/test_ppocrv6_kraken.py` against an unfused NumPy reference of
`mittagessen/kraken`: real `kraken-ppocrv6-tiny` F32 `logits_cos=1.000000`,
`max_abs=5.579e-05`, F16 `cos=0.999962`; real `kraken-ppocrv6-small` F32
`cos=1.000000`, F16 `cos=0.999999`; both F16 GGUFs decode a rendered Latin line
(`In principio erat uerbum`) verbatim in scalar and batch modes.

## Real-handwriting line benchmark (2026-12-31)

40 test lines of `Teklia/HOME-Alcar-line` (MIT; medieval Latin manuscript lines
with diplomatic transcriptions), decoded on CPU with the native runtime on this
host (`crispembed -m <gguf> --ocr line.jpg`). Normalisation: NFKC + lowercase;
`cer_np`/`wer_np` additionally strip punctuation; the ground truth's `¬` is
removed. Full data: `tests/results/htr/kraken/20261231/bench-alcar40.json`.

| Alias | Mean CER | Micro CER | Mean WER | CER no-punct | WER no-punct | Seconds / 40 lines |
|---|---:|---:|---:|---:|---:|---:|
| `kraken-ppocrv6-tiny` | 0.2565 | 0.2715 | 0.6974 | 0.2392 | 0.6590 | 6.6 |
| `kraken-ppocrv6-small` | 0.2397 | 0.2534 | 0.6563 | 0.2232 | 0.6001 | 28.7 |
| `kraken-ppocrv6-medium` | 0.2290 | 0.2407 | 0.6334 | 0.2139 | 0.5766 | 98.8 |

Limits: 40 lines from one medieval Latin benchmark, greedy CTC with no language
model or beam rescoring, medieval abbreviations and domain shift from the
training mix; not comparable to the upstream mixed-test figures (Latin 9.12%,
Hebrew 6.50%, Arabic 13.63% on Zenodo 21788405). No quantization is published for
these models; quantize with `crispembed-quantize` and re-run this panel before
trusting a quantized file.
