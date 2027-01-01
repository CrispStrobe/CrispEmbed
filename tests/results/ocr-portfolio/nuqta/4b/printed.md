# Nuqta 4B printed line and grouped recurrence

This tests the original 4B model and one part of a native decoder.
The [profile](profile.json) pins both original weight files. The main
file contains 745 BF16 tensors with 4,754,234,880 parameters and tied
embeddings. The separate multi-token prediction file contributes 15
tensors, excluded from the decoder. The two headers (92,336 and 1,632
bytes) gave the same inventory as the complete files. The full run
also verified the payload hashes.

The model has 24 vision blocks and 34 decoder layers. Full attention
runs at zero-based layers 3, 7, 11, 15, 16, 20, 24, 28, 32 and 33. The
other 24 layers use 32 value heads with 16 key heads. The two sizes
have different tokenizer pins. For each, the C++ tokenizer passed 256
prompt lengths, 14 texts and 492 decoding cases and rejected a changed
file and the other profile. This checks the single transcription prompt.
The invoice IDs in the tokenizer controls come from the 0.8B fixture.

## Original model

The [capture](printed-capture.json) uses the [printed crop](../../../../regression/images/cc0/arabic_printed_line.png)
and [independent label](../08b/panel-truth.json). The prepared image
was 119 × 29 pixels. The processor produced an 8 × 34 patch grid and
114 prompt tokens. Both the author's BF16 backend and the F32 eager
control generated `أبجدية عربية` exactly (12 NFC characters, zero edits).
They agreed on all six IDs including EOS. Turning off oneDNN and
chunking the vision patch projection in separate F32 runs preserved
the IDs. The original cached and fresh-prefix logits differed by at
most 0.00001669 and gave the same next token.

The Python dumper recorded 2,723 arrays, including generated score
rows through EOS. The GGUF readback matched all 2,721 exported arrays.
The remaining two were the control ID arrays checked in the NPZ.

## Native recurrent core

The [results](grouped-result.json) cover the portable CPU probe at
`c5da8d9bb`. The smaller diagnostic GGUF holds 552 arrays. Each of the
24 layers gets the original QKV, Z, A and B projection outputs for
each phase. The probe checks the gated normalized values and both
states at prefill and at the first cached token. A fresh full prefix
adds one value check per layer. Each of the 168 comparisons per mode
requires minimum row cosine ≥ 0.99999 and maximum absolute error ≤ 0.002.
Disabling grouped heads had to reject the operation for every layer.

Both modes passed 168 of 168 checks with zero negative rows. The
smallest row cosine was above 0.999999998. The largest error was
0.00001049 at layer 31 in the normalized values on prefill and on the
fresh prefix. The following maxima are for the cached step only.

| Cache source | Convolution history | Recurrent state | Normalized values |
|---|---:|---:|---:|
| Original | 0 | 4.77 × 10⁻⁷ | 1.43 × 10⁻⁶ |
| Native prefill | 0 | 1.67 × 10⁻⁶ | 1.43 × 10⁻⁶ |

This isolates cache propagation within one layer over one step.
The probe cannot establish native 4B text accuracy. It bypasses the
vision stack, embeddings, learned input and output projections, full
attention and final logits. It gives no evidence for a 4B precision
override or promotion of the desktop GGUF pair.

## Repeatability

A second CPU job copied the weights to the worker's local disk before
running the same capture and rebuilding the probe. Both workers reported
Intel Xeon at 2.20 GHz with four CPUs. All 2,723 original array hashes,
552 grouped tensor hashes and 336 native output hashes matched. The
capture, full comparison report and three diff logs were byte-identical.
The compact reports differed only in the probe binary digest. The first
digest is in [the results](grouped-result.json). The second was
`69f6e6d599e56d4eda4d295c43cc005cc0c906ceaebb421aa7cc1524261d5049`.
This repeat covers the same image and CPU family.

## Replay

Use the [original checkpoint](https://huggingface.co/SalahALHaismawi/Nuqta-Arabic-OCR-4B/tree/fc8aea831e4280bbe6bd34418ad7d4bcd321e516)
and the [author's preprocessing and backend](https://github.com/SalahAlHaismawi/nuqta-ocr/tree/9274f2a9b2aa95cb99bb1e7b4d4cc0de90a277c6).
Set `MODEL` to the original snapshot, `UPSTREAM` to that source checkout
and `OUT` to a new directory outside the repository. Use the versions
in [the capture](printed-capture.json) with four CPU threads. The
diagnostic uses the ggml pin `1954f130d2ba20a40cd026b321edb61603b67906`.

```bash
set -euo pipefail
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT"
python3 tools/nuqta_ocr_4b.py "$MODEL" > "$OUT/profile.json"
g++ -std=c++17 -O2 -Isrc -Iggml/include tests/test_nuqta_ocr_tokenizer.cpp -o "$OUT/tokenizer"
python3 tools/nuqta_ocr_tokenizer_test.py "$OUT/tokenizer" "$MODEL/tokenizer.json" --4b
dir="$OUT/printed"
python3 tools/nuqta_ocr_dump.py "$MODEL" "$UPSTREAM/src/nuqta" \
  tests/regression/images/cc0/arabic_printed_line.png "$dir" --4b
python3 tools/nuqta_ocr_verify.py "$dir" --4b
python3 tools/nuqta_ocr_grouped.py "$MODEL" "$dir"
bash tools/nuqta_ocr_probe_build.sh "$OUT/build" --grouped-only
export CRISPEMBED_QWEN35_OCR=1
unset CRISPEMBED_MEDUSA_HTR CRISPEMBED_LECTOR_OCR
probe="$OUT/build/test-nuqta-ocr-grouped"
CRISPEMBED_QWEN35_GDN_GROUPED_HEADS=0 "$probe" "$dir/grouped.gguf" \
  --expect-disabled > "$dir/disabled.diff"
for mode in original carry; do
  mkdir "$dir/$mode"
  CRISPEMBED_QWEN35_GDN_GROUPED_HEADS=1 CRISPEMBED_DIFF_DUMP_DIR="$dir/$mode" \
    "$probe" "$dir/grouped.gguf" "--$mode" > "$dir/$mode.diff" || test $? = 1
done
python3 tools/nuqta_ocr_grouped_report.py "$dir" > "$dir/grouped-report.json"
cp "$OUT/profile.json" "$dir/profile.json"
python3 tools/nuqta_ocr_grouped_summary.py "$dir" "$probe" > "$OUT/grouped-result.json"
```

`nuqta_ocr_4b.py --headers-only` can check the architecture without
model allocation. It reads `model.safetensors.header` and
`mtp.safetensors.header`, consisting of the initial eight-byte length
plus the stated number of JSON bytes, alongside the pinned configuration
and tokenizer files. Payload verification is explicitly false in that
mode. Both complete files are mandatory for the original capture.

The [grouped reference](../../../../../tools/nuqta_ocr_grouped.py)
reads the original convolution, decay, bias and normalization weights
per layer. The [native probe](../../../../../tests/test_nuqta_ocr_grouped.cpp)
compares normalized gated values, convolution history and recurrent state
at prefill and the first cached step. It compares normalized gated
values again on an independent full-prefix forward. The original
cache mode starts each cached call from the corresponding Transformers
state. The carry mode uses the native prefill state for that layer.
Both use original inputs to each layer. Fresh-prefix raw outputs must
match byte for byte between runs. The [report](../../../../../tools/nuqta_ocr_grouped_report.py)
recomputes the numerical checks from the raw arrays, including one
cosine for each contiguous last-axis row. The [summary tool](../../../../../tools/nuqta_ocr_grouped_summary.py)
checks those results against the diff logs and preserves the worst
absolute error and minimum row cosine separately for each group.
The C++ probe returns 1 on a strict failure and 2 on an incomplete
run. The replay keeps numerical failures for inspection. Check both
summaries in the diff files. Disabled-mode refusal is a separate control.
