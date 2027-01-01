# Nuqta 0.8B original and native CPU comparison

The [synthetic invoice](invoice.png) is one development crop. The
[original model](https://huggingface.co/SalahALHaismawi/Nuqta-Arabic-OCR-0.8B/tree/a82bd43ace70f6bc3139a65e671541b6245a7ca6)
and [author's backend](https://github.com/SalahAlHaismawi/nuqta-ocr/tree/9274f2a9b2aa95cb99bb1e7b4d4cc0de90a277c6/src/nuqta)
produced the same 29 IDs through EOS in BF16 and eager F32 on CPU. The
[original receipt](invoice-capture.json) includes the pins, prompt and IDs.
Every tested native variant reproduced the same IDs and stop token 248046.
The decoded text was

> فاتورة رقم ٥٧٨٩ بتاريخ ١٤ مارس ٢٠٢٥

The diagnostic replays prepared RGB and the original prompt IDs. Native
CrispEmbed computes the patch grid, normalized patches, modality mask,
positions, 12 vision blocks, merger, tied embedding and head, and all 26
decoder layers. This bypasses native file loading, page preparation,
tokenization and detokenization. The earlier [worker test](native-cpu.json)
covers a separate llama.cpp runtime. The test GGUF has no tokenizer or
prediction block. Neither the test format nor its precision settings are
registered for release.

## What passed

The [diff receipt](invoice-diff.json) records 292 comparisons per variant
including prefill, a cached step, fresh full-prefix replay, and each
generated position and vocabulary score row. The original archive had
2,167 NPZ entries and 2,165 GGUF tensors. The two additional arrays were
backend-control ID sequences. Every GGUF tensor was read back against
its NPZ array. The decoder tests compare the native block outputs and
caches. Individual projection hooks are available for localization and
are outside the 292 comparisons. Twelve separate first-layer recurrence
checks passed including reset. Repeating the four baselines preserved all
comparison and decision rows.

The first strict failure in F32 and F16 was the last vision block's MLP
up projection. At row 101, F32 absolute error reached 0.002617 in the up
projection and activation and 0.011993 in the down projection and block
output. The fixed 0.002 gate failed four times. All four passed the
existing [per-stage CPU allowance](../../../../../tests/qwen35_parity.h)
derived from the F32 original with oneDNN disabled. No thresholds changed.
The first 41 measurements were identical when injecting the original
merger output. Embedding error then fell to zero and prefill logit error
fell from 0.00002861 to 0.00002384. The untouched baseline was retained.

## Precision experiment

Each trial starts from the F16 conversion of the pinned original. The
standard Q4_K run already stores 50 matrices in Q8_0 and three in F16.
The minima below use the original history through EOS. The F32 and F16
minima round to one in the comparator. All figures describe this crop.
The size column is the test GGUF alone.

| Storage or single change to Q4_K | Changed tensors | MB | Minimum score cosine | Strict failures |
|---|---:|---:|---:|---:|
| F32 | — | 3558.8 | 1.000000 | 4 |
| F16 | — | 1780.7 | 1.000000 | 4 |
| Q8_0 | — | 960.1 | 0.999597 | 254 |
| Q4_K | — | 692.9 | 0.967956 | 254 |
| Vision positions to F16 | 1 | 694.6 | 0.968027 | 252 |
| Tied embedding and head to F16 | 1 | 931.3 | 0.967969 | 253 |
| Merger to F16 | 0 | 692.9 | 0.967956 | 254 |
| Recurrent QKV to Q8_0 | 18 | 749.5 | 0.962945 | 254 |
| FFN down to Q8_0 | 26 | 740.6 | 0.973779 | 254 |
| Full-attention projections to Q8_0 | 32 | 722.3 | 0.979664 | 254 |

The first strict Q4_K error occurred at the vision position embedding.
Restoring it moved the first failure to vision block zero and barely
changed the worst score. The merger override produced the identical file
because the quantizer protects its weights. Restoring full attention
improved the minimum most, for an additional 29,360,128 bytes. This
candidate needs independent page, numeric-field, diacritic and latency
checks. There was no text improvement on this crop. No recipe was selected.

## Replay on a Linux CPU worker

Use the dependency versions in the capture receipt. Set `MODEL` to the
pinned original snapshot, `UPSTREAM` to the author's pinned checkout and
`OUT` to a new directory outside the repository. Use the repository ggml
submodule pin. The diagnostic materializes matrices in F32. Allow memory
for both the reference and the weights.

```bash
set -euo pipefail
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
export CRISPEMBED_QWEN35_OCR=1 CRISPEMBED_QWEN35_QUANT=1 CRISPEMBED_QWEN35_WEIGHT_CACHE=1
mkdir -p "$OUT/raw"
bash tools/nuqta_ocr_probe_build.sh "$OUT/build"
python3 tools/nuqta_ocr_dump.py "$MODEL" "$UPSTREAM/src/nuqta" \
  tests/results/ocr-portfolio/nuqta/08b/invoice.png "$OUT/invoice"
python3 tools/nuqta_ocr_verify.py "$OUT/invoice"
ref="$OUT/invoice/official-delta.gguf"
CRISPEMBED_DIFF_DUMP_DIR="$OUT/raw" "$OUT/build/test-qwen35-delta" "$ref"
for kind in f32 f16; do
  python3 tools/nuqta_ocr_convert.py "$MODEL" "$OUT/$kind.gguf" "$kind" > "$OUT/$kind.json"
done
for kind in q8_0 q4_k; do
  "$OUT/build/crispembed-quantize" "$OUT/f16.gguf" "$OUT/$kind.gguf" "$kind"
done
"$OUT/build/crispembed-quantize" "$OUT/f16.gguf" "$OUT/attn.gguf" q4_k --threads 2 \
  --tensor-type 'l.layers.*.self_attn.*_proj.weight=q8_0'
for kind in f32 f16 q8_0 q4_k attn; do
  precision=$kind
  if [[ $kind == attn ]]; then precision=q4_k; fi
  "$OUT/build/test-nuqta-ocr-diff" "$OUT/$kind.gguf" "$ref" > "$OUT/$kind.diff" || test $? = 1
  python3 tools/nuqta_ocr_report.py "$OUT/invoice/capture.json" "$OUT/$kind.diff" "$precision"
done
```

The native diagnostic exits 1 on any strict failure and 2 on incomplete
input or execution. The report requires a complete trace. Inspect its
strict, calibrated, generation and logit results separately. The optional
`--prefill` and `--inject-merger` arguments produce partial traces.
For the other trials replace the attention rule with a single
`override` from the receipt. Inspect the resulting storage types.
A compact saved capture can recover its missing NPZ using
`nuqta_ocr_verify.py DIRECTORY --restore` after decompressing the GGUF.
Recovery verifies the original NPZ SHA-256 before publishing the file.
