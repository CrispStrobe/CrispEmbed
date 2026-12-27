# Nuqta 0.8B recurrent states through EOS

**Keep the single-matrix F16 variant experimental.** Its improvement
in the first recurrent layer continued well past the first generated
token. The effect was smaller in later layers. Across five crops the
change cost 8.625 MiB and corrected no text.

## What was measured

The [results](history.json) cover the [previous four crops](panel.md)
and a [two-line shipping example](shipping.png) rendered in DejaVu Sans
with a [separate label](shipping.txt). All five are development controls.
The new input has two identifiers and two dates in Arabic script.
The measured source is the [original checkpoint](invoice-capture.json).
The isolated reader at `047070f22` uses an Intel Xeon CPU reporting
2.20 GHz with four CPU threads. The hosted build passed the tokenizer
test with 256 prompts, 14 texts, 492 sequences and the modified-file
rejection control. All four GGUF hashes matched the
[earlier isolation trial](isolation.json). Library versions are in
the results. The four repeated inputs reproduced the earlier original
IDs and text even with a different PyTorch build.

The [dumper](../../../../../tools/nuqta_ocr_history.py) snapshots layers
0, 1 and 23 during the original scored F32 generation. It copies states
before the next forward can mutate them. Step 0 is prefill. Step *i*
has consumed exactly *i* original generated IDs and precedes decision
*i*. The last state precedes EOS. EOS itself is never supplied as input.
The history GGUF includes the paired reference hash and a digest per
state. Wrong reference, wrong length and changed tensor bytes were
rejected in small reader controls. A miniature 26-layer model produced
27 distinct snapshots in nine steps before running the full checkpoint.

The native reader starts from the PNG and checks RGB and prompt IDs.
After any split it continues the comparison on the original prefix
and finishes independent greedy decoding on a separate cache. There
were no splits. The [report](../../../../../tools/nuqta_ocr_history_report.py)
checks the raw arrays against the logs. The original and native prefill
and first continuation each matched their own existing cache taps
exactly. All 15 runs had complete coverage. A second read of all logs
checked strict verdicts using F32 threshold rounding and matched each
manifest to its original captures and selected weight files.

## Recurrent results

Each variant had 144 decisions including five prefill steps. Each
monitored layer contributed 284,672 continuation rows over 139 steps.
The two mixed variants are `attn` and `first` from the
[single-matrix comparison](isolation.md#testing-a-single-recurrent-matrix).
The only change was `l.layers.0.linear_attn.in_proj_qkv.weight` from Q4_K
to F16. These are counts of negative-cosine rows and the minimum
whole-state cosine over the continuation steps.

| Layer | Negative rows, attn → first | Steps with negative rows, attn → first | Minimum global cosine, attn → first |
|---|---:|---:|---:|
| 0 | 1,084 → 28 | 138 → 25 | 0.998601 → 0.999917 |
| 1 | 3,701 → 3,401 | 139 → 139 | 0.980268 → 0.980896 |
| 23 | 1,322 → 1,296 | 138 → 138 | 0.987725 → 0.987866 |

At layer 0 the largest share of reference energy in negative rows fell
from 5.28e-5 to 2.05e-8. Individual rows still reached cosine −0.99876.
Layer 23 had more negative rows on shipping (454 → 460) and digits
(249 → 250). Restoring layer 0 alone leaves a large layer 1 difference.
Measure the layer 1 projection on identical inputs before considering
another precision change.

## Decisions and transcription

| Crop | Decisions | Layer 0 negative rows, attn → first | Minimum score cosine, attn → first | Worst step in both |
|---|---:|---:|---:|---:|
| Printed line | 6 | 50 → 1 | 0.983622 → 0.984924 | 1 |
| Diacritics | 19 | 174 → 5 | 0.970044 → 0.970216 | 15 |
| File number | 29 | 210 → 6 | 0.976034 → 0.976245 | 25 |
| Invoice | 29 | 210 → 5 | 0.979664 → 0.979134 | 0 |
| Shipping | 61 | 440 → 11 | 0.974395 → 0.975238 | 27 |

All five BF16 originals matched the F32 originals. All native variants
matched every original greedy ID through EOS. The F32 minimum score
cosine rounded to 1.0 in the probe. Both mixed variants cleared the
0.94 Q4_K score threshold on each crop. Four minima rose and one fell.
All runs preserved the decimal digits and combining marks. Against
the NFC labels there were two edits in 187 characters. The marked
line substituted ت for ث. The two-line example substituted a space
for the newline. This tiny set gives no independent page quality estimate.

Per variant, the reader performed 1,458 ordinary comparisons and 432
history comparisons. F32 passed all 432 state checks. Its worst
continuation row cosine was 0.99999724 and maximum absolute error was
9.54e-6. All 19 ordinary strict F32 failures were in vision block 11.
Six remained after calibration, two each on printed, file number and
invoice. Each mixed variant failed 1,269 ordinary checks and all 432
state checks under the strict F32 criteria. These failures remain
visible even where the score and decoding checks passed. The separate
[patch control](patch.md) addresses the earliest measured difference.

No runtime path, precision default or desktop model pair changed.
A separate 4B original capture, independent document tests and the
remaining F32 vision failures are still open.

## Replay

Use the original revision, processor checkout and variable definitions
from the [invoice control](invoice.md#replay-on-a-linux-cpu-worker).
Start with an empty `OUT`. The [weight hashes](isolation.json) must
match before comparing the two mixed variants. The lower-precision
variant uses Q4_K with Q8_0 full-attention projections. The other
restores one recurrent matrix to F16. Follow the same quantizer
exclusions as in [the earlier trial](isolation.md). The ggml pin is
`1954f130d2ba20a40cd026b321edb61603b67906`.

```bash
set -euo pipefail
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CRISPEMBED_QWEN35_OCR=1 CRISPEMBED_QWEN35_QUANT=1 CRISPEMBED_QWEN35_WEIGHT_CACHE=1
unset CRISPEMBED_QWEN35_VISION_PRECISE_ATTN CRISPEMBED_QWEN35_VISION_CASCADE_NORM
panel=tests/results/ocr-portfolio/nuqta/08b
bash tools/nuqta_ocr_probe_build.sh "$OUT/build"
python3 tools/nuqta_ocr_tokenizer_test.py "$OUT/build/test-nuqta-ocr-tokenizer" "$MODEL/tokenizer.json"
for kind in f32 f16; do
  python3 tools/nuqta_ocr_convert.py "$MODEL" "$OUT/$kind.gguf" "$kind" > "$OUT/$kind.json"
done
for kind in attn first; do
  args=(--tensor-type 'l.layers.*.self_attn.*_proj.weight=q8_0')
  if [[ $kind == first ]]; then
    args+=(--tensor-type 'l.layers.0.linear_attn.in_proj_qkv.weight=f16')
  fi
  "$OUT/build/crispembed-quantize" "$OUT/f16.gguf" "$OUT/$kind.gguf" q4_k --threads 2 "${args[@]}"
done
(cd "$OUT" && sha256sum f32.gguf f16.gguf attn.gguf first.gguf)
for name in marks digits shipping printed invoice; do
  image="$panel/$name.png"
  if [[ $name == printed ]]; then image=tests/regression/images/cc0/arabic_printed_line.png; fi
  limit=64
  if [[ $name == shipping ]]; then limit=96; fi
  dir="$OUT/$name"
  python3 tools/nuqta_ocr_history.py "$MODEL" "$UPSTREAM/src/nuqta" "$image" "$dir" --limit "$limit"
  python3 tools/nuqta_ocr_verify.py "$dir"
  for kind in f32 attn first; do
    raw="$OUT/raw/$name-$kind"
    mkdir -p "$raw"
    CRISPEMBED_DIFF_DUMP_DIR="$raw" "$OUT/build/test-nuqta-ocr-diff" \
      "$OUT/$kind.gguf" "$dir/official-delta.gguf" --history "$dir/history.gguf" \
      "$MODEL/tokenizer.json" "$image" > "$dir/$kind.diff" 2>&1 || test $? = 1
    precision=q4_k
    if [[ $kind == f32 ]]; then precision=f32; fi
    python3 tools/nuqta_ocr_history_report.py "$dir" "$MODEL" "$dir/$kind.diff" "$raw" "$precision" \
      > "$dir/$kind.json"
  done
done
```

The optional history mode leaves the existing `234 + 2N` comparisons
intact. It adds `3N` state comparisons. Exit 1 indicates at least one
strict failure. Exit 2 means the run is incomplete. Only complete
logs with a verified sidecar and matching raw dumps are evidence.
Strict acceptance requires minimum row cosine at least 0.99999 and
maximum absolute error at most 0.002. CPU calibration on named stages
does not relax these history limits. Each state contains 16 heads
with 128 contiguous rows of 128 floats. `negative` counts observations
of rows with cosine below zero across all continuation steps.
The same row can contribute at multiple steps. `max_negative_energy`
is the maximum fraction of squared reference norm in those rows
at a single continuation step. The peak step, norms and mean absolute
error refer to the step with the largest absolute element error.
The native digest covers a sorted JSON mapping of state names to raw
F32 SHA-256 digests. Log hashes include timing and memory readings.
