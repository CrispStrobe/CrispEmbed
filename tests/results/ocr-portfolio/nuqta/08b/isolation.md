# Nuqta 0.8B vision replay and recurrent precision

The [results](isolation.json) use the diagnostic at `6c43e601c` and the
[earlier PNG panel](panel.md) with its exact checkpoint and tool versions.
The reader and quantizer binaries are unchanged. The new CPU was an
Intel Xeon reporting 2.20 GHz with AVX2. The earlier CPU was an AMD EPYC
7B12. All comparisons use four CPU threads. Jobs shared the worker,
so run times cannot establish speed differences.

## Following the vision error

The two original F32 runs produced different tensor hashes. Each capture
passed its own NPZ to GGUF readback. The printed and diacritics controls
used identical input files, rendered prompts, processor settings and
original IDs on both CPUs. Their normalized patch, patch embedding,
position embedding and rotary cosine tensors matched exactly. Comparing
the original runs directly gave these maximum absolute differences.

| Original stage | Printed | Diacritics |
|---|---:|---:|
| Layer 10 | 0.00001717 | 0.00001907 |
| Layer 11 second norm | 0.00027907 | 0.00047112 |
| Layer 11 output | 0.004639 | 0.014282 |
| Vision merger | 0.00000882 | 0.00000453 |
| Prefill logits | 0.00001574 | 0.00002003 |

The default F32 strict and calibrated failure counts were as follows.
The EPYC invoice used the original prepared input replay. The remaining
comparisons used the native PNG path.

| Input | EPYC strict / calibrated | Xeon strict / calibrated |
|---|---:|---:|
| Printed line | 4 / 4 | 4 / 2 |
| Diacritics | 4 / 3 | 4 / 0 |
| File number and date | 2 / 0 | 2 / 2 |
| Invoice | 4 / 0 | 4 / 2 |

Use a local original capture for each comparison. The following replay
keeps the Xeon original fixed. First the unmodified original reproduced
all 12 vision layer outputs exactly. Next, each trial supplied one
native intermediate to the original downstream blocks. The numbers are
maximum absolute errors at layer 11 output. Each row is a separate
experiment. The errors cannot be added.

| Native input to original computation | Printed | Diacritics |
|---|---:|---:|
| Patch embedding with original positions | 0.00665 | 0.02332 |
| Block 0 output | 0.02161 | 0.02917 |
| Block 5 output | 0.02582 | 0.02441 |
| Block 10 output | 0.02563 | 0.03040 |
| Block 10 residual with original block 11 attention | 0.01965 | 0.01599 |
| Block 11 attention with original residual | 0.00726 | 0.02295 |
| Both native inputs to the second norm | 0.02576 | 0.03015 |
| Entire native graph | 0.02582 | 0.03003 |

Feeding native block 10 into the original block 11 reproduced almost the
entire peak error. On the printed crop, replaying the down projection on
the same activation differed by only 0.000366. For the next arithmetic
test, start at the patch projection and first attention block. Preserve
the later stages as checks for error amplification.

Combining cascade normalization with precise attention lowered the
printed peak to 0.00684 and increased the marked peak to 0.03540.
Calibrated failures changed from 2 to 0 and from 0 to 2 respectively.
Both runs repeated exactly. The switches remain off. The cross-CPU
differences are observations and do not change the acceptance criteria.
Comparing 20 raw F32 tensors and one mixed cache tensor per problem
crop from the Xeon run with the EPYC originals reproduced the earlier
peak errors, peak rows, mean errors, RMS errors and norms for all 42
checks. This checks the recorded summaries. It cannot prove byte equality
of the native outputs across machines.

## Testing a single recurrent matrix

Start from the earlier Q4_K model with 32 full-attention projections
stored at Q8_0 (`attn`). Keep only the first recurrent layer's
`linear_attn.in_proj_qkv.weight` at F16 as the extra change (`first`).
A tensor-by-tensor readback checked all 495 names, shapes, storage types
and payloads. Only that matrix changed, from 3,538,944 to 12,582,912
bytes. The model grew from 722,286,624 to 731,330,592 bytes.

Each negative row count refers to the first layer's recurrent state after
the first original generated token. Each head contributes 128 rows of
128 floats, giving 2,048 rows per crop. The score columns are minima
over every generated position through EOS on the original token history.

| Input | Negative rows, attn → first | Minimum score cosine, attn → first |
|---|---:|---:|
| Printed line | 9 → 0 | 0.983622 → 0.984924 |
| Diacritics | 18 → 2 | 0.970044 → 0.970216 |
| File number and date | 10 → 0 | 0.976034 → 0.976245 |
| Invoice | 10 → 0 | 0.979664 → 0.979134 |

On the marked crop, the two remaining negative rows accounted for
1.25 × 10⁻¹¹ of the reference state's sum of squares. The worst row
cosine was still −0.998758. The whole state improved from 0.999118 to
0.999930. Both numbers matter when evaluating a recurrent cache.
The later cache history needs its own measurements.

The F16 trial reduced negative rows from 47 to 2 across the four
first-layer snapshots. Three score minima improved slightly and the
invoice minimum fell. All 14 comparisons reproduced every original ID
and decoded byte through EOS. The original and native text still had
one substitution on the marked crop. There is no demonstrated OCR gain
for the extra 8.625 MiB. Keep the existing defaults and evaluate the
candidate on longer, independent pages before selecting a recipe.

## Replay

Follow [the PNG panel](panel.md#replay) through the four original
captures, their verification, the build and creation of `attn.gguf`.
Use the same exports and a fresh output directory for each CPU. The
following commands regenerate the raw comparison data and per-case
reports. Set the two optional vision switches only for `both`.

```bash
set -euo pipefail
panel=tests/results/ocr-portfolio/nuqta/08b
unset CRISPEMBED_QWEN35_VISION_PRECISE_ATTN CRISPEMBED_QWEN35_VISION_CASCADE_NORM
"$OUT/build/crispembed-quantize" "$OUT/f16.gguf" "$OUT/first.gguf" q4_k --threads 2 \
  --tensor-type 'l.layers.*.self_attn.*_proj.weight=q8_0' \
  --tensor-type 'l.layers.0.linear_attn.in_proj_qkv.weight=f16'
mkdir -p "$OUT/log"
for name in printed marks digits invoice; do
  image="$panel/$name.png"
  if [[ $name == printed ]]; then image=tests/regression/images/cc0/arabic_printed_line.png; fi
  variants=(f32 attn first)
  inspect=(attn first)
  if [[ $name == printed || $name == marks ]]; then
    variants+=(both)
    inspect+=(f32 both)
  fi
  for variant in "${variants[@]}"; do
    file=$variant
    switches=()
    if [[ $variant == both ]]; then
      file=f32
      switches=(CRISPEMBED_QWEN35_VISION_PRECISE_ATTN=1 CRISPEMBED_QWEN35_VISION_CASCADE_NORM=1)
    fi
    dir="$OUT/raw/$name-$variant"
    mkdir -p "$dir"
    env "${switches[@]}" CRISPEMBED_DIFF_DUMP_DIR="$dir" \
      "$OUT/build/test-nuqta-ocr-diff" "$OUT/$file.gguf" "$OUT/$name/official-delta.gguf" \
      --png "$MODEL/tokenizer.json" "$image" > "$OUT/log/$name-$variant.diff" || test $? = 1
  done
  python3 tools/nuqta_ocr_report.py "$OUT/$name/capture.json" "$OUT/log/$name-f32.diff" f32 \
    > "$OUT/$name-f32.json"
  python3 tools/nuqta_ocr_isolate.py "$OUT/$name" "$MODEL" "${inspect[@]}" > "$OUT/$name-isolation.json"
done
```

The [isolation tool](../../../../../tools/nuqta_ocr_isolate.py) checks raw
tensor lengths, finite values, norms, peak rows and error summaries
against each complete trace. It also checks native decoding against the
pinned tokenizer. `native_sha256` hashes a sorted JSON mapping of the
consumed tap names to their raw SHA-256 digests. Native log hashes include
variable time and memory measurements. For two independently verified CPU captures,
run [the CPU comparison](../../../../../tools/nuqta_ocr_compare_cpu.py)
at `e5d498175` for each case.

```bash
python3 tools/nuqta_ocr_compare_cpu.py "$AMD/printed/reference.npz" "$INTEL/printed/reference.npz"
python3 tools/nuqta_ocr_compare_cpu.py "$AMD/marks/reference.npz" "$INTEL/marks/reference.npz"
```

Each archive needs its own adjacent `capture.json` and `taps.json`.
This check accepts a compact NPZ with just the 11 selected arrays after
full verification. Every selected array must match the corresponding
manifest hash, dtype and shape.
