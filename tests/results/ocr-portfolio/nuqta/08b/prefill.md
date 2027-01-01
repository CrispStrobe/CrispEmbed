# Nuqta 0.8B prefill and layer 0 precision

**Keep the output projection as a candidate for independent tests.**
Raising just `l.layers.0.linear_attn.out_proj.weight` to Q8_0 cost
1 MiB. It gave the largest prefill improvement of the eight precision
trials and reduced errors during generation. It also lowered the
minimum score cosine on the invoice. All twelve new full decodes
reproduced the original IDs through EOS, including the letter error
on the marked line. No precision default changed.

## Output projection through generation

The [complete decoder comparison](output-projection.json) adds one
override to each of two prior baselines. Both start with F16 layer 0
QKV and Q8_0 full-attention projections in the Q4_K model. The first
two columns below name the storage for layer 0's output projection
and layer 1's QKV. Size is the complete diagnostic file. Negative
rows and RMS refer to the native layer 1 recurrent state over 51
continuation steps, excluding prefill. The final three columns show
the minimum whole-score cosine against the original across all
decisions, including prefill and EOS.

| Layer 0 out | Layer 1 QKV | Trial | Bytes | Negative rows | RMS × 10⁶ | Printed | Diacritics | Invoice |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Q4_K | Q4_K | `first` | 731,330,592 | 1,353 | 1,613 | 0.984924 | 0.970216 | 0.979134 |
| Q8_0 | Q4_K | `only` | 732,379,168 | 811 | 1,168 | 0.984851 | 0.972333 | 0.977898 |
| Q4_K | Q8_0 | `next8` | 734,476,320 | 1,120 | 1,451 | 0.984688 | 0.969998 | 0.979683 |
| Q8_0 | Q8_0 | `out` | 735,524,896 | 520 | 905 | 0.984633 | 0.971975 | 0.977522 |

The smaller `only` trial had the highest minimum across the three
crops. Adding Q8_0 layer 1 QKV reduced state error further but cost
3 MiB and slightly lowered all three minimum score cosines relative
to `only`. The two trials had identical normalized layer 1 inputs
at each decision. Both retained 729 ordinary strict failures over
the three crops. All six full decodes with the output override
matched the original text. The 0.94 Q4_K score threshold is only
one of the acceptance gates. These three development crops cannot
establish held-out page quality.

In each paired comparison, switching to the original input and both
original caches reproduced the previous isolated layer 1 states
exactly. Changing layer 0 therefore helped through the values that
reach layer 1. The prefill-only and full-decoder runs with `out` also
matched on the normalized layer 1 input, convolution history and
recurrent state, including the isolated state from the original input.

## Where the prefill error enters

The [prefill measurements](prefill.json) use the same three crops
and `next8` baseline as the [cache replay](cross.md). The first two
columns of interest are the embedding rows before layer 0 and the
normalized inputs to layer 1. At the embedding, the image rows have
the larger RMS difference. At the layer 1 input, the non-image rows
have about three times the image-row RMS difference.

| Crop | Embedding RMS, image / text | Layer 1 input RMS, image / text | Peak input row |
|---|---:|---:|---:|
| Printed | 0.002808 / 0.000111 | 0.0620 / 0.1992 | 92 of 114 |
| Diacritics | 0.003494 / 0.000111 | 0.0624 / 0.1982 | 92 of 114 |
| Invoice | 0.002388 / 0.000111 | 0.0638 / 0.1990 | 108 of 130 |

All three peaks are at zero-based index `length - 22`. The pinned
tokenizer reproduced all three original input ID hashes. At that index
ID 318 decodes to a space and opening parenthesis before “tashkeel”
in the prompt. The location of this peak alone does not establish a
cause or justify editing the prompt.

Each number below is RMS error in the layer 1 recurrent state after
prefill, in millionths. A lower value means closer agreement with the
original model. These are independent trials and the effects interact.

| Values restored from the original | Printed | Diacritics | Invoice |
|---|---:|---:|---:|
| None | 972 | 1,017 | 983 |
| Text embeddings | 969 | 1,015 | 981 |
| Image embeddings | 972 | 1,018 | 984 |
| All embeddings | 969 | 1,016 | 981 |
| Layer 0 linear attention output | 490 | 552 | 514 |
| Both inputs to the layer 0 residual add | 483 | 539 | 510 |
| Layer 0 output | 167 | 167 | 166 |
| All normalized layer 1 inputs | 167 | 167 | 166 |
| Layer 1 non-image inputs | 192 | 214 | 212 |
| Layer 1 image inputs | 964 | 993 | 975 |
| Final four layer 1 inputs | 754 | 864 | 812 |

Restoring the embedding barely changed the state. Restoring the layer 0
linear attention result removed about half of the error. The remaining
difference fell further when restoring the output after the layer 0
MLP. Replacing the subsequent normalization as well made little
difference. The interventions identify useful precision trials without
assigning independent shares of error to the operators.

## Testing matrix precision

All trials start with the higher-precision source from the pinned
original. The [override check](../../../../../tools/nuqta_ocr_overrides.py)
verifies all 495 tensor names and shapes, the selected storage, byte
growth, and unchanged types and payloads outside the requested set.
The following trials independently replace Q4_K storage in `next8`.
Values are the same state RMS measure in millionths. The additional
space is the increase in the complete diagnostic GGUF.

| Trial | Matrices | Increase | Printed | Diacritics | Invoice |
|---|---|---:|---:|---:|---:|
| `next8` | Baseline | 0 | 972 | 1,017 | 983 |
| `ab0` | Layer 0 A and B to F16 | 46 KiB | 973 | 1,018 | 982 |
| `ab1` | Layer 1 A and B to F16 | 46 KiB | 974 | 1,021 | 991 |
| `ab01` | Both layers' A and B to F16 | 92 KiB | 975 | 1,023 | 990 |
| `down` | Layer 0 MLP down to Q8_0 | 1.75 MiB | 924 | 965 | 932 |
| `out` | Layer 0 linear attention output to Q8_0 | 1 MiB | 598 | 647 | 630 |
| `z` | Layer 0 Z to Q8_0 | 1 MiB | 913 | 973 | 936 |
| `up` | Layer 0 MLP up to Q8_0 | 1.75 MiB | 860 | 910 | 885 |
| `gate` | Layer 0 MLP gate to Q8_0 | 1.75 MiB | 942 | 968 | 953 |

The output projection gave the largest prefill reduction on every crop.
It also reduced the total negative-cosine rows at prefill from 85 to
45. All 153 F32 prefill comparisons passed. Each mixed variant missed
46 of 51 strict comparisons per crop. The prefill probe stops at
layer 1 and cannot measure recognition quality.

## Small A and B projections

The [full A/B trials](ab.json) test two small matrices per layer that
control decay and the update strength. With original inputs and caches,
raising layer 1 A and B to F16 lowered continuation state RMS from
90.76 to 13.26 millionths across 51 steps. With native history the
change was much smaller, from 1,451 to 1,438 millionths. The minimum
score cosine rose slightly on the printed and marked lines and fell
on the invoice. Adding layer 0 A and B increased the negative-row
count from 1,114 to 1,123. Neither trial fixed the marked-line
substitution. Both retained the original IDs through EOS.

## What each replay changes

The [Python prefill capture](../../../../../tools/nuqta_ocr_prefill.py)
runs the pinned Transformers F32 model on an unscaled RGB crop. It
requires each captured array, including the prefill logits, to match
the earlier [cross replay](cross.md) manifest exactly. It exports 15
tensors to a compact diagnostic GGUF and checks their contents after
readback. This is a reference file for a test, separate from the
model weights.

The [C++ trace](../../../../../tests/test_nuqta_ocr_prefill.h) uses
the original RGB and prompt IDs. It runs native image preparation,
vision, embedding and the first two decoder layers. No token is
selected from the shortened decoder. It then reconstructs the layer 0
residual and MLP, applies the layer 1 input normalization, and runs
the layer 1 recurrence from an empty cache. The unmodified replay
must reproduce the decoder's layer 0 output, both recurrent states
and layer 1 convolution history.

Each trial uses the same model weights. “Restore” means replacing
the specified values with the corresponding original F32 activations.

| Trial | Restored values |
|---|---|
| `native` | None |
| `text`, `image` | Non-image or image embedding rows, before layer 0 |
| `embeds` | Every embedding row, before layer 0 |
| `attention` | Layer 0 linear attention output before its residual add |
| `mlp` | Both operands of that residual add, leaving the native MLP |
| `layer0` | Layer 0 output before layer 1 normalization |
| `input` | Layer 1 input after normalization |
| `text1`, `image1` | Non-image or image rows of the normalized layer 1 input |
| `tail1` | Final four rows of the normalized layer 1 input |

“Text” includes special tokens and prompt scaffolding. The final four
rows overlap the non-image group. The [report](../../../../../tools/nuqta_ocr_prefill_report.py)
checks these masks, the restored values, the merged image rows and
the convolution history against the last four QKV rows. It reads
the raw F32 arrays and verifies the C++ shape, peak row, cosine,
norm and error measurements. Each trace makes 51 comparisons,
including the exact restoration control. Strict comparisons require
minimum row cosine ≥ 0.99999 and maximum absolute error ≤ 0.002.

## Replay

Use `e30f94bbe` and the [history setup](history.md#replay) through
conversion to F16 and F32, including the CPU environment and build.
Create `first.gguf` and `next8.gguf` with the [operator overrides](operators.md#reproduce-the-comparison).
Use the same CPU backend as the initial capture. Set `ANCHORS` to
the directory containing the earlier per-crop `taps.json` and
`capture.json` files, or generate those using the [cross
instructions](cross.md#replay). Use a new `OUT` directory for these
trials. Leave the optional arithmetic switches unset.

```bash
set -euo pipefail
export CRISPEMBED_QWEN35_VISION_PROBES=1
probe="$OUT/build/test-nuqta-ocr-diff"
"$OUT/build/crispembed-quantize" "$OUT/f16.gguf" "$OUT/only.gguf" q4_k --threads 2 \
  --tensor-type 'l.layers.*.self_attn.*_proj.weight=q8_0' \
  --tensor-type 'l.layers.0.linear_attn.in_proj_qkv.weight=f16' \
  --tensor-type 'l.layers.0.linear_attn.out_proj.weight=q8_0'
python3 tools/nuqta_ocr_overrides.py "$OUT/first.gguf" "$OUT/only.gguf" out > "$OUT/only-weights.json"
for kind in ab1 ab01 ab0 down out z up gate; do
  groups=("$kind")
  if [[ $kind == ab01 ]]; then groups=(ab0 ab1); fi
  args=(--tensor-type 'l.layers.*.self_attn.*_proj.weight=q8_0'
        --tensor-type 'l.layers.0.linear_attn.in_proj_qkv.weight=f16'
        --tensor-type 'l.layers.1.linear_attn.in_proj_qkv.weight=q8_0')
  overrides=$(PYTHONPATH=tools python3 - "${groups[@]}" <<'PY'
import sys
from nuqta_ocr_overrides import overrides
for name, dtype in overrides(sys.argv[1:]).items():
    print(name + "=" + dtype.lower())
PY
  )
  while read -r rule; do args+=(--tensor-type "$rule"); done <<< "$overrides"
  "$OUT/build/crispembed-quantize" "$OUT/f16.gguf" "$OUT/$kind.gguf" q4_k --threads 2 "${args[@]}"
  python3 tools/nuqta_ocr_overrides.py "$OUT/next8.gguf" "$OUT/$kind.gguf" "${groups[@]}" \
    > "$OUT/$kind-weights.json"
done
for name in printed marks invoice; do
  image="$panel/$name.png"
  if [[ $name == printed ]]; then image=tests/regression/images/cc0/arabic_printed_line.png; fi
  dir="$OUT/$name"
  python3 tools/nuqta_ocr_prefill.py "$ANCHORS/$name" "$image" "$MODEL" "$dir"
  for kind in f32 next8 ab1 ab01 ab0 down out z up gate; do
    raw="$dir/$kind-raw"
    mkdir "$raw"
    CRISPEMBED_DIFF_DUMP_DIR="$raw" "$probe" "$OUT/$kind.gguf" "$dir/prefill.gguf" \
      --trace-prefill > "$dir/$kind.diff" 2>&1 || test $? = 1
    python3 tools/nuqta_ocr_prefill_report.py "$dir" "$ANCHORS/$name" "$raw" "$dir/$kind.diff" \
      > "$dir/$kind.json"
  done
done
```

For the additional full generations, repeat the [cross replay](cross.md#replay)
with `for kind in ab1 ab01 out only` and `precision=q4_k`. Use the separate
full reference directory and the same weight files. The full trials used the
cross probe at `e18e8504d`, before the prefill-only CLI was added.
The full decoder
takes the PNG and original tokenizer, checks the complete original
token history and records greedy IDs through EOS. The strict probe
exit code 1 preserves measurements for analysis. Treat exit 2 or a
failed readback as an incomplete experiment.
