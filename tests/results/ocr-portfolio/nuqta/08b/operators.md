# Nuqta 0.8B vision block 0 and recurrent layer 1

**Keep the previous precision settings.** Improving the second recurrent
projection eliminated negative-cosine rows in the isolated cache checks.
The complete graph still produced them on every continuation step.
Neither candidate corrected text. Q8_0 is the smaller candidate to keep
for follow-up tests.

The [results](operators.json) use the [history panel](history.md)
with the printed line, marked line and invoice. These crops include
both earlier vision problems and the case where the layer 0 override
lowered the minimum decision score. The diagnostic is at `2272e14c0`.
The original tap manifests, history files and baseline native state
digests all matched the previous run. A separate readback checked all
raw arrays with the report at `c5da8d9bb`. The initial history recheck
compared integer layer keys with JSON strings. Serializing both sides
before comparison resolved that bookkeeping error.

## Vision

The [capture tool](../../../../../tools/nuqta_ocr_operators.py) records
eight internal tensors from vision block 0. It requires the input and
output to match the normal dump exactly and checks both residual adds.
Each native operation receives its original input. The final block
test instead runs all eight native operations in sequence from the
original embedding. The test helper runs pooled attention with one
worker. Matrix multiplication uses four threads.

All 81 vision comparisons passed the strict limits. The second layer
normalization had the largest local peak error on each crop. Cascade
normalization lowered that error, yet the composed block error rose
on the marked line. Precise attention lowered the composed error on
all three inputs. The following values are maximum absolute errors
in millionths.

| Input | Norm 2 default → cascade | Block default | Block cascade | Block precise attention |
|---|---:|---:|---:|---:|
| Printed | 14.78 → 2.38 | 3.58 | 3.34 | 2.98 |
| Diacritics | 12.76 → 2.86 | 3.93 | 4.89 | 3.34 |
| Invoice | 14.78 → 1.91 | 4.05 | 2.62 | 3.93 |

The two alternate runs each enabled one switch. Other isolated operator
outputs were byte-identical. These block-level trials do not establish
whether either switch fixes the existing block 11 calibration failures.
The next vision comparison should carry each block 0 result through the
remaining original blocks and check the layer 11 and merger outputs.

## Precision and cached state

Start from `first.gguf` with Q8_0 full-attention projections, F16 layer
0 recurrent QKV, and the previous Q4_K exclusions. The only new override
is `l.layers.1.linear_attn.in_proj_qkv.weight`. The quantizer readback
checked all 495 names and shapes, the selected storage type and identical
types and payloads for all other tensors.

| Variant | Matrix | Added bytes | Whole model bytes |
|---|---|---:|---:|
| first | Q4_K | 0 | 731,330,592 |
| next8 | Q8_0 | 3,145,728 | 734,476,320 |
| next16 | F16 | 9,043,968 | 740,374,560 |

The isolated layer uses original post-normalization input. Its single
cached call also starts with the original convolution history and
recurrent state. Across the three inputs, prefill negative rows fell
from 27 to zero with either override. Cached negative rows fell from
9 to zero. Minimum prefill state cosine rose from 0.996499 to 0.999578
with Q8_0 and 0.999598 with F16. The untouched Z, A and B projections
remained identical. All F32 recurrent comparisons passed.

In the complete graph, each variant instead builds its own cache
while following the original token history. There were 51 continuation
steps and 104,448 rows at layer 1 per variant. Counts below exclude
prefill. Score minima include prefill and the EOS decision.

| Input | Layer 1 negative rows, first / next8 / next16 | Minimum score cosine, first / next8 / next16 |
|---|---:|---:|
| Printed | 162 / 133 / 136 | 0.984924 / 0.984688 / 0.984672 |
| Diacritics | 534 / 456 / 454 | 0.970216 / 0.969998 / 0.969949 |
| Invoice | 657 / 531 / 532 | 0.979134 / 0.979683 / 0.979681 |
| All three | 1,353 / 1,120 / 1,122 | 0.970216 / 0.969998 / 0.969949 |

The layer 23 total went from 586 to 588 with Q8_0 and 591 with F16.
All nine runs matched the original IDs through EOS. This includes the
original letter substitution on the marked input. Each variant still
failed 729 strict ordinary checks and 162 strict history checks.
The mismatch between isolated and full results warrants replaying
the layer 1 input and incoming cache separately before promoting any
additional weights. This is a diagnostic model. The split desktop
weights and default OCR policy remain unchanged.

## Reproduce the comparison

Use the [previous hosted CPU setup](history.md#replay) through the
creation of `first.gguf` in a fresh directory, with this revision of
the test code. Leave both optional vision switches unset initially.
The operator capture also runs the history capture and verifies the
original NPZ and GGUF arrays. The [operator report](../../../../../tools/nuqta_ocr_operator_report.py)
reads every raw output and checks shape, finiteness, SHA-256 of the
reference, norms, differences, row and whole-tensor cosines, and verdicts.

```bash
set -euo pipefail
export CRISPEMBED_QWEN35_VISION_PROBES=1
for variant in next8 next16; do
  storage=Q8_0
  if [[ $variant == next16 ]]; then storage=F16; fi
  "$OUT/build/crispembed-quantize" "$OUT/f16.gguf" "$OUT/$variant.gguf" q4_k --threads 2 \
    --tensor-type 'l.layers.*.self_attn.*_proj.weight=q8_0' \
    --tensor-type 'l.layers.0.linear_attn.in_proj_qkv.weight=f16' \
    --tensor-type "l.layers.1.linear_attn.in_proj_qkv.weight=${storage,,}"
  python3 tools/nuqta_ocr_operators.py weights "$OUT/first.gguf" "$OUT/$variant.gguf" "$storage"
done
probe="$OUT/build/test-nuqta-ocr-diff"
for name in printed marks invoice; do
  dir="$OUT/$name"
  image="$panel/$name.png"
  if [[ $name == printed ]]; then image=tests/regression/images/cc0/arabic_printed_line.png; fi
  python3 tools/nuqta_ocr_operators.py capture "$MODEL" "$UPSTREAM/src/nuqta" "$image" "$dir"
  for kind in f32 cascade precise first next8 next16; do
    file=f32
    mode=--operators
    opts=()
    switches=()
    case "$kind" in
      cascade) switches=(CRISPEMBED_QWEN35_VISION_CASCADE_NORM=1) ;;
      precise) switches=(CRISPEMBED_QWEN35_VISION_PRECISE_ATTN=1) ;;
      first|next8|next16) file=$kind; mode=--linear; opts=(--linear) ;;
    esac
    raw="$dir/$kind-raw"
    mkdir "$raw"
    env "${switches[@]}" CRISPEMBED_DIFF_DUMP_DIR="$raw" "$probe" \
      "$OUT/$file.gguf" "$dir/operators.gguf" "$mode" > "$dir/$kind.ops" 2>&1 || test $? = 1
    python3 tools/nuqta_ocr_operator_report.py "$dir" "$dir/$kind.ops" "$raw" "${opts[@]}" \
      > "$dir/$kind-operators.json"
    if [[ $mode == --linear ]]; then
      mkdir "$dir/$kind"
      CRISPEMBED_DIFF_DUMP_DIR="$dir/$kind" "$probe" "$OUT/$kind.gguf" "$dir/official-delta.gguf" \
        --history "$dir/history.gguf" "$MODEL/tokenizer.json" "$image" > "$dir/$kind.diff" 2>&1 || test $? = 1
      python3 tools/nuqta_ocr_history_report.py "$dir" "$MODEL" "$dir/$kind.diff" "$dir/$kind" q4_k \
        > "$dir/$kind.json"
    fi
  done
done
```

A strict comparison failure returns 1. Treat any other nonzero exit,
incomplete summary, or missing raw array as an invalid experiment.
The probe compares contiguous last-axis rows with minimum cosine
0.99999 and maximum absolute error 0.002. The separate Q4_K score
threshold is 0.94 on every generated row. No acceptance criteria changed.
