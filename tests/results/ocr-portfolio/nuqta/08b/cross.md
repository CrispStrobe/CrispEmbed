# Nuqta 0.8B layer 1 input and cache replay

**Keep the current defaults.** The incoming recurrent state mattered
most for the size of the next state's error. The convolution history
mattered more for the count of rows pointing in the wrong direction.
Neither higher-precision QKV matrix changed any text. The next test
should trace how the incoming state first diverges, starting with
prefill and the preceding layer's output.

The [results](cross.json) extend the [operator trials](operators.md)
to 51 continuation steps over the printed line, marked line and invoice.
All four variants matched the earlier native history digests and the
original IDs through EOS. The mixed variants had identical layer 1
inputs at every decision. They differ only in storage for layer 1 QKV.
Layer 0 QKV stays F16 and full-attention projections stay Q8_0.
The model files and original tensor manifests matched the previous
runs. These are development crops, including the same marked-line
letter substitution in every run.

## Replacing one boundary at a time

Starting from the native run, restoring only the recurrent state
reduced root mean square (RMS) error by about half in each variant.
Restoring just the convolution history reduced the total number of
negative-cosine rows by 44–46%. The table shows both measurements
for every combination. Each cell gives **RMS error in millionths /
negative rows**. Each variant covers 104,448 rows per combination.
The three letters choose original (`o`) or native (`n`) sources for
input, convolution history and recurrent state respectively.

| Sources | Native boundaries | Q4_K (`first`) | Q8_0 (`next8`) | F16 (`next16`) |
|---|---|---:|---:|---:|
| `ooo` | None | 199 / 135 | 91 / 1 | 90 / 0 |
| `oon` | Recurrent | 1,398 / 376 | 1,240 / 159 | 1,238 / 158 |
| `ono` | Convolution | 675 / 748 | 598 / 566 | 597 / 566 |
| `noo` | Input | 495 / 500 | 462 / 421 | 462 / 421 |
| `onn` | Both caches | 1,551 / 1,012 | 1,380 / 751 | 1,378 / 751 |
| `non` | Input and recurrent | 1,477 / 755 | 1,330 / 614 | 1,328 / 608 |
| `nno` | Input and convolution | 795 / 1,080 | 730 / 923 | 729 / 920 |
| `nnn` | All three | 1,613 / 1,353 | 1,451 / 1,120 | 1,449 / 1,122 |

RMS here is the square root of the mean of squared per-step RMS
values. Every step has the same state shape. The RMS ranking held
for all nine crop and mixed-precision combinations, whether adding
one native boundary to the original inputs or restoring one original
boundary to native inputs. The effects interact and cannot be summed.

With original inputs and caches the earlier first-step test found
no negative rows for either override. Over the longer trace Q8_0
had one such row at decision 2 on the marked line, head 6, row 47
(zero-based). Its cosine was −0.715 but it accounted for just
4.5 × 10⁻¹² of the reference state's squared norm. Even the F16
trial with zero negative rows in this condition missed the strict
limits. The choice of metric matters for precision selection.

## Controls

A second CPU job read the raw tensors and recomputed the statistics.
All 522 F32 cross comparisons passed and all 1,566 mixed comparisons
missed strict F32 limits. These counts include the input and convolution
checks as well as recurrent states. The separate ordinary F32 graph
still had four calibrated failures across these three crops. The
three mixed variants kept their prior score minima and 729 ordinary
strict failures each. The `ooo` state hashes at prefill and the first
cached step matched the prior isolated experiments for all nine mixed
runs. Every `nnn` continuation state and the native prefill state
matched the corresponding raw decoder history byte for byte.

## Method

The [capture tool](../../../../../tools/nuqta_ocr_cross.py) observes
the eager F32 generation that supplies the [history](history.md).
At each decision it copies the input to layer 1's QKV projection,
the convolution history and the recurrent state. It checks all states
against the existing history and the first two steps against the
original NPZ. A separate GGUF carries the three boundaries per step
and a digest of the history file. The [C++ probe](../../../../../tests/test_nuqta_ocr_cross.h)
checks the digest, shapes and every tensor hash. It reconstructs the
native post-normalization input from layer 0 output using the decoder's
RMS formula. With all native inputs the replay must reproduce both
actual caches. The [report](../../../../../tools/nuqta_ocr_cross_report.py)
also checks the raw recurrent bytes against the decoder's separate dump.

A three-letter code chooses the sources in the order **normalized
input, previous convolution history, previous recurrent state**.
`o` means original Transformers F32 and `n` means the unmodified
native decoder at the tested precision. For example, `oon` uses the
original input and convolution history with the native incoming
recurrent state. All eight replays keep the tested projection weights.
Even `ooo` can therefore show quantization error. The native decoder
always carries its own state forward. Each intervention lasts one
step and is discarded before the next decision. Its effect on the
current state cannot establish a text improvement.

At prefill there are two input choices and no incoming cache. A
continuation step adds eight state comparisons plus two checks of
the native input and output convolution history. The history and
normal decoder comparisons remain separate. Only the original token
prefix supplies the next scored step. The free generation control
never consumes an intervention. Cosines use rows of 128 floats for
recurrent states, four for convolution history and 1,024 for the input.
Strict limits per tensor are minimum row cosine 0.99999 and maximum
absolute error 0.002. The Q4_K score gate remains separate.

## Replay

Use `4716762b2` and the [history setup](history.md#replay) through
the creation of `first.gguf`. Then use the two [layer 1 quantizer
overrides](operators.md#reproduce-the-comparison) to create and check
`next8.gguf` and `next16.gguf`. Check the weight hashes before running
and use a fresh output directory for each crop. The tokenizer, four
CPU threads and pinned vision and decoder settings stay fixed.

```bash
set -euo pipefail
export CRISPEMBED_QWEN35_VISION_PROBES=1
probe="$OUT/build/test-nuqta-ocr-diff"
for name in printed marks invoice; do
  dir="$OUT/$name"
  image="$panel/$name.png"
  if [[ $name == printed ]]; then image=tests/regression/images/cc0/arabic_printed_line.png; fi
  python3 tools/nuqta_ocr_cross.py "$MODEL" "$UPSTREAM/src/nuqta" "$image" "$dir"
  for kind in first next8 next16 f32; do
    raw="$dir/$kind-raw"
    mkdir "$raw"
    log="$dir/$kind.diff"
    CRISPEMBED_DIFF_DUMP_DIR="$raw" "$probe" "$OUT/$kind.gguf" \
      "$dir/official-delta.gguf" --cross "$dir/history.gguf" "$dir/cross.gguf" \
      "$MODEL/tokenizer.json" "$image" > "$log" 2>&1 || test $? = 1
    precision=q4_k
    if [[ $kind == f32 ]]; then precision=f32; fi
    python3 tools/nuqta_ocr_cross_report.py "$dir" "$MODEL" "$log" "$raw" "$precision" \
      > "$dir/$kind-cross.json"
  done
done
```

Exit 1 from the probe preserves strict differences for analysis.
Exit 2 indicates an incomplete or invalid run. The report rejects
missing, reordered or duplicate interventions, rechecks log statistics
against the raw outputs and verifies the ordinary decoder history.
Log hashes include timings and memory readings.
