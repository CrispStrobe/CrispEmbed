# Nuqta 4B last vision block on invoice and room card

On both inputs, the default F16 probe passed the decoder and text checks
in the [full native replay](full-decoder.md#invoice-and-room-card-results)
and missed the calibrated limit at the last vision block. The C++ replay
uses the same 24-block vision forward pass. PyTorch taps come from
the pinned original 4B weights in eager F32. On each image and for
each oneDNN setting, the layer 22, layer 23, rotary cosine, rotary sine
and merger arrays matched the earlier full-model capture bit for bit.

The comparison uses four CPU threads with PyTorch 2.11.0+cpu,
Transformers 5.5.4 and ggml `1954f130d2ba20a40cd026b321edb61603b67906`.
The original invoice and room-card captures contain 336 and 288 patches.
The compact [receipt](vision23.json) includes the raw log hashes, all
comparison metrics, and the 28-array manifest for each source bake.

## Full vision pass

Each cell gives the maximum absolute error at vision layer 23, followed
by the number of calibrated failures across the 22 comparisons in
that run. The ordinary absolute limit is 0.002. The original CPU
variation gives limits of 0.035203 on the invoice and 0.033738 on the
room card. Every reported minimum cosine rounded to 1 at layer 23.

| Weights and arithmetic | Invoice error / failures | Room-card error / failures |
|---|---:|---:|
| F16 default | 0.052734 / 1 | 0.040283 / 1 |
| F32 default | 0.060425 / 1 | 0.042358 / 1 |
| F16 with precise attention | 0.053467 / 1 | 0.048340 / 1 |
| F16 with precise normalization | 0.022461 / 0 | 0.017090 / 0 |
| F16 with both switches | 0.012207 / 0 | 0.027222 / 0 |

Precise normalization left one strict failure per case, at layer 23.
The switch reduced layer 22 error from 0.002335 to 0.000061 on the
invoice and from 0.001678 to 0.000397 on the room card. The default F16
merger errors were 0.00002146 and 0.00001431, already within the ordinary
limit. They fell to 0.00001335 and 0.00000834 with precise normalization.

## Matched-input replay

The diagnostic compares each of eight operators against the original
output using its original input. It then composes the block from the
original layer 22 state and rotary tables. A second composition starting
from the native layer 22 state and rotary tables reproduced the ordinary
native layer 23 output bit for bit in all ten passes.

With original boundary inputs, all eight operators passed the strict
comparison on both images with default F16. The largest normalization
error was at `norm2`. Precise normalization reduced it from 0.00030518
to 0.00001526 on the invoice and from 0.00027466 to 0.00006104 on the room
card. The matched projection, attention pooling and activation outputs
were identical between the two normalization modes.

When composing from the original layer 22 state, the first strict
failure was at the final MLP down projection. Its matched-input error
was 0.000488 on the invoice and 0.000732 on the room card. The difference
rose to 0.003418 and 0.002686 when the same operator received the
composed activation. This measured how the block amplifies earlier
arithmetic differences. Precise normalization brought the composed
output to 0.001465 on both controls. The larger differences in the
full vision pass show the additional effect of errors carried across
earlier blocks.

## Full native generation with precise normalization

The PNG-to-text runs used the same F16 GGUF, native binary and original
captures as the default runs. Both preparation paths matched the original
pixels and prompt tokens exactly. The candidate matched all 46 original
token decisions through EOS, with zero calibrated failures across 696
comparisons. The invoice transcript stayed exact. The room-card text
preserved the numbers and the original model's loss of the two line breaks.

| Case | Strict failures, default → precise | Calibrated failures, default → precise | Max score error, default → precise | Wall time, default → precise |
|---|---:|---:|---:|---:|
| Invoice | 14 → 1 | 1 → 0 | 0.00005400 → 0.00006104 | 1013.1 → 979.1 s |
| Room card | 1 → 1 | 1 → 0 | 0.00005054 → 0.00005627 | 620.8 → 625.5 s |

The remaining strict failure on each input was layer 23. Both final
score comparisons cleared the F16 cosine threshold of 0.98. Peak native
RSS with precise normalization was 13.02 GiB on the invoice and 13.33 GiB
on the room card. These are individual cold runs on separate CPU workers.
Precise normalization is a candidate for isolated 4B validation on
full-size independent pages. These results cover small crops using F16
weights and leave the compact quantized recipe open.

## Replay

Set `MODEL`, `OUT`, `INVOICE` and `ROOM` to the verified original
checkpoint, a fresh build directory and the two earlier capture
directories respectively. Each capture directory needs its original
`capture.json`, `official-delta.gguf` and `taps.json`. Use the source and
dependency pins in the [original capture](printed.md).

```bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CRISPEMBED_QWEN35_OCR=1 CRISPEMBED_QWEN35_VISION_PROBES=1
bash tools/nuqta_ocr_probe_build.sh "$OUT/build" --4b
python3 tools/nuqta_ocr_vision23.py "$MODEL" "$INVOICE" "$ROOM"
for kind in f16 f32; do
  python3 tools/nuqta_ocr_convert.py "$MODEL" "$OUT/$kind.gguf" "$kind" --4b > "$OUT/$kind-convert.json"
  for dir in "$INVOICE" "$ROOM"; do
    "$OUT/build/test-nuqta-ocr-diff" "$OUT/$kind.gguf" "$dir/vision23.gguf" --vision23 \
      > "$dir/vision23-$kind.diff" || test $? = 1
  done
done
for dir in "$INVOICE" "$ROOM"; do
  for mode in norm attn both; do
    norm=0
    attn=0
    if [[ $mode == norm || $mode == both ]]; then norm=1; fi
    if [[ $mode == attn || $mode == both ]]; then attn=1; fi
    CRISPEMBED_QWEN35_VISION_PRECISE_NORM=$norm CRISPEMBED_QWEN35_VISION_PRECISE_ATTN=$attn \
      "$OUT/build/test-nuqta-ocr-diff" "$OUT/f16.gguf" "$dir/vision23.gguf" --vision23 \
      > "$dir/vision23-f16-$mode.diff" || test $? = 1
  done
done
```

Exit status 1 reports a strict failure. Each successful diagnostic
log ends with `VISION23 comparisons=22`, including runs with strict
failures. `BUDGET` includes the calibrated ratio for both the ordinary
and isolated layer 23 outputs.


To repeat the full native runs, use the actual invoice and room-card
PNG files and tokenizer from the pinned original checkpoint. Apply the
[same flags and full-log verifier](full-decoder.md#replay) as the
default F16 runs and set `CRISPEMBED_QWEN35_VISION_PRECISE_NORM=1`
for the candidate. Keep the two sets of logs.
