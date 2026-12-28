# Nuqta 4B full native decoder comparison

The full probe runs the 24 vision blocks, merger, 34 decoder layers,
grouped recurrence and vocabulary projection. Its tokenizer is pinned
to the original 4B checkpoint. It takes the PNG as input and compares
the resulting pixels, prompt and positions with the original capture.
After a token decision differs, the probe continues scoring on the
original prefix and completes a separate greedy decode. The report
keeps strict, calibrated, score and transcript results.

The 4B head has 248,320 rows at width 2,560. The isolated probe uses
32,768-row views and joins their logits in vocabulary order. This
keeps each projection within the existing allocation limit. The
embedding lookup still uses the entire tied input matrix. The probe
uses the shared grouped recurrence and quantized projection gates.
These changes are confined to the diagnostic target.

## Printed line results

All five native runs reproduced the original six token IDs through EOS
and the 12-character transcription. Each run covered 314 comparisons.
The original reference readback covered 2,723 arrays. The probe verified
the PNG pixels and all 114 prompt tokens before comparison.

| Storage | GGUF bytes | Min score cosine | Strict failures | Failures after calibration | Wall time |
|---|---:|---:|---:|---:|---:|
| F32 | 19,016,990,720 | 1.000000 | 13 | 0 | 752 s |
| F16 | 9,511,124,992 | 1.000000 | 5 | 0 | 307 s |
| Q8_0 | 5,082,284,096 | 0.999625 | 299 | 299 | 247 s |
| Q4_K | 3,190,259,776 | 0.954221 | 299 | 299 | 261 s |
| Q4_K with attention and layer 0 QKV overrides | 3,403,907,136 | 0.959124 | 299 | 299 | 237 s |

The Q4 override raised 40 attention projections to Q8_0 and one
recurrent QKV matrix to F16. It added 213,647,360 bytes and moved the
minimum score cosine by 0.004903. Both Q4 files cleared the 0.94 score
gate on this input. The first strict failure in all three quantized
runs was the vision position embedding. The F32 first failure was
vision layer 11. The F16 first failure was vision layer 19. The
ordinary limits remain minimum row cosine 0.99999 and maximum
absolute error 0.002. The original backend variation is checked
separately. See the [complete receipt](full-decoder.json).

Four CPU threads on the private Kaggle workers were used for each
replay. The clock includes file loading, diagnostics, reference
comparisons and the repeated full prefix. These are single cold
measurements. All five diagnostic files exceed the 3,000,000,000-byte
compact package target.

Two additional original BF16 and F32 captures agree through EOS.
The invoice preserves its identification number and date. The room
card preserves its room and floor numbers and replaces both line
breaks with spaces. The three capture manifests contain 8,237 arrays
and 52 decisions in total. The room control uses the same PDFium
pixels as the [0.8B test](../08b/pages.md).

F16 reproduced all 29 invoice decisions and all 17 room-card
decisions. Its maximum vocabulary score errors were 0.0000540
and 0.0000505. Both inputs had one calibrated failure in vision
layer 23. The invoice layer error was 0.052734 against the
original-backend calibration budget of 0.035203. The room-card
error was 0.040283 against 0.033738. This preserves the numerical
failure even though F16 matched the original text. The instrumented
invoice and room decodes took 1,013 and 621 seconds respectively.

## Invoice and room-card results

The eight additional native runs all reproduced the original token
decisions through EOS. The invoice remained exact. The room-card
transcript preserved the numeric fields and replaced the two line
breaks with spaces. Including the printed line, all 13 native
runs reproduced 214 decisions in 4,354 comparisons.

| Storage | Invoice min score cosine | Invoice calibrated failures | Room min score cosine | Room calibrated failures |
|---|---:|---:|---:|---:|
| F16 | 1.000000 | 1 | 1.000000 | 1 |
| Q4_K | 0.958112 | 322 | 0.949304 | 310 |
| Q4_K with attention and layer 0 QKV overrides | 0.962514 | 322 | 0.959079 | 310 |
| Q4_K with F16 vision position embedding | 0.958528 | 320 | 0.949602 | 308 |

The [position-only readback](position-override.json) compares all 745
tensor payloads against the plain Q4_K weights. Retaining
`v.pos_embed.weight` at F16 added 2,211,840 bytes. The first changed
comparison was the vision position embedding. Its maximum error
fell from 0.009131 to 0.00000271 on the invoice and from 0.018686
to 0.000000026 on the room card. It cleared two strict and calibrated
failures per image and moved the minimum score cosine by less
than 0.0005. The attention and recurrent QKV recipe moved the
minimum by more at a cost of 213,647,360 bytes. The text was identical
across all four variants on both inputs.

The 4B results support further use of the isolated diagnostic.
The two calibration misses at F16, the quantized intermediate
differences, full-size page accuracy and the compact package target
remain relevant to an app release.

The [layer 23 replay](vision23.md) compares matched operator inputs and
records which existing arithmetic switches clear both calibrated failures.

## Replay

Use the model, processor, author source and dependency versions in
[the original capture](printed.md). Set `OUT` to an empty work
directory outside the repository. The raw dumps and GGUF files
require tens of gigabytes. The commands below target a private CPU
worker with four inference threads.

```bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CRISPEMBED_QWEN35_OCR=1 CRISPEMBED_QWEN35_GDN_GROUPED_HEADS=1
export CRISPEMBED_QWEN35_QUANT=1 CRISPEMBED_LIGHTON4B_QUANT=1
export CRISPEMBED_QWEN35_WEIGHT_CACHE=1 CRISPEMBED_QWEN35_VISION_PROBES=1
bash tools/nuqta_ocr_probe_build.sh "$OUT/build" --4b
python3 tools/nuqta_ocr_tokenizer_test.py "$OUT/build/test-nuqta-ocr-tokenizer" "$MODEL/tokenizer.json" --4b
image=tests/regression/images/cc0/arabic_printed_line.png
dir="$OUT/printed"
python3 tools/nuqta_ocr_dump.py "$MODEL" "$UPSTREAM/src/nuqta" "$image" "$dir" --4b
python3 tools/nuqta_ocr_verify.py "$dir" --4b
for kind in f32 f16; do
  python3 tools/nuqta_ocr_convert.py "$MODEL" "$OUT/$kind.gguf" "$kind" --4b > "$OUT/$kind-convert.json"
done
for kind in q8_0 q4_k mixed; do
  args=()
  precision=$kind
  if [[ $kind == mixed ]]; then
    precision=q4_k
    args+=(--tensor-type 'l.layers.*.self_attn.*_proj.weight=q8_0')
    args+=(--tensor-type 'l.layers.0.linear_attn.in_proj_qkv.weight=f16')
  fi
  "$OUT/build/crispembed-quantize" "$OUT/f16.gguf" "$OUT/$kind.gguf" "$precision" --threads 4 "${args[@]}"
done
for kind in f32 f16 q8_0 q4_k mixed; do
  precision=$kind
  if [[ $kind == mixed ]]; then precision=q4_k; fi
  log="$dir/$kind.diff"
  "$OUT/build/test-nuqta-ocr-diff" "$OUT/$kind.gguf" "$dir/official-delta.gguf" \
    --png "$MODEL/tokenizer.json" "$image" > "$log" 2>&1 || test $? = 1
  python3 tools/nuqta_ocr_report.py "$dir/capture.json" "$log" "$precision" --4b > "$dir/$kind.json"
done
```

The conversion verifies both original shard hashes, writes only the
745 main tensors and excludes the separate 15-tensor prediction block.
The quantization comparison uses diagnostic files derived from the
F16 export. The published Q4_K_M decoder and F16 projector use the
separate llama.cpp worker. Compare their outputs in the runtime panel.
