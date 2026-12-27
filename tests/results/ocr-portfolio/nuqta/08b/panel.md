# Nuqta 0.8B native PNG and tokenizer checks

This diagnostic reads trusted line crops. The desktop worker uses a
[separate llama.cpp path](native-cpu.json). The native probe uses the
original model converted to a test GGUF plus its pinned tokenizer.
It stays outside the registry.

The [fixture labels](panel-truth.json) cover one existing [CC0 line](../../../../regression/images/cc0/arabic_printed_line.png),
two synthetic lines ([digits](digits.png) and [marks](marks.png), DejaVu
Sans) and the [development invoice](invoice.md). The three additional
crops test the attention candidate selected on the invoice. The two
synthetic lines share a rendering style with earlier development samples.
This panel cannot establish performance on independent documents.

`--png` loads the PNG, composites transparency over white, builds the
as-written prompt with thinking disabled and expands the image marker.
It compares RGB and prompt IDs exactly against the original before running
the graph. It decodes the original IDs and checks the UTF-8 bytes.
`--read` needs no reference. It generates greedily and writes the text
only after a stop ID within 256 tokens. The original capture cap is 64.

Use only small PNGs that decode to 8-bit channels and need no page
preparation. The reader rejects 16-bit samples, files over 16 MiB,
dimensions above 32768, images over 2.4 MP, page shapes requiring
resizing and grids above 1024 patches. Negative controls rejected an
oversized patch grid, a non-image, a wrong tokenizer, a mismatched
reference and a disabled OCR gate.

## Findings on 27 December 2026

The [receipt](panel.json) records the portable CPU probe at `1996b3aaa`,
ggml `1954f130d2ba20a40cd026b321edb61603b67906`, GCC 13.3 on
AMD EPYC 7B12 with four threads and native tuning and BLAS disabled.
Jobs overlapped, so the times cannot support a latency comparison.
The five weight hashes match the [invoice experiment](invoice-diff.json).
The tokenizer adds 19,989,325 bytes to the model size.

Original BF16 and eager F32 agreed through EOS on all four crops.
All 20 native comparisons had exact RGB, prompt IDs, greedy token IDs,
decoded bytes and stop ID 248046. The mixed-precision reader also
reproduced the four texts independently. Exact recognition was 3/4.
On the marked line both the original and the native output read
**الوَتَائِقِ** for **الوَثَائِقِ**, one edit in 33 NFC code points.
The combining mark sequences matched. Both dates and numbers were exact.
The tokenizer checks covered 256 image token counts, 14 text examples
and 492 decode sequences including all 248,077 assigned IDs in batches.

These are minima over every generated score row on the original prefix.
The last column counts strict and calibrated failures for the F32 baseline.
The invoice baselines come from the earlier replay. This run repeated
the mixed-precision invoice and tested the normalization control.

| Input | IDs including EOS | Q8_0 | Q4_K | Q4_K with Q8 attention | F32 strict / calibrated |
|---|---:|---:|---:|---:|---:|
| Printed line | 6 | 0.999591 | 0.977386 | 0.983622 | 4 / 4 |
| File number and date | 29 | 0.999603 | 0.967525 | 0.976034 | 2 / 0 |
| Diacritics | 19 | 0.999353 | 0.964323 | 0.970044 | 4 / 3 |
| Development invoice | 29 | 0.999597 | 0.967956 | 0.979664 | 4 / 0 |

All score minima passed their [precision gates](../../../../../docs/precision-acceptance.md).
F32 and F16 minima rounded to one. The 32 Q8_0 attention projections
added 29,360,128 bytes to Q4_K and improved every minimum without
changing text. Their combined test model and tokenizer total 742,275,949
bytes. No precision recipe is selected.

Intermediate errors remain material. On the marked line the mixed run's
cached first recurrent state had whole-tensor cosine 0.999118 and worst
row cosine −0.999872. Both values matched plain Q4_K. Full attention
first occurs after this layer. The worst whole-tensor intermediate on
that crop changed from layer 25 prefill value cache (0.960407) to the
prefill decoder norm (0.972387). Inspect recurrent state rows and longer
decode histories before relying on these isolated score comparisons.

## Vision controls

For the printed F32 case, normalized patches were exact. Patch embedding
differed by at most 0.00000668. The first strict failure was block 11's
MLP up projection (0.005325 at row 234). The down projection and block
output reached 0.026489. The [existing calibration](../../../../qwen35_parity.h)
permits 0.002 plus twice the original backend variation at those vision
stages. The block output allowance was 0.018296. On the marked case the
up projection missed the strict gate at row 248 but passed calibration.
Activation reached 0.004700 against 0.004533 allowed. The block output
reached 0.024414 against 0.014329 allowed. The corresponding F16 runs
retained two and three calibrated failures respectively.

| F32 vision setting | Printed calibrated failures | Diacritics calibrated failures |
|---|---:|---:|
| Default | 4 | 3 |
| SOURCE_INTERPOLATION | 2 | 3 |
| CASCADE_NORM | 0 | 3 |
| PRECISE_NORM | 0 | 3 |
| PRECISE_ATTN | 4 | 2 |

The prefill controls used 122 comparisons. The cascade setting ran
through EOS on all four crops, with zero calibrated
failures on digits and invoice. The marked case still failed three
checks. No single tested switch resolved both inputs. No thresholds,
shared graph settings or runtime defaults changed.

## Replay

From the repository root, initialize the pinned ggml submodule with
`git submodule update --init ggml`. Use the [invoice instructions](invoice.md#replay-on-a-linux-cpu-worker)
through the creation of `attn.gguf`, including the environment exports,
build, invoice capture and verification. Use a fresh output directory.
Keep the five GGUF files together. Use Python 3.11 or newer with the
[capture versions](invoice-capture.json).

```bash
set -euo pipefail
panel=tests/results/ocr-portfolio/nuqta/08b
log="$OUT/log"
mkdir -p "$log"
probe="$OUT/build/test-nuqta-ocr-diff"
tokenizer="$MODEL/tokenizer.json"
python3 tools/nuqta_ocr_tokenizer_test.py "$OUT/build/test-nuqta-ocr-tokenizer" "$tokenizer"
(cd "$OUT" && sha256sum f32.gguf f16.gguf q8_0.gguf q4_k.gguf attn.gguf > weights.sha256)
for name in printed digits marks invoice; do
  image="$panel/$name.png"
  if [[ $name == printed ]]; then image=tests/regression/images/cc0/arabic_printed_line.png; fi
  variants=(attn)
  if [[ $name != invoice ]]; then
    python3 tools/nuqta_ocr_dump.py "$MODEL" "$UPSTREAM/src/nuqta" "$image" "$OUT/$name"
    python3 tools/nuqta_ocr_verify.py "$OUT/$name"
    variants=(f32 f16 q8_0 q4_k attn)
  fi
  ref="$OUT/$name/official-delta.gguf"
  for kind in "${variants[@]}"; do
    "$probe" "$OUT/$kind.gguf" "$ref" --png "$tokenizer" "$image" > "$log/$name-$kind.diff" || test $? = 1
  done
  CRISPEMBED_QWEN35_VISION_CASCADE_NORM=1 "$probe" "$OUT/f32.gguf" "$ref" \
    --png "$tokenizer" "$image" > "$log/$name-cascade.diff" || test $? = 1
  "$probe" "$OUT/attn.gguf" --read "$tokenizer" "$image" > "$log/$name.txt" 2> "$log/$name.stderr"
done
python3 tools/nuqta_ocr_panel.py "$OUT" "$MODEL" > "$OUT/panel.json"
```

The report checks pinned weights, input hashes, prompt token counts,
decoding against the original tokenizer and independent output bytes and
stop metadata. The log hashes include timing and memory measurements that
vary between runs. The diagnostic returns 1 for strict failures and 2 for
invalid or incomplete input. Run the prefill controls separately with
`"$probe" "$OUT/f32.gguf" "$ref" --prefill` and one
`CRISPEMBED_QWEN35_VISION_*` environment variable set to 1 at a time.
