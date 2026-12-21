# OvisOCR3 runtime comparison

**The current CPU port supports a small plain-text input. It cannot run
the Space's example pages at their original geometry.** Matching a short
output does not establish full-page quality.

## Which implementation is being compared?

| Path | Task and inference | Input and output limits |
|---|---|---|
| [Model README](https://huggingface.co/ATH-MaaS/OvisOCR3/blob/5836ee09721235682afe7229595b688e7ba750bb/README.md) and [authors' OmniDocBench script](https://github.com/opendatalab/OmniDocBench/issues/272) | vLLM 0.22.1, Triton GDN prefill, greedy generation. The benchmark script uses document Markdown. | 448 squared to 2,880 squared pixels, up to 16,384 new tokens |
| [Hugging Face Space](https://huggingface.co/spaces/hugging-apps/ovisocr3/blob/971a58106d546add1a230de2dd9936648c600f2b/app.py) | Transformers, CUDA BF16, SDPA, processor chat template. The UI defaults to document Markdown with figure placeholders filtered. | Same requested pixel range, 4,096 new tokens by default, up to 16,384 |
| [Native context](../src/qwen35_ocr.cpp) | Experimental plain OCR. The [tokenizer](../src/qwen35_tokenizer.cpp) binds the plain task. A separate test executable exercises Markdown. | 1,024 visual patches, 4,096 total context tokens including input |
| [Paired Markdown smoke](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50669847394) | Transformers eager CPU F32 and native CPU F16, two authored 512 by 512 images. Both used the model's Markdown prompt. | 256 new tokens. Both ended normally at 65 and 125 IDs including EOS 248046. |

The Space and pinned model ship identical plain and Markdown task files.
Comparing [our checkpoint](https://huggingface.co/ATH-MaaS/OvisOCR3/tree/5f6ce6932efee9ec10c30746db55bd780214b7fd)
with [the newer revision](https://huggingface.co/ATH-MaaS/OvisOCR3/tree/5836ee09721235682afe7229595b688e7ba750bb)
found changes to the README and evaluation metadata only. Both have the
[recorded checkpoint SHA-256](ovisocr3-document-protocol.json). The
[existing T4 vLLM check](../tests/results/qwen35-ocr/ovisocr3-vllm-reference.json)
covers plain OCR with forced FP16 and Triton attention.

## Geometry

Applying the [native resize rule](../src/qwen35_image.cpp) to the five
[Space example files](https://huggingface.co/spaces/hugging-apps/ovisocr3/tree/971a58106d546add1a230de2dd9936648c600f2b/examples)
gives 6,120 patches for handwriting, 9,744 for the financial table, 14,352
for the magazine and 14,628 each for the textbook and paper. These are
16 by 16 pixel patches before the four-to-one spatial merge. The native
OvisOCR3 path rejects oversized images. The OvisOCR2 fitting option does
not extend it.

Across the [1,651 OmniDocBench page dimensions](https://huggingface.co/datasets/opendatalab/OmniDocBench/blob/aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec/OmniDocBench.json)
the same calculation gives 1,872 minimum, 14,628 median, 32,292 maximum.
Zero pages fit. This is a geometry calculation from annotations. No OCR
was run on those pages.

The upstream pixel ceiling is a maximum, not a required input size.
The Space paper rounds to 1,696 by 2,208 pixels, or 3.74 megapixels.
A 4,194,304-pixel ceiling (16,384 patches) would preserve the reference
geometry of 1,430 of the 1,651 pages. That leaves a separate context
constraint. At four patches per visual token, the paper alone consumes
3,657 of 4,096 current context slots before prompt text and completion.
Increasing only the image limit would still truncate long outputs.

A smaller budget may work for a particular document. Compare multiple
resolutions on the same input with a fixed prompt and generation cap.
Check completeness and accuracy against independent annotations. Matching
the full-resolution transcript alone cannot prove that it is correct.

[OmniDocBench](https://github.com/opendatalab/OmniDocBench#evaluation)
averages text edit similarity, table TEDS and formula CDM for its overall
score. Reading order is reported separately. Our column-order CER counts
displaced text. The strict Markdown test also checks table roles and
figure boxes that the Space can filter out. Keep the raw output, the
filtered Markdown and the benchmark metrics separate.

## Plain OCR per-stage results

The [archived native comparison](../tests/results/qwen35-ocr/ovisocr3-native-model.json)
used a single 448 by 448 image reading Hello OCR and 12345. Both precisions
matched all nine IDs and EOS. Below are the maximum absolute errors against
[the original F32 modules](../tests/results/qwen35-ocr/ovisocr3-original-reference.json).
The decoder rows use the full native frontend.

| Boundary | F32 | F16 |
|---|---:|---:|
| Packed pixels | 0 | 0 |
| Vision block 11 output | 0.06396484 | 0.06225586 |
| Block 11 MLP up and activation | 0.01242065 | 0.01187134 |
| Block 11 MLP down | 0.06408691 | 0.06250000 |
| Final vision merger output | 0.00002760 | 0.00002992 |
| 24 decoder layers during prefill | 0.00063848 | 0.00053000 |
| Decoder prefill final norm | 0.00283813 | 0.00220180 |
| Prefill logits | 0.00006866 | 0.00005722 |
| Cached-step logits | 0.00005722 | 0.00006294 |
| Full-prefix logits | 0.00011492 | 0.00006485 |
| Nine generated score vectors | 0.00009155 | 0.00008392 |

All 1,590 reported minimum cosines rounded to 1.000000000. The other
72 diagnostic traces report a global cosine only. The rows include
repeated controls. Twenty measurements exceeded 0.002 absolute error
across both precisions, eight in vision and twelve in repeated decoder
norm checks. They passed the [calibrated comparison](../tests/qwen35_parity.h)
using measured variation between original CPU backends. Cosine rounding
does not imply bitwise equality.

Export the complete measurements from the pinned receipt. Omit
`--omnibench` to skip the optional annotation check.

```sh
python tools/ovisocr3_stage_report.py --csv stages.csv --omnibench OmniDocBench.json
```

For the independent Markdown comparison see the [replay guide](../tests/regression/README.md#ovis-reference-replay).
The original paired run checked inputs, completions and every generated
logit vector. The plain OCR layer figures above cannot be transferred to
Markdown or to a different resolution.
