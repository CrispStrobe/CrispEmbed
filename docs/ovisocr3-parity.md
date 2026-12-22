# OvisOCR3 runtime comparison

**The shipping CPU path supports a small plain-text input.** A separate
[full-resolution test](#full-resolution-space-paper) matched the Space
paper's entire Python Markdown completion. The installed library retains
its 1,024-patch limit.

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

## Markdown layer comparison

The [40-stage replay](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50736616422)
used the Space processor call with the original snapshot. Both cases
matched the separate Transformers processor invocation on prompt, IDs,
attention mask, modality IDs, pixels and grid. The graph and scalar F16
decoders produced the same completion IDs and EOS as F32 on both cases.
The numerical gate failed on structure. The [160 measurements](../tests/results/qwen35-ocr/ovisocr3-markdown-stages.csv)
include the original CPU variation and calibrated limits.

| Case and decoder | Passed | Vision layer 11 max error | Merger max error | Final norm max error | Worst generated logit error |
|---|---:|---:|---:|---:|---:|
| Columns, graph | 40/40 | 0.07117 | 0.00001156 | 0.001182 | 0.000523 |
| Columns, scalar | 40/40 | 0.07117 | 0.00001156 | 0.001179 | 0.000774 |
| Structure, graph | 31/40 | 0.16534 | 0.00003815 | 0.057207 | 0.008272 |
| Structure, scalar | 31/40 | 0.16534 | 0.00003815 | 0.057147 | 0.032584 |

Both structure runs failed vision block 11, decoder layers 14, 17, 18,
20 through 23 and the final norm. Vision block 11 exceeded its calibrated
limit by 20%. The merger reduced the absolute error considerably. The
first differing boundary above tolerance does not establish a root cause.

## How much resolution matters

The [resolution experiment](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50734675754)
used the original Transformers model, CPU F32, SDPA and the Space Markdown
processor call. The generation limit stayed at 4,096 and all six runs
ended at EOS 248046. The live Space uses CUDA BF16. No live GPU result
is included.

| Page | Patches | Prompt tokens | Output IDs | Character error or disagreement |
|---|---:|---:|---:|---:|
| Two-column, against independent gold | 1,008 | 378 | 672 | 10.84% |
| Same | 4,032 | 1,134 | 689 | 0.64% |
| Same | 18,720 | 4,806 | 689 | 0.64% |
| Space paper, against full-resolution Markdown | 1,008 | 378 | 1,432 | 34.26% |
| Same | 4,032 | 1,134 | 1,543 | 9.06% |
| Same | 14,628 | 3,783 | 1,679 | baseline |

The two-column output at 4,032 patches was token-identical to full
resolution. The paper has no independent gold. Its percentages measure
whitespace-normalized edit distance to the full-resolution Markdown.
Use these results to choose a starting budget for testing. They cover
two pages and cannot define a universal minimum.

## Native replay at 4,032 patches

The [test-only run](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50742245084)
used the same two images and the 4,096-patch ceiling. Both resized to
896 by 1,152 pixels. Native F16 matched the original CPU F32 processor
on the rendered prompt, grid, pixel values, input IDs and modality IDs.
The native output limit was 2,048 new tokens. Both implementations stopped
at EOS 248046 before either limit. Their raw Markdown and every completion
ID matched on each page. The live Space rejected the requested GPU duration,
so these results cover the Space's processor call on CPU.

| Page | IDs including EOS | Prefill stages passed | Minimum cosine | Final norm max error |
|---|---:|---:|---:|---:|
| Two-column | 689 | 39/40 | 0.999999821 | 0.00919533 |
| Space paper | 1,543 | 40/40 | 0.999999940 | 0.00372922 |

The [80 stage records](../tests/results/qwen35-ocr/ovisocr3-markdown-4032-stages.csv)
show one failure. On the two-column input, the worst element of the
decoder's final normalization exceeded its calibrated allowance by 6.9%.
The ceiling remains confined to `test-ovisocr3-markdown-4k`. The current
library still enforces the original 1,024-patch limit.

For reproduction, the [original resolution sweep](../tools/ci-heavy/ovisocr3_resolution.py)
precedes the [native replay](../tools/ci-heavy/ovisocr3_4k.py). Use the same
two input revisions, Markdown task and generation settings. The native
test checks completion hashes from the original sweep. Review both the
stage verdicts and the completion identities before drawing conclusions.

## Full-resolution Space paper

The [hosted CPU replay](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50869715818)
used the original paper at 1,696 by 2,208 processed pixels. The
14,628 patches yielded 3,657 visual tokens and 3,783 total prompt IDs.
The [input and completion checks](../tests/results/qwen35-ocr/ovisocr3-markdown-14628.json)
matched the prompt, grid, modality IDs, input IDs and all 22,468,608
pixel values exactly. Native F16 matched the original Transformers CPU
F32 run on raw Markdown and all 1,679 generated IDs through EOS 248046.
These 5,462 total tokens explain why raising only the patch limit fails.

The first native run [timed out at 4,200 seconds](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50849778360).
Packing keys and values by head and computing independent heads in
parallel took 595 seconds for native inference on the retry. All 12
vision layers checked the last query of every head against scalar
attention. The [stage report](../tests/results/qwen35-ocr/ovisocr3-markdown-14628-stages.csv)
passed 39/40 comparisons. Final decoder normalization had minimum cosine
0.999999762 and maximum absolute error 0.0138526, 2.32 times its calibrated
allowance. This kept CI red. The threshold is unchanged.

Run `tools/ci-heavy/ovisocr3_4k.py --paper-full` with the original
resolution sweep dependencies. Only `test-ovisocr3-markdown-paper`
uses the extended 6,144-token cache and full paper geometry. This is
one example without independent gold. Other Space inputs, GPU BF16
and a bounded production memory policy still need validation.

### Isolating the last normalization on 22 December

The [portable CPU replay](../tests/results/qwen35-ocr/ovisocr3-markdown-14628-norm-stages.csv)
at `1cc35a57a` again matched all 1,679 generated IDs and passed 39 of
40 prefill checks. It used the full Space paper, PyTorch 2.11.0 CPU and
Transformers 5.16.1. The F16 export matched the reviewed digest. The
decoder input already differed by up to 0.000104 after the vision merger.
Maximum error reached 0.000360 at layer 22 and 0.001368 at layer 23.

The [normalization probe](../tests/results/qwen35-ocr/ovisocr3-markdown-14628-norm.json)
first reproduced the Python output byte for byte from the captured layer
23 states and the original RMSNorm weights. It then fed the native states
to that same Python module. Each row uses the same per-element allowance
from the two original Python convolution backends across 3,783 positions
and 1,024 channels.

| Comparison | Maximum absolute error | Elements over allowance | Largest ratio to allowance |
|---|---:|---:|---:|
| Native and Python, each with its own inputs | 0.01439095 | 437 | 5.668 |
| Python RMSNorm applied to the two different inputs | 0.01439047 | 438 | 5.669 |
| Native and Python RMSNorm on identical native inputs | 0.00003052 | 0 | 0.0148 |

At position 3,498, channel 111, Python produced -7.264069 on its own
states and -7.275860 on native states. The native output was -7.275858.
The final operation amplifies earlier differences. The full pipeline
still fails the original gate. The next replay separated the decoder from its input.

### Decoder replay with Python embeddings

The [decoder controls](../tests/results/qwen35-ocr/ovisocr3-markdown-14628-decoder.csv)
used the same full-resolution paper and pinned F16 export as the norm
probe. In each control the native graph starts with an empty cache,
the original positions and either the native or the Python hidden states.
These are prefill comparisons. Only the ordinary native run continued
through generation. That run reproduced the previous norm report byte
for byte and again matched all 1,679 IDs.

| Decoder input | RMS sum | Layer 22 max error | Layer 23 max error | Final norm max error | Checks passed |
|---|---|---:|---:|---:|---:|
| Native | F32 | 0.00036035 | 0.00136805 | 0.01439095 | 24/25 |
| Native | F64 | 0.00036046 | 0.00134945 | 0.01440525 | 24/25 |
| Python | F32 | 0.00001991 | 0.00011349 | 0.00059032 | 25/25 |
| Python | F64 | 0.00001723 | 0.00009489 | 0.00056934 | 25/25 |

Starting at blocks 4, 8, 12, 16, 20, 22 or 23 with the preceding Python
block's output also passed every downstream check. Starting at block 23
alone gave a maximum final norm error of 0.00006077. The F64 control
changes the sum of F32 squares in decoder RMSNorm. It leaves the model
weights, input embeddings and attention positions unchanged.

Replacing the full decoder input reduced maximum final error by a factor
of 24. The next control separated the image and text rows.

### Visual rows and vision block 11

The [row audit](../tests/results/qwen35-ocr/ovisocr3-markdown-14628-vision.json)
checked that every Python merger value occupies its expected decoder
position. Across the 3,657 image rows, 3,669,470 scalar values differed
between native and Python, with maximum error 0.000104. Across the 126
text rows, only 27 values differed, by at most 0.000000030.

The [stage measurements](../tests/results/qwen35-ocr/ovisocr3-markdown-14628-vision.csv)
cover six prefill controls and one ordinary replay. The native decoder
started with a fresh cache each time. The table shows maximum absolute
errors and the final normalization gate. Blocks are numbered from zero.

| Python replacement | First native operation after replacement | Merger error | Final norm error | Final gate |
|---|---|---:|---:|---|
| None | Full native pipeline | 0.00010377 | 0.014391 | Fail |
| Text rows only | Decoder | Unchanged | 0.014373 | Fail |
| Image rows only | Decoder | Bypassed | 0.000585 | Pass |
| Block 11 output | Merger | 0.00000191 | 0.000569 | Pass |
| Block 10 output | Vision block 11 | 0.00001884 | 0.003536 | Fail |
| Block 5 output | Vision block 6 | 0.00005007 | 0.006261 | Fail |
| Embedded patches | Vision block 0 | 0.00007463 | 0.028433 | Fail |

Running just the last vision block on Python states was enough to push
the decoder norm beyond its allowance. The block itself passed its
calibrated check with maximum error 0.005127. Earlier vision blocks
also affect the result. Injecting the embedded patches increased final
error and caused a second failure at decoder layer 23. These controls
identify sensitivity to visual states on one page. They do not prove an
implementation defect or a need for higher precision weights.

Only the ordinary replay generated text. It matched all 1,679 IDs
through EOS and reproduced the prior 39/40 result.

### Inside vision block 11

The [operation replay](../tests/results/qwen35-ocr/ovisocr3-markdown-14628-block11.csv)
starts with the original Python output of block 10. For each of nine
operations the worker compared the native result with a Python hook
before any replacement. The isolated run then supplied the Python
result to the next operation. All nine comparisons passed. Replacing
both the attention residual and the MLP output reconstructed block 11
exactly.

| Operation | Maximum error from block 10 states | Maximum error with matched operation inputs |
|---|---:|---:|
| First normalization | 0.00000477 | 0.00000477 |
| Query, key and value projection | 0.00000477 | 0.00000477 |
| Attention before output projection | 0.00001627 | 0.00001267 |
| Attention after output projection | 0.00001526 | 0.00000393 |
| First residual addition | 0.00001526 | 0 |
| Second normalization | 0.00012016 | 0.00003052 |
| MLP up projection | 0.00127792 | 0.00018311 |
| GELU | 0.00099945 | 0.00000048 |
| MLP down projection | 0.00512695 | 0.00073242 |

The single replacements below keep every other operation native after
the block 10 input. The first tested replacement that cleared the final
decoder check was the attention result just before the output projection.
This span includes rotary positions, attention scores, softmax and the
weighted value sum. The experiment does not distinguish them.

| Python replacement inside block 11 | Final decoder norm max error | Largest ratio to allowance | Result |
|---|---:|---:|---|
| None | 0.00353622 | 1.700 | Fail |
| First normalization | 0.00323486 | 1.555 | Fail |
| Query, key and value projection | 0.00250864 | 1.206 | Fail |
| Attention before output projection | 0.00056839 | 0.204 | Pass |
| Attention after output projection | 0.00065327 | 0.228 | Pass |
| Second normalization | 0.00055552 | 0.250 | Pass |

Each MLP replacement also passed downstream. Small differences entering
the second normalization grow across the MLP. A large down-projection
error alone is insufficient evidence for changing weight precision.

The [unmodified baseline measurements](../tests/results/qwen35-ocr/ovisocr3-markdown-14628-block11.json)
still show one failure at the final norm. Only that baseline generated
text and it matched all 1,679 IDs. All 68 stages shared with the prior
vision replay reproduced the same measurements. Adding the operation
tensors changed the reference GGUF digest. No runtime thresholds,
model files or defaults changed.
