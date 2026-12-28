# Nuqta validation status

The [0.8B](08b/native-cpu.json) and [4B](4b/native-cpu.json) checks compare a
standalone worker with the same llama.cpp GGUF backend through llama-server.
The [page comparison](document-cpu.json) measures recognition on a small
development sample. The [0.8B original comparison](08b/invoice.md)
tests the isolated CrispEmbed graph with original prompt IDs on one crop.
The [PNG and tokenizer comparison](08b/panel.md) extends that graph to
four crops with independently generated prompt IDs and decoded output.
The [vision replay and cache measurements](08b/isolation.md) repeat
the F32 checks on a second CPU and test a single recurrent matrix.
The [float64 projection control](08b/patch.md) isolates the first
vision difference. The [recurrent history trial](08b/history.md)
tracks three layers through EOS and adds a two-line crop. The
[operator comparison](08b/operators.md) separates local vision and
recurrent errors from those propagated through the graph. The
[vision replay through generation](08b/propagation.md) and [layer 1
cache replay](08b/cross.md) follow those effects over three crops.
The [prefill trace](08b/prefill.md) isolates the layer 0 output
projection and tests a 1 MiB precision increase through EOS. The
[PDFium controls](08b/pages.md) measure the same change on four small
pages and compare whole-page and separate line reads. The
[4B original comparison](4b/printed.md) covers the original model and
a native grouped recurrent core on the printed crop. The
[full 4B decoder](4b/full-decoder.md) compares F32, F16 and three
quantized variants through EOS.
Both sizes remain experimental and opt-in. The [four published aliases](experimental-downloads.md)
use the unified CPU runtime. The [4B vision replay](4b/vision23.md)
and [two-column form](4b/delivery-page/README.md) separate matching
token decisions from unresolved intermediate differences.

| Evidence | Status |
|---|---|
| GGUF pairing, two synthetic controls | Verified for both sizes |
| Matched prepared pixels, short page diagnostic | Default server and worker disagree on row 150 for both sizes. Removing the server checkpoint split reproduced both worker outputs. |
| Original checkpoint intermediates and scores | Five 0.8B crops, four small synthetic PDF pages and the 4B printed line, invoice, room card and bounded two-column form verified. Full-resolution native replay remains open. |
| Portable native F32/F16 parity and quantized comparison | 0.8B F32 and two mixed variants matched original IDs on five crops. Calibrated vision failures varied by CPU and crop. The isolated 4B recurrent core passed both cache tests. Thirteen full native 4B runs matched all 214 original decisions on the printed line, invoice and room card. F32 and F16 passed calibrated checks on the printed line. F16 had one calibrated vision failure on each additional image. |
| Higher-precision tensor selection and held-out page quality | Q8 attention improved score minima on three additional crops. F16 on one recurrent matrix reduced layer 0 negative rows from 1,084 to 28 over 139 continuation steps. On layer 1, Q8 and F16 left one and zero negative rows with original inputs and caches over 51 continuation steps. Both retained negative rows at every step in the complete graph. Q8 on layer 0 output reduced layer 1 negative rows from 1,120 to 520 with Q8 layer 1 QKV. On four small pages the 1 MiB change left the transcripts unchanged. Separate strip reads recovered all 12 lines at 42% higher native wall time. No accepted recipe. |

## Extending the original capture

Follow the [OCR protocol](../../../../docs/ocr-agent-protocol.md). Freeze
each original model and processor revision, weights, tokenizer, exact
rendered prompt with thinking disabled, stop IDs, resize policy, input
hashes, library versions and decoding parameters. Obtain the author's
original output independently of the Q4 artifacts. Separate the source
model's BF16 behavior from the F32 eager control. Test the original
processor and file-to-text path as well as replaying identical RGB bytes.

Use [the full Qwen3.5 dumper](../../../../tools/dump_qwen35_ocr_reference.py)
as the hook pattern. Its CLI profiles are LightOn and OvisOCR2. Neither
is a Nuqta preset. Verify the Nuqta template, image processor and layer
map against the actual upstream implementation. Capture RGB, normalized
patches and grid, IDs and modality labels, vision blocks, merger, position
IDs, decoder embeddings, every recurrent or attention block, KV and
recurrent state, final norm and logits. Capture prefill, a cached step,
a fresh full-prefix control and every generated score row through EOS.
Keep generated IDs and decoded bytes. Write the tensor archive, JSON
metadata and separate GGUF reference. Reject missing or nonfinite stages.
The [bounded page dumper](../../../../tools/dump_qwen35_ocr_page_reference.py)
requires a checked anchor and a compatible patch budget.

The current [Qwen loader](../../../../src/qwen35_ocr.cpp) assumes a periodic
attention map and 24 or 32 decoder layers. Nuqta uses 26 or 34 layers and
irregular full attention. Its additional prediction block is separate.
Count probes from the verified model configuration. Reusing the existing
loader, tap count or tensor names without validation would invalidate a
comparison.

## Compare native intermediates and decisions

Use a portable CPU build with `GGML_NATIVE=OFF` and
`CRISPEMBED_NATIVE=OFF`. A model-specific C++ test calls
[`crispembed_diff::Ref`](../../../../src/crispembed_diff.h) on corresponding
named tensors. Require exact coverage, shapes, lengths and finite values.
Record first failure, worst row, per-row minimum and whole-tensor cosine,
maximum and mean absolute error, RMS and both norms. The existing
[Qwen diagnostic](../../../../tests/qwen35_parity.h) uses 0.99999 minimum
cosine and 0.002 absolute error with limited, independently measured
backend allowances. Preserve strict diagnostics separately from the
[precision acceptance criteria](../../../../docs/precision-acceptance.md).

Follow [test-qwen35-quant](../../../../tests/test_qwen35_quant.cpp) by
scoring each position on the original token history, then generating
freely. Inspect strict failure counts, IDs, decoded text and stop status
even on a successful exit. Record top candidates and margins around the
first different ID. Reset state, inject one original boundary and check
the unchanged prefix. Retain the untouched baseline. For compact row 150,
the first generated difference at 0-based index 125 on 0.8B changed a
digit. Reproduce the server split and unsplit controls before attributing
that difference to a weight group.

## Choose a precision recipe

Start with the unquantized conversion from the pinned original. Establish
F32/F16 controls and independently generate Q8_0 and Q4_K baselines. The
published Q4_K_M split pair cannot restore lost precision. Use
[`crispembed-quantize`](../../../../tools/quantize.cpp) on an admitted
CrispEmbed conversion. A generic invocation for one measured group is

```sh
crispembed-quantize "$SOURCE_F16" "$TRIAL" q4_k --tensor-type "$GROUP=q8_0"
```

Select `GROUP` from the converted inventory. Generic overrides use glob
matching and the last match wins on eligible matrices. Check built-in
guards, aliases, tensor types and row-width fallbacks in the actual file.
Restore one class at a time from the higher-precision source, holding the
rest fixed. Measure the embedding and tied head if applicable, vision
merger, GDN projections, attention projections and FFN down projections.
Retain sensitive norms and positional parameters. Compare Q6_K, Q8_0 or
F16 where supported. The [LightOn4B calibration](../../../../docs/lighton4b-gdn-projection-sensitivity.md)
favored different projection classes for table and Arabic first-score
error. Those findings suggest experiments, without establishing a Nuqta
recipe. Record the added bytes, peak memory, speed, worst logits, free
text, numeric fields and EOS before selecting a candidate on calibration
data. Freeze it before testing independent pages.

The minimum decisive logit cosine over all frozen cases and generated
positions must **exceed** 0.99 for F32, 0.98 for F16, 0.97 for Q8_0
and 0.94 for Q4_K including mixed recipes. Missing positions cannot pass.
The [compact OCR gates](../../../../PLAN.md#compact-ocr-support-and-quality-gates)
also require the complete package below 3,000,000,000 bytes. A held-out
page above 3% CER or an incomplete result leaves that class experimental.
Untested classes remain unqualified. The upstream pairs total 764,582,208
and 3,572,099,072 bytes respectively. Only the smaller pair fits the size
limit. Neither has a qualifying held-out page panel.
