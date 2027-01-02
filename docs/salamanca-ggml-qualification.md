# Salamanca text post-processing qualification

The [Salamanca abbreviation expander](https://huggingface.co/mpilhlt/byt5-salamanca-abbr/tree/ee7a37cfcf3f7ef06e8de23e6e6a982c26319662) and [boundary classifier](https://huggingface.co/mpilhlt/canine-salamanca-boundary-classifier/tree/5502953e716422f146b277b7f8967d33fef011f3) are distinct model ports. Both checkpoints declare CC BY 4.0. Use the existing [precision acceptance](precision-acceptance.md) and [contribution and replay protocol](ocr-agent-protocol.md). The existing [Dux development panel and upstream results](https://github.com/CrispStrobe/CrispFolio/pull/477) cover both models on the same print edition. Freeze independent examples before selecting a precision recipe.

| Model | Full native path | Decisive output |
|---|---|---|
| ByT5 | UTF-8 byte IDs; encoder with bidirectional relative-position buckets; cross-attention K/V graph on the backend; cached causal decoder; independently loaded, untied token embeddings and output head | Logits at every compared output position on identical decoder history, followed by independently generated IDs, EOS, and exact UTF-8 text |
| CANINE | Unicode codepoint IDs; hash, position, and type embeddings; character attention; strided projection with CLS preservation; molecule encoder; indexed upsampling and projection; final attention and binary head | Raw logits for all line pairs, published-threshold decisions, and the margin for disagreeing decisions |

Use the [pinned ByT5 checkpoint receipt](https://github.com/CrispStrobe/CrispEmbed/blob/ed7d10de39ee53e2a0e7998796508aa77c88894d/docs/validation/byt5-salamanca/salamanca-f32.json) and the [CANINE CPU reference and conversion](https://github.com/CrispStrobe/CrispEmbed/pull/467) as initial controls. Preserve the decomposed ByT5 failure. Compare the same short and long windows with NFC and decomposed input as separate cases. For CANINE, use fixed 128-codepoint padded sequences, 40 codepoints on either side of the boundary, and the threshold stored with the checkpoint. Include a large-margin false-join example from the Dux panel in task evaluation.

## Graph and precision comparisons

1. Run heavyweight builds and model sweeps on Kaggle CPU or Colab, using `GGML_NATIVE=OFF` and `CRISPEMBED_NATIVE=OFF` for the portable CPU arm. Keep model weights, graph dumps and compiled artifacts on the worker, and retrieve the compact receipts. Record the port commit, original checkpoint and processor revisions, GGML revision, file digests, exact commands, backend placement, threads, and peak memory. Verify that every arithmetic operation through the decisive output runs in a GGML graph. Profile prefill and subsequent decode steps separately for ByT5. For CANINE measure batch-one and repeated batches, including padding.
2. Bake upstream float references and replay the same inputs through the native F32 graph. Run actual `crispembed-diff` over the named stage taps. Keep the final-output cosine and strict absolute diagnostics separately. A single scalar CANINE logit has almost no cosine resolution. Compare the vector of raw logits across the complete panel alongside per-pair absolute errors, signs and threshold decisions.
3. Use actual `crispembed-quantize` to compare F16, Q8_0 and Q4_K against the F32 baseline and the pinned original. Record storage type and raw payload digest for every tensor. Keep the complete list of eligibility fallbacks, including differently shaped embeddings or narrow heads. Include graph compute and cache precision separately.
4. Restore one group at a time using `--tensor-type GLOB=TYPE` and replay the same panel. Candidate groups include embeddings, relative position bias, attention and FFN projections, norms, and the head. Pick groups based on the first measured divergence. Record decisions on individual tensor types, added bytes, latency, memory, final cosine and decoded agreement. Keep calibration and holdout results separate and retain failed alternatives.

The precision policy uses minimum final-output cosine above 0.99 for F32, 0.98 for F16, 0.97 for Q8_0 and 0.94 for Q4_K. Also report the minimum stage cosine, absolute errors, decoded decisions and missed coverage. The ports qualify model execution separately from the editorial accuracy of the checkpoint.

## Tensor storage receipts

The read-only auditor hashes the stored payload without dequantizing it. For example, an isolated ByT5 encoder-embedding restoration trial can record its actual type and confirm that the original bytes survived the C quantizer.

```sh
crispembed-quantize source-f32.gguf trial-q8.gguf q8_0 --tensor-type 'enc_emb.weight=f32'
python tools/salamanca_quant_audit.py source-f32.gguf trial-q8.gguf trial-tensors.json \
  --expect-type 'enc_emb.weight=F32' --keep-exact 'enc_emb.weight'
```

Use the receipt beside the quantizer logs and model-specific diff. An unaligned GGML row can force a type fallback. A higher-precision storage type alone provides no evidence that restoring that tensor improves output. Use restoration pairs on the same inputs to measure the effect.

## Measured CPU results

| Port | Q8_0 file bytes | Final logit cosine | Exact agreement with the pinned original |
|---|---:|---:|---:|
| ByT5 | 619,531,552 | 0.9999547601 minimum on matched histories | 5/5 generated token sequences |
| CANINE | 126,879,360 | 0.999897599 over the complete logit vector | 52/52 threshold decisions |

F32 and F16 agree with the original decisions or generated sequences for all tested cases. On the same held-input CLI probe, ByT5 Q8_0 produced the same stdout in 1.896 seconds versus 6.014 seconds at F32, including loading with warm file pages. On the same 52 inputs and two-thread Colab CPU, CANINE Q8_0 ran without stage taps in 19.060 seconds versus 29.980 seconds at F32. [ByT5 graph and receipts](https://github.com/CrispStrobe/CrispEmbed/pull/468) · [CANINE native summary](https://github.com/CrispStrobe/CrispEmbed/blob/44c785456613975556dd78caea43b772c77897b7/tests/results/salamanca-canine/20270101/native/summary.json)

ByT5 Q8_0 retains 56 RMSNorm vectors and two learned relative-position bias tables in F32. Its 346,148,128-byte Q4_K-class variant changed one generated sequence despite a minimum teacher-forced cosine of 0.999776125. Restoring the 18 encoder FFN output matrices from Q4_0 to Q8_0 costs 54,853,632 bytes and improves encoder and logit cosine. The changed sequence persists.

CANINE Q4_K keeps all decisions with final cosine 0.998010993 and maximum raw-logit error 2.434596. The eight width-96 hash embeddings are already stored at Q8_0 by the actual quantizer. Restoring the four final molecule-layer matrices to Q8_0 costs 3,538,944 bytes and improves the worst-stage cosine from 0.903384507 to 0.918685794 and raw-logit RMS error from 0.74257 to 0.60176. The maximum absolute error is 2.46490 after restoration. The F32 classifier head retains its exact payload in the audited variants.

Q8_0 is the compact candidate supported by both development panels. Use independent folios and near-threshold controls before picking a default for CrispFolio.

## Public GGUF release

| Model | F16 bytes | Q8_0 bytes | Q8_0 final cosine | Q8_0 exact matches |
| --- | ---: | ---: | ---: | ---: |
| [ByT5 abbreviation expansion](https://huggingface.co/cstr/byt5-salamanca-abbr-GGUF/tree/bba4a9d1986f81b1b2adc12ccd17f11bc1ac2573) | 1,165,855,968 | 619,531,488 | 0.9999547601 | 9/9 generated outputs |
| [CANINE line-boundary classifier](https://huggingface.co/cstr/canine-salamanca-boundary-GGUF/tree/a621f799ee21871350a775666eac6e54e84235ae) | 238,300,800 | 126,879,360 | 0.999897599 | 52/52 source decisions |

Both F16 builds matched all respective outputs and showed a final cosine
of 1 at the report precision. The CANINE absolute logit errors reached
0.0109310 in F16 and 0.780997 in Q8_0. The ByT5 teacher-logit errors reached
0.037285 and 1.80813. Both ByT5 variants exceeded the strict absolute
diagnostic on all nine cases while preserving the original output.
The original model reproduced the older Dux expansion errors and passed
the four added abbreviation and plain-text controls. The release qualifies
the native execution on the development panels.

The stock quantizer emitted standard GGUF file types. ByT5's new tensor
names preserve both learned relative-bias tables and the RMSNorm vectors
in F32. CANINE retains the F32 classifier head and arithmetic vectors.
[Publisher](../tools/publish_salamanca.py) ·
[Release and checksum receipts](../tests/results/salamanca-release/)

## Graph optimization comparisons

The ByT5 decoder already launches one GGML graph per token and keeps encoder
states, self-attention K/V and cross-attention K/V on the backend. Its normal
generation reads back one token ID. [Unlimited-OCR-2 fused decoding](https://github.com/CrispStrobe/CrispEmbed/commit/7ba691a6cf9db0b8baec6af6af91c938ef5dc9fa)
yielded 1.13–1.32× on T4 and a change within measurement noise on CPU. ByT5
already implements that launch consolidation. The [TeleOCR and MinerU
shared implementation](https://github.com/CrispStrobe/CrispEmbed/blob/64193364c2d692b8874561c24a73e2b7cb96963c/src/qwen2vl_ocr.cpp#L4132)
uses persistent decode graphs in 256-token buckets. Applying that to ByT5
requires matching its F32 attention and learned relative-position bias.

The [ByT5 cross-attention trial](https://github.com/CrispStrobe/CrispEmbed/blob/e2cb36a515ed6288aad6e411139066b45f8aaab4/docs/validation/byt5-salamanca/cross-layout/README.md)
packs the reusable F32 cross-attention operands in the setup graph. At 512
encoder tokens the baseline materializes 18 MiB of these operands per output
token. That figure describes tensor sizes. The candidate matched all nine
released Q8_0 inputs byte-for-byte across the two native graphs, including
the intermediate tensors, generated IDs and decoded output. The synthetic
boundary tests also passed for F32 and Q8_0 up to 512 encoder tokens.

| Input | Decode after the first token, baseline / trial | Full CLI, baseline / trial |
| --- | ---: | ---: |
| 30 UTF-8 bytes | 584 / 571 ms | 1.960 / 1.937 s |
| 136 UTF-8 bytes | 2,947 / 2,664 ms | 9.012 / 6.985 s |

These are medians after warm-up over three alternating repetitions per
arm, with two native CPU threads and the same released Q8_0 file. The
136-byte input used 130 subsequent decode steps. Its decoder median fell
9.6%. End-to-end times varied substantially between repetitions. The
candidate remains on its own branch while the optimization awaits
confirmation on more input lengths and backends. [Raw timing receipt](../tests/results/salamanca-release/byt5-graph-comparison.json)

CANINE already packs QKV in 13 full-query blocks and both convolution
kernels, evaluates only the final CLS query and reuses the allocated graph.
[PP-OCRv6's grouped batch graph](ppocrv6_batch_graph.md) measured 54.9 ms
against 118.6 ms for three same-width inputs on Metal, with scalar-identical
results. The comparable CANINE experiment uses batches of 1, 2 and 4 and its
existing fixed padding. Verify the raw logits and near-threshold decisions
with the same corpus for every arm. CANINE's upsampling projection reads
a neighborhood of activations, so shortening padding needs a separate parity
test over the projection and logits.

The hosted [CANINE batch trial](https://github.com/CrispStrobe/CrispEmbed/blob/5654d94669dec2058e7a96933715bfdc62fab4fa/docs/salamanca-canine-boundaries.md#fixed-shape-native-batches)
retained every scalar logit and join decision for the F16 and Q8_0
development panels. Batch two reduced median Q8_0 CPU CLI time by 5.7%.
Batch four had a smaller median gain and greater variation.

The [TeleOCR and MinerU quantizer sweeps](qwen2vl-q4k-recipes.md) first audited
the actual stored types and then lowered one tensor group at a time from a
passing base. This is directly applicable to Salamanca. In ByT5 a 3,968-wide
FFN output cannot use Q4_K and falls back to Q4_0. A controlled IQ4_NL
comparison on those rows is justified by MinerU's result with its narrow
decoder. For CANINE, the smaller Q4_K layout retained the 52 decisions but
lost fidelity in the final molecule block even with Q8_0 hash embeddings.
A larger near-threshold panel is needed to evaluate a smaller release.

## CPU runtime comparison

In the [Colab comparison](../tests/results/salamanca-backends/README.md),
ONNX Runtime F32 matched all 52 PyTorch CANINE join decisions and reduced
median runtime from 14.02 s for GGML Q8_0 to 11.57 s. Peak RSS increased
from 135 MiB to 707 MiB. Dynamic INT8 took 7.01 s and changed one join
at the released threshold despite a 0.998578 logit cosine. GGML Q8_0
remains the local choice. F32 ONNX is an option for hosted CANINE runs.

Keeping the native ByT5 Q8_0 model loaded saved 11% on the four-window
probe and preserved all 12 decoded outputs byte for byte.

The [same-shape float32 replay](../tests/results/salamanca-cpu-profile/README.md)
with release kernel settings brought GGML to 12.55 s versus 12.61 s
for ONNX Runtime over 52 pairs. ONNX's inference phase was faster and
its peak RSS was higher. The associated Q8_0 CPU profile attributed
94% of elapsed operator time to matrix multiplies. Repacking the 60
eligible matrices with GGML's existing CPU kernels cut Kaggle runtime
by a further 27% while preserving all 52 join decisions.
