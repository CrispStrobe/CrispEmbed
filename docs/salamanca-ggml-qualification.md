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
