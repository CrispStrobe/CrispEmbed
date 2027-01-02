# Salamanca ByT5 text expansion

The experimental ByT5 route takes literal UTF-8 transcriptions after OCR and predicts expanded text. It uses a byte-token GGML encoder, bidirectional learned relative bias, and a cached GGML decoder with separate encoder and decoder embeddings. The backend holds the encoder result and computes cross-attention K/V directly into persistent tensors. Normal generation reads back only the selected token ID at each step. The standalone probe can also read named taps for parity. Production CLI, bindings, model registry, and release selection have no new entry.

The [source checkpoint](https://huggingface.co/mpilhlt/byt5-salamanca-abbr/tree/ee7a37cfcf3f7ef06e8de23e6e6a982c26319662) is licensed CC BY 4.0 and originates with the School of Salamanca [svsal-poco pipeline](https://github.com/digicademy/svsal-poco). Its configuration has 18 encoder blocks, six decoder blocks, 1,536 hidden units, 768 projected attention units, and 384 vocabulary rows. The model card reports 95.54% exact span accuracy on its held-out Salamanca documents. Dux transfer quality requires its own historical test set. [Model card](https://huggingface.co/mpilhlt/byt5-salamanca-abbr/blob/ee7a37cfcf3f7ef06e8de23e6e6a982c26319662/README.md)

## Reproduce the candidate

Run the converter and reference on an authorized CPU or GPU worker. The converter reads the Safetensors checkpoint without loading PyTorch and writes one tensor at a time. F32 is the reference conversion. The optional F16 conversion keeps RMS norm and relative-position tables in F32.

```sh
python models/convert-byt5-to-gguf.py --model-dir checkpoint --output salamanca-f32.gguf \
  --source https://huggingface.co/mpilhlt/byt5-salamanca-abbr/tree/ee7a37cfcf3f7ef06e8de23e6e6a982c26319662 \
  --license CC-BY-4.0
cmake --build build --target test-byt5-diff
python tools/byt5_parity.py reference checkpoint reference --cases cases.json
python tools/byt5_parity.py compare reference build/test-byt5-diff salamanca-f32.gguf parity.json
```

`cases.json` is a JSON array of literal text strings, each up to 511 UTF-8 bytes plus EOS. The [Dux development cases](validation/byt5-salamanca/graph-development-inputs.json) keep short and longer contexts and both NFC and decomposed input versions. For a synthetic reference, add `--synthetic` to create a two-layer checkpoint of each stack in the model directory. Use a fresh output directory for each run. The three numerical taps go through `crispembed-diff` and cover encoder states, initial logits and every output position on the original decoder history. Generated token IDs and decoded output are checked separately. Compare the minimum per-row cosine with the appropriate [precision threshold](precision-acceptance.md), and retain the separate `1e-4` absolute flag. The tooling compares loaded Transformers embeddings and output head with their source Safetensors bytes.

For direct inference, build the standalone executable and pass an explicit local checkpoint. The command keeps literal UTF-8 bytes and uses the same cached GGML graphs as the probe. It reads a file or stdin, and writes the predicted text to stdout. Invalid UTF-8, unexpected special tokens and generation that reaches the cap without EOS produce an error.

```sh
cmake --build build --target crispembed-byt5
printf '%s' 'videt homo aīam ſuã cupidam' | build/crispembed-byt5 salamanca-f32.gguf -
```

For multiple windows, start one process and keep stdin open. The model loads on the first valid request and stays loaded. Each request gets fresh encoder and decoder state. Send one JSON object with a nonempty string `id` and string `text` per line. Each response is flushed before the next request and echoes the ID with its generated text. The input text keeps its original Unicode form, including embedded newlines passed as JSON escapes. Text is limited to 511 UTF-8 bytes after decoding and the serialized request to 8,192 bytes.

```sh
printf '%s\n' '{"id":"I.30-2a","text":"videt homo aīam ſuã cupidam"}' |
  build/crispembed-byt5 salamanca-f32.gguf --jsonl
```

On invalid input or inference failure the process exits nonzero and reports the 1-based line number on stderr. Previously flushed responses remain valid. The failed request and later requests produce no replies. EOF after the final request closes the stream normally.

## Validation and release gate

Three asymmetric synthetic inputs qualified the initial F32 CPU scalar and graph decoders against Transformers. Before correction, matching greedy IDs concealed encoder and first-logit errors. The bidirectional relative bucket now retains its sign group when clamping distant positions. The ByT5 path also uses F32 tanh GELU instead of the CPU GELU lookup indexed with F16. These tests cover accented and decomposed Latin forms, brevigraphs, and boundary markers. [Initial numerical receipts](validation/byt5-salamanca/synthetic.json)

In the pinned trained-checkpoint replay on Colab CPU, native and Transformers 5.5.0 generated identical IDs and decoded output for `videt homo aīam ſuã cupidam`. The literal input keeps the decomposed combining marks. Both engines produced `videt homo aiudam ſuam cupidam`. The intended expansion is *animam*. The F32 encoder maximum absolute difference was `8.94e-8`. The first decoder logits differed by up to `1.83e-4` against a peak reference magnitude of `40.79`, exceeding the unchanged `1e-4` absolute guard. A separate synthetic Pix2Struct compatibility test produced byte-identical encoder and first-logit outputs between the original and updated source. [Trained-checkpoint and compatibility receipts](validation/byt5-salamanca/salamanca-f32.json)

In the complete CPU graph replay of five Dux development cases, both F32 and corrected F16 matched every generated ID and decoded string from Transformers. Both precisions reported a minimum teacher-logit cosine of 1.0 at the output precision of the diff harness. F32 initial logits improved to `5.34e-5` worst absolute error. One teacher-forced passage reached `1.07e-4`, so the strict absolute flag remains. F16 teacher logits reached `3.73e-2` worst absolute error. The source predicts *animam* in both NFC windows and *aiudam* in both decomposed windows. A fifth case retains the source error *vinous et metallous* for the print abbreviations. [CPU graph results and per-tensor audits](validation/byt5-salamanca/graph-cpu-summary.json)

The generic quantizer first kept 18 ByT5 decoder matrices in F32 under the SentenceTransformer `.dense.*` rule and cast both learned relative-bias tables to F16. The trained-checkpoint replay used a scoped quantizer build to make those decoder FFN matrices eligible and retain the two bias tables byte-identical in F32. On the F16 control this changed 196 out of 254 tensors and reduced the file from 1,385,269,024 to 1,165,856,032 bytes.

New conversions encode those same roles as `dec.*.mlp.{wi_0,wi_1,wo}.weight` and `*.relative_position_embedding.weight`. The standard `crispembed-quantize` handles these names with its existing precision rules. The reader also accepts the earlier ByT5 names. The synthetic Linux CI test exercises the standalone CLI, compares both names through native graph taps, checks retained bias bytes, and verifies quantizer controls for ByT5, Pix2Struct and BERT. The trained-checkpoint receipts refer to their original source commits and tensor names.

The follow-up used a pinned Transformers float32 reference on a Colab T4 GPU and ran the native graph on the worker’s CPU. [Hosted graph results, standalone timing and complete tensor audits](validation/byt5-salamanca/graph-colab-summary.json)

| GGUF precision | Bytes | Lowest teacher-forced cosine | Exact generated IDs |
|---|---:|---:|---:|
| F32 | 2,331,348,224 | 1.0 at report precision | 5/5 |
| Q8_0 | 619,531,552 | 0.99995476 | 5/5 |
| Q4_K class | 346,148,128 | 0.99977613 | 4/5 |
| Q4_K with Q8 encoder FFN outputs | 401,001,760 | 0.99982834 | 4/5 |

All quantized controls retain 56 RMSNorm vectors and two learned relative-bias tables in exact F32, totaling 347,136 payload bytes. The base Q4_K layout uses Q4_0 for 24 FFN outputs because width 3968 is not a multiple of 256. The quantizer’s default policy also keeps 30 attention output projections and the LM head at Q8_0. The separate restoration raises 18 encoder FFN outputs to Q8_0 after observing lower encoder cosine. It improves encoder cosine at a cost of 54,853,632 bytes. The longer decomposed input still changes from upstream *aiudam* to *aiueam*. Q8_0 is the smaller candidate with exact decoded parity across this development panel.

The standalone F32 file and stdin invocations returned exactly the upstream output. In one additional warm-page-cache CPU invocation per precision, the same NFC stdin phrase took 6.014 seconds at F32 and 1.896 seconds at Q8_0, including process and model loading. Both returned the same bytes. This timing covers one input on one worker.

The public [F16 and Q8_0 GGUF development variants](https://huggingface.co/cstr/byt5-salamanca-abbr-GGUF/tree/bba4a9d1986f81b1b2adc12ccd17f11bc1ac2573) were regenerated with the canonical converter and stock quantizer. Both match nine upstream outputs, including two new abbreviation controls and two verbatim preservation controls. The F16 and Q8_0 files were checksum-verified before the repository was made public and again anonymously. The independent folio benchmark remains the gate for default editorial use. Apply expansion candidates to the existing diplomatic-to-reading alignment and keep word joins and critical apparatus in their respective layers.
