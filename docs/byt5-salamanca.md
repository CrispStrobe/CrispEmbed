# Salamanca ByT5 text expansion

The experimental ByT5 route takes literal UTF-8 transcriptions after OCR and predicts expanded text. It reuses the Pix2Struct decoder, with a byte-token encoder, full bidirectional relative-position attention, and separate encoder and decoder embeddings. Both source embedding tables and the untied LM projection are retained. The candidate runs through a standalone probe. Production CLI, bindings, model registry, and release selection have no new entry.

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

`cases.json` is a JSON array of literal text strings, each up to 511 UTF-8 bytes plus EOS. For a synthetic reference, add `--synthetic` to create a two-layer checkpoint of each stack in the model directory. Use a fresh output directory for each run. The comparison measures input IDs, encoder states, first-step decoder logits, every greedy token ID, and decoded text. Its default absolute-error gate for F32 arrays is `1e-4`. Add `--ggml-decode` to exercise the cached decoder graph on CPU. The tooling compares loaded Transformers embeddings and output head with their source Safetensors bytes, including when a Transformers configuration constructor defaults to tying.

## Validation and release gate

Three asymmetric synthetic inputs qualified the F32 CPU scalar and graph decoders against Transformers. Before correction, matching greedy IDs concealed encoder and first-logit errors. The bidirectional relative bucket now retains its sign group when clamping distant positions. The ByT5 path also uses F32 tanh GELU instead of the CPU GELU lookup indexed with F16. These tests cover accented and decomposed Latin forms, brevigraphs, and boundary markers. They establish the runtime plumbing and keep the original checkpoint qualification separate. [Numerical receipts](validation/byt5-salamanca/synthetic.json)

In the pinned trained-checkpoint replay on Colab CPU, native and Transformers 5.5.0 generated identical IDs and decoded output for `videt homo aīam ſuã cupidam`. The literal input keeps the decomposed combining marks. Both engines produced `videt homo aiudam ſuam cupidam`. The intended expansion is *animam*. The F32 encoder maximum absolute difference was `8.94e-8`. The first decoder logits differed by up to `1.83e-4` against a peak reference magnitude of `40.79`, exceeding the unchanged `1e-4` absolute guard. A separate synthetic Pix2Struct compatibility test produced byte-identical encoder and first-logit outputs between the original and updated source. [Trained-checkpoint and compatibility receipts](validation/byt5-salamanca/salamanca-f32.json)

The trained checkpoint needs wider F32 replay, an explanation of the first-logit difference, and a separately scored Dux test set before publication. Compare the original model and quantized candidates on the same strings before selecting a precision. Score independent full-token expansion and ordinary-word preservation. Apply expansion candidates to the existing diplomatic-to-reading alignment and keep word joins and critical apparatus in their respective layers.
