# Word alignment

Which word of a translation renders which word of the original. CrispEmbed runs the
encoders trained for this and applies the link rule they were trained with
([awesome-align](https://github.com/neulab/awesome-align), Dou & Neubig, EACL 2021):
the hidden states of a middle layer, a softmax over the dot products of all token
pairs along both sentences, and a link where both probabilities exceed 0.001.

```bash
crispembed -m philberta-align-q8_0.gguf --align-words "μῆνιν ἄειδε θεὰ" "Sing , goddess , the anger"
```

```python
model = CrispEmbed("philberta-align-q8_0.gguf")
model.align_words(["μῆνιν", "ἄειδε", "θεὰ"], ["Sing", ",", "goddess"])  # [(source, target, score), ...]
```

The same calls exist in C (`crispembed_align_words`, `crispembed_encode_words`,
`crispembed_last_token_words`, `crispembed_set_token_layer`), Rust and Dart. The HTTP
server and the WASM build do not have them.

## What the calls do

- **Words come from the caller.** Each is tokenized on its own, as awesome-align does.
  This tells for every token which word it belongs to, with any tokenizer. Markers in
  the token strings (`##`, `▁`) do not: `don't` is three WordPiece tokens without a
  `##`.
- **A middle layer.** `crispembed_set_token_layer(ctx, 8)` makes the per-token calls
  return HF `hidden_states[8]` and skips the layers after it. Dense, sparse, ColBERT and
  reranker results stay as they are. Files converted with `--layers 8` need no call.
- `encode_words` returns raw vectors, for callers with a rule of their own.
- Sentences longer than the model's limit (512 tokens) are cut; words beyond it get no
  link.

The models need training for this rule. A general embedder gives poor links with it;
use cosine similarity and argmax (SimAlign) over `encode_words` there.

## Models

None is in the registry yet, so convert them:

```bash
python models/convert-bert-to-gguf.py --crisp --layers 8 --model MODEL_DIR --output model-f32.gguf
crispembed-quantize model-f32.gguf model-q8_0.gguf q8_0
```

awesome-align's own checkpoint dates from before PyTorch 1.6. Re-save it first with
`python models/legacy-bin-to-safetensors.py MODEL_DIR OUT_DIR`, which reads the file
without running its pickle.

Most of a small file is the vocabulary table, which `q4_k` keeps at Q8_0. For these
models it can go to Q4_K as well ("compact" below):

```bash
crispembed-quantize model-f32.gguf model-compact.gguf q4_k --tensor-type token_embd.weight=q4_k
```

| Model | For | Tokenizer | F32 | F16 | Q8_0 | Q4_K | compact |
|---|---|---|--:|--:|--:|--:|--:|
| `UGARIT/grc-alignment` | Ancient Greek with many languages | SentencePiece | 958 MB | 482 MB | 259 MB | 232 MB | 140 MB |
| `PhilBerta-WordAlignment` (GLAUx) | Ancient Greek with English and Latin | byte-level BPE | 410 MB | 207 MB | 111 MB | 84 MB | 60 MB |
| awesome-align, multilingual BERT with consistency training | modern languages | WordPiece | 573 MB | 288 MB | 154 MB | 127 MB | 82 MB |

## Measured on 24 December 2026

Against the original PyTorch models at F32 ([`tests/word_align_parity.py`](../tests/word_align_parity.py)),
8 mixed sentence pairs plus 94 pairs of the Ugarit gold standards per model: all token
ids, all words and all links are the same; hidden states differ by at most 9.5e-5.

Alignment error rate (percent, lower is better) on the Ugarit gold standards, 374 pairs,
punctuation left out:

| Model | Greek–English F32 / Q8_0 / Q4_K / compact | Greek–Latin F32 / Q8_0 / Q4_K / compact |
|---|---|---|
| PhilBerta-WordAlignment | 20.1 / 20.1 / 20.4 / 20.4 | 8.2 / 8.1 / 8.5 / 8.6 |
| UGARIT/grc-alignment | 21.4 / 21.4 / 21.3 / 21.5 | 10.6 / 10.6 / 10.6 / 10.2 |
| awesome-align | 64.2 / 64.2 / 64.3 / 64.4 | 42.7 / 42.6 / 43.2 / 43.0 |

awesome-align never saw Ancient Greek. Its row shows the effect of quantization, not its
quality on modern languages, which was not measured here. GPU backends were not tested.

Time per sentence pair in ms, 4 threads, medians on a shared 4-core Linux x86-64 cloud
machine with AVX-512. "Before" is the version without the faster kernels of 24 December
2026; CPUs with fewer instructions gain less ([details](../PERFORMANCE.md)):

| Model | File | Portable build, before → now | Native build (AMX), before → now |
|---|---|---|---|
| PhilBerta-WordAlignment | Q8_0 | 38 → 14 | 31 → 13 |
| | compact | 39 → 14 | 27 → 14 |
| UGARIT/grc-alignment | Q8_0 | 61 → 21 | 52 → 19 |
| | compact | 57 → 21 | 40 → 21 |
| awesome-align | Q8_0 | 51 → 18 | 43 → 17 |
| | compact | 49 → 18 | 35 → 19 |

## Unknown characters

XLM-R's vocabulary lacks some letters of polytonic Greek. The original makes one `<unk>`
of a run of unknown characters, and since 24 December 2026 CrispEmbed does too, in every
call. It used to make one per byte, so `ᾷ` became three tokens and all later positions
shifted. Embeddings of texts with such characters therefore change; an index built
before keeps matching old vectors only with `CRISPEMBED_SPM_FUSE_UNK=0`.

multilingual-e5-small at F32 against the original on 157 texts: the 28 with unknown
characters had a smallest cosine of 0.924 before and have 1.000000 now; the other 129
are 1.000000 both ways.
