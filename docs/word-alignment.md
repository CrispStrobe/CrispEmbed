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
  `##`, and byte-level BPE has no marker in `crispembed_token_str`.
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

| Model | For | Tokenizer | F32 | F16 | Q8_0 | Q4_K |
|---|---|---|--:|--:|--:|--:|
| `UGARIT/grc-alignment` | Ancient Greek with many languages | SentencePiece | 958 MB | 482 MB | 259 MB | 232 MB |
| `PhilBerta-WordAlignment` (GLAUx) | Ancient Greek with English and Latin | byte-level BPE | 410 MB | 207 MB | 111 MB | 84 MB |
| awesome-align, multilingual BERT with consistency training | modern languages | WordPiece | 573 MB | 288 MB | 154 MB | 127 MB |

## Measured on 24 December 2026

Against the original PyTorch models at F32 ([`tests/word_align_parity.py`](../tests/word_align_parity.py)),
8 mixed sentence pairs plus 94 pairs of the Ugarit gold standards per model: all token
ids, all words and all links are the same; hidden states differ by at most 9.5e-5.

Alignment error rate (percent, lower is better) on the Ugarit gold standards, 374 pairs,
punctuation left out:

| Model | Greek–English F32 / Q8_0 / Q4_K | Greek–Latin F32 / Q8_0 / Q4_K |
|---|---|---|
| PhilBerta-WordAlignment | 20.1 / 20.1 / 20.4 | 8.2 / 8.1 / 8.5 |
| UGARIT/grc-alignment | 21.4 / 21.4 / 21.3 | 10.6 / 10.6 / 10.6 |
| awesome-align | 64.2 / 64.2 / 64.3 | 42.7 / 42.6 / 43.2 |

awesome-align never saw Ancient Greek. Its row shows the effect of quantization, not its
quality on modern languages, which was not measured here. GPU backends were not tested.

A sentence pair of the gold standards takes 30 to 55 ms with 4 threads on a shared
4-core Linux x86-64 cloud machine, Q8_0 and Q4_K alike; read this as an order of
magnitude.

## Unknown characters

XLM-R's vocabulary lacks some letters of polytonic Greek. The original makes one `<unk>`
of a run of unknown characters. CrispEmbed's SentencePiece path makes one per byte, so
`ᾷ` becomes three tokens and all later positions shift. The word calls follow the
original. `encode`, `encode_tokens` and the rerankers keep their results unless
`CRISPEMBED_SPM_FUSE_UNK=1` is set: with it 132 of 132 test texts (mostly Greek, English
and Latin, a few with rare scripts) give the token ids of the original, without it 108.
