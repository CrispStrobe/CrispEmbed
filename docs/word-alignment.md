# Word alignment

Links the words of a sentence to the words of its translation, for example to
carry bold text, links or footnotes from a source document into the translated
one. Two methods run on the encoder's hidden states, both ported from the
original projects:

- [awesome-align](https://github.com/neulab/awesome-align) (BSD-3-Clause): a
  link needs a probability above 0.001 in both directions. It is meant for mBERT
  models fine-tuned for alignment.
- [SimAlign](https://github.com/cisnlp/simalign) (MIT): matching on cosine
  similarity. It needs no fine-tuning, so plain mBERT or XLM-R will do.

```bash
crispembed -m awesome-align-co-q8_0.gguf \
  --align "Das ist ein gutes Haus . ||| This is a good house ."
# 0-0 1-1 2-2 3-3 4-4 5-5
```

## Getting a model

Converted files are on Hugging Face, and `-m` takes their names. Each name is the
Q8_0 file; add `-q4_k` for the smaller one:

```bash
crispembed -m awesome-align-co --auto-download \
  --align "Das ist ein gutes Haus . ||| This is a good house ."
```

| Name | Repository | For |
|---|---|---|
| `awesome-align-co` | [cstr/awesome-align-co-GGUF](https://huggingface.co/cstr/awesome-align-co-GGUF) | German, French, Romanian and Chinese with English |
| `philberta-word-alignment` | [cstr/philberta-word-alignment-GGUF](https://huggingface.co/cstr/philberta-word-alignment-GGUF) | Ancient Greek with English and Latin |
| `ugarit-grc-alignment` | [cstr/ugarit-grc-alignment-GGUF](https://huggingface.co/cstr/ugarit-grc-alignment-GGUF) | Ancient Greek with many languages |

To convert one yourself:

```bash
python models/convert-bert-to-gguf.py --model aneuraz/awesome-align-with-co \
  --output awesome-align-co-f32.gguf --word-align awesome
```

```bash
crispembed-quantize awesome-align-co-f32.gguf awesome-align-co-q8_0.gguf q8_0
```

For SimAlign, use `--model google-bert/bert-base-multilingual-cased` or
`--model FacebookAI/xlm-roberta-base` with `--word-align simalign`.

`--word-align` stores the method in the file and keeps only the layers that are
used: both projects align on layer 8 of 12, so a third of the encoder is left
out. `--align-layer` picks another one.

You can also align with a multilingual encoder you already have as a GGUF. It
then uses SimAlign on layer 8 unless you say otherwise, and stops the forward pass
there. Decoder models are refused.

Checkpoints from before PyTorch 1.6, such as awesome-align's, are read without
running their pickle.

### Ancient Greek

#### Dragoman

[open-greek/dragoman](https://huggingface.co/open-greek/dragoman/tree/d99cc149eb0ca45ab5f6fd7ab715acaa4efe816f)
(CC BY 4.0) is an XLM-R aligner. It needs a sentence and an existing
translation. The model card's raw SimAlign procedure uses layer 8 and
mutual argmax over subwords. The author's extra filtering and lemma head
are outside this procedure. The GGUF stores the matching policy so the
C API, CLI and Python binding select it automatically. Explicit matching
still takes priority. Older files default to itermax.

Use a fresh download directory. For Transformers 4.57.6, rename the
Transformers 5 list field in that copy, preserving both special tokens.
Install simalign 0.4, gguf 0.19.0 and the converter dependencies first.

```bash
hf download open-greek/dragoman --revision d99cc149eb0ca45ab5f6fd7ab715acaa4efe816f \
  --include model.safetensors config.json tokenizer.json tokenizer_config.json special_tokens_map.json \
  --local-dir dragoman
python - <<'PY'
import json, pathlib
p = pathlib.Path("dragoman/tokenizer_config.json")
cfg = json.loads(p.read_text())
if isinstance(cfg.get("extra_special_tokens"), list):
    cfg["additional_special_tokens"] = cfg.pop("extra_special_tokens")
    p.write_text(json.dumps(cfg))
PY
python tools/dump_dragoman.py dragoman refs.gguf
python models/convert-bert-to-gguf.py --model dragoman --output dr-f32.gguf \
  --word-align simalign --align-layer 8 --align-matching inter --dtype f32
cmake --build build --target crispembed-diff-dragoman crispembed-quantize
build/crispembed-diff-dragoman dr-f32.gguf refs.gguf
build/crispembed-quantize dr-f32.gguf dr-q8.gguf q8_0
build/crispembed-diff-dragoman dr-q8.gguf refs.gguf --quantized
build/crispembed-quantize dr-f32.gguf dr-table.gguf q8_0 --tensor-type token_embd.weight=q4_k
build/crispembed-diff-dragoman dr-table.gguf refs.gguf --quantized
crispembed -m dr-table.gguf --align "ὁ παῖς τὸ βιβλίον ἀναγιγνώσκει ||| The child reads the book"
```

The test checks IDs, word maps, embeddings and eight encoder outputs for
both sides of four Greek–English and Greek–Modern Greek pairs. Quantized
mode reports drift and still requires identical links. On Colab x86 CPU,
only the Q8 encoder variants reproduced all 18 F32 links in this sample.
This measures agreement with SimAlign, not alignment accuracy.

| Encoder / token table | Bytes | Worst whole-matrix cosine at layer 8 | Missing / extra links |
|---|---:|---:|---:|
| F32 / F32 | 1001995552 | 1.000000 | 0 / 0 |
| Q8_0 / Q8_0 | 270501184 | 0.999699 | 0 / 0 |
| Q8_0 / Q4_K | 174500416 | 0.999055 | 0 / 0 |
| Q4_K / Q8_0 | 242189632 | 0.979361 | 0 / 1 |
| Q4_K / Q4_K | 146188864 | 0.979754 | 1 / 1 |

#### Other aligners

Two models trained for alignment work with `--word-align awesome` as well:

| Model | For | Tokenizer | F32 | Q8_0 | Q4_K | compact |
|---|---|---|--:|--:|--:|--:|
| `UGARIT/grc-alignment` | Ancient Greek with many languages | SentencePiece | 958 MB | 259 MB | 232 MB | 140 MB |
| `PhilBerta-WordAlignment` (GLAUx) | Ancient Greek with English and Latin | byte-level BPE | 410 MB | 111 MB | 84 MB | 60 MB |

"Compact" is Q4_K with the vocabulary table, most of a small file, in Q4_K too:

```bash
crispembed-quantize model-f32.gguf model-compact.gguf q4_k --tensor-type token_embd.weight=q4_k
```

Alignment error rate on the Ugarit gold standards, 374 pairs, punctuation left out:

| Model | Greek–English F32 / Q8_0 / Q4_K / compact | Greek–Latin F32 / Q8_0 / Q4_K / compact |
|---|---|---|
| PhilBerta-WordAlignment | 20.1 / 20.1 / 20.4 / 20.4 | 8.2 / 8.1 / 8.5 / 8.6 |
| UGARIT/grc-alignment | 21.4 / 21.4 / 21.3 / 21.5 | 10.6 / 10.6 / 10.6 / 10.2 |
| awesome-align, never trained on Ancient Greek | 64.2 / 64.2 / 64.3 / 64.4 | 42.7 / 42.6 / 43.2 / 43.0 |

At F32 both gave the token ids and links of the PyTorch originals on 102 sentence
pairs; hidden states differed by at most 9.5e-5.

## Input

Both sides are lists of words, with punctuation as separate words. Links refer
to positions in these lists. An empty word is allowed and gets no link.

Align sentence by sentence if you can: both methods were made for that, and the
longer a text is, the more words find a wrong partner. If you have whole
paragraphs, set `window` to 128.

### Paragraphs

With `window` set, both texts are cut into sentences, and each sentence is compared
with all sentences of the other text by the vectors of its subwords. Sentences that
belong together are then aligned alone. One sentence may correspond to up to three,
and a sentence without a counterpart gets no links.

A text without `.`, `!`, `?` or similar marks that is longer than one window, and a
part still longer than two, is not divided. Pieces of four words are compared in the
same way to find the path through both texts, and overlapping windows along it are
aligned, so words near the edge of a window still have their partners in it.

Without `window`, texts are aligned as a whole like in the original projects. Only
texts beyond the encoder's limit (510 subwords per side for mBERT and XLM-R) are
divided anyway. `CRISPEMBED_WORD_ALIGN_WINDOW=0` turns every division off; words
beyond the limit then get no links, and a warning goes to stderr.

Alignment error rate with `window` 128, lower is better. Each row is ten texts of
20 joined sentence pairs, about 300 to 500 words. "By links" is the older method,
which divides texts by the links between words and is still there with
`CRISPEMBED_WORD_ALIGN_SENTENCES=0`:

| Model | Text | Sentence by sentence | By links | Default |
|---|---|---|---|---|
| awesome-align Q8_0 | fr-en | 3.5 | 5.5 | 4.3 |
| | fr-en, every seventh sentence not translated | 3.5 | 6.1 | 5.1 |
| | fr-en, every seventh sentence added | 3.5 | 18.2 | 4.4 |
| | ro-en | 23.4 | 27.6 | 23.5 |
| | ro-en, not translated | 23.5 | 42.7 | 24.4 |
| | ro-en, added | 23.5 | 26.4 | 23.6 |
| | zh-en | 13.3 | 13.4 | 14.3 |
| | zh-en, not translated | 13.6 | 17.5 | 15.5 |
| | zh-en, added | 13.6 | 17.3 | 15.0 |
| | ja-en | 38.1 | 38.8 | 40.7 |
| | ja-en, not translated | 39.1 | 43.9 | 42.3 |
| | ja-en, added | 39.1 | 43.9 | 42.0 |
| SimAlign, multilingual MiniLM | fr-en | 11.6 | 15.6 | 12.6 |
| | fr-en, not translated | 11.5 | 14.9 | 12.5 |
| | fr-en, added | 11.5 | 34.9 | 12.5 |
| | ro-en | 30.0 | 34.7 | 30.0 |
| | ro-en, not translated | 30.1 | 57.0 | 31.0 |
| | ro-en, added | 30.1 | 46.9 | 30.7 |
| | zh-en | 30.1 | 46.3 | 30.9 |
| | zh-en, not translated | 30.0 | 65.9 | 31.7 |
| | zh-en, added | 30.0 | 41.8 | 31.4 |
| | ja-en | 60.7 | 82.6 | 74.2 |
| | ja-en, not translated | 61.7 | 84.3 | 75.9 |
| | ja-en, added | 61.7 | 82.4 | 73.4 |

The default is a little worse for awesome-align on complete zh-en and ja-en texts,
and better in all other rows. MiniLM is too weak for ja-en either way. The penalties
of the method were chosen on the first five texts of each language; on the other
five it gains as much.

The same texts without any `.`, `!` and `?`, three or four of each language that were
not used to choose the sizes:

| Model | Text | By links | Default |
|---|---|---|---|
| awesome-align Q8_0 | fr-en | 10.1 | 7.0 |
| | fr-en, not translated | 12.4 | 10.3 |
| | ro-en | 25.9 | 24.6 |
| | zh-en | 17.3 | 17.9 |
| | zh-en, not translated | 20.5 | 20.8 |
| | ja-en | 44.4 | 46.3 |
| SimAlign, multilingual MiniLM | fr-en | 29.8 | 13.6 |
| | ro-en | 43.2 | 32.5 |
| | ro-en, not translated | 47.6 | 35.4 |
| | zh-en | 42.8 | 33.4 |
| | zh-en, not translated | 48.3 | 36.4 |
| | ja-en | 74.6 | 61.7 |

SimAlign gains in every row. awesome-align gains on fr-en and ro-en and loses up to two
points on zh-en and ja-en.

Aligned as a whole, texts of this length are of little use: 50.9 for awesome-align
on a fr-en text of 610 words. The default takes 10 to 40 % less time than the older
method, but the words still go through the encoder twice.

## Interfaces

| Interface | Call |
|---|---|
| C | `crispembed_word_align` with `crispembed_word_align_params` |
| Rust | `CrispEmbed::align_words(&src, &tgt, &WordAlignOptions::default())` |
| Python | `CrispEmbed.align_words(src, tgt)` |
| Dart | `CrispEmbed.alignWords(src, tgt)` |
| CLI | `--align "source \|\|\| target"`, or `--align -f FILE` with one pair per line; `--json` adds scores, `--align-window 128` divides paragraphs |

`crispembed_encode_words` (Rust and Python: `encode_words`) returns the hidden
states and the word index of each row, for your own matching.

```rust
use crispembed::{CrispEmbed, WordAlignOptions};

let mut model = CrispEmbed::new("awesome-align-co-q8_0.gguf", 4)?;
let links = model.align_words(
    &["Das", "ist", "gut", "."],
    &["This", "is", "good", "."],
    &WordAlignOptions::default(),
)?;
for link in links {
    println!("{} {} {:.3}", link.src, link.tgt, link.score);
}
```

## Options

| Option | Applies to | Default | Meaning |
|---|---|---|---|
| `method` | | from the GGUF, else SimAlign | `awesome` or `simalign` |
| `layer` | both | from the GGUF, else 8 or the last layer | Hidden state to align on; 0 is the embedding layer |
| `extraction` | awesome-align | `softmax` | `softmax` or `entmax15` |
| `softmax_threshold` | awesome-align, softmax | 0.001 | Minimum probability in both directions |
| `matching` | SimAlign | model or `itermax` | See below |
| `average_words` | SimAlign | off | Match averaged word vectors instead of subwords |
| `distortion` | SimAlign | 0 | Penalty for links far from the diagonal, 0 to 1 |
| `window` | both | 0, off | Divide paragraphs, looking for sentence ends in windows of this many subwords; see [Paragraphs](#paragraphs) |

SimAlign matchings, from few and reliable links to many: `inter` (both words
prefer each other), `itermax` (`inter` plus a second round), `mwmf` (best
one-to-one assignment). `fwd` and `rev` take the best match per source or target
word.

`score` is 0 to 1. For awesome-align it is the link probability, for SimAlign
`(cosine + 1) / 2`, reduced by `distortion` if you set it; do not compare one with the other. The original SimAlign
returns no scores.

`CRISPEMBED_WORD_ALIGN=0` disables word alignment on every surface.

## Quality and speed

Alignment error rate (AER, lower is better) on the gold sets that ship with
awesome-align, with the original Python code beside this port. These are the
settings that `aneuraz/awesome-align-with-co` and plain mBERT were run with:
softmax for awesome-align, `itermax` for SimAlign.

| Pairs | awesome-align | Port, F32 | Port, Q8_0 | Port, Q4_K | SimAlign, mBERT | Port, F32 |
|---|---|---|---|---|---|---|
| French-English (447) | 4.07 | 4.06 | 4.01 | 4.20 | 7.57 | 7.57 |
| Romanian-English (248) | 22.58 | 22.58 | 22.59 | 22.74 | 27.23 | 27.23 |
| Chinese-English (450) | 13.31 | 13.31 | 13.25 | 13.20 | 21.56 | 21.56 |
| Japanese-English (582) | 37.36 | 37.36 | 37.30 | 37.45 | not run in full | |

The fine-tuned model is clearly better than SimAlign on plain mBERT, so use it
where its languages fit. F32 returns the same links as the original on 1,726 of
1,727 pairs; the one missing link has a probability of 0.00099989, next to the
cutoff. Q8_0 changes 0.6% of the links and moves the AER by less than 0.1.

The awesome-align numbers match the README row of awesome-align for the model
trained *without* `--train_co` (4.1, 22.6, 13.4, 37.4), although the Hugging Face
copy is named `with-co`.

Time per sentence pair, 30 words on average, both sides, four threads on a
2.1 GHz Xeon VM:

| | Size | Time |
|---|---|---|
| F32 | 597 MB | 31 ms |
| F16 | 300 MB | 30 ms |
| Q8_0 | 160 MB | 33 ms |
| Q4_K | 132 MB | 25 ms |
| PyTorch, encoder only, 8 layers | | 44 ms |

On x86-64 the quantized files have become faster since: Q8_0 takes 0.3 to 0.4 of the
time on a CPU with AVX-512 ([measurements](../PERFORMANCE.md)).

The table is for a CPU. On Apple's GPU the error rate is the same:

| | Error rate, CPU | Error rate, Metal | Links that differ |
|---|---|---|---|
| Q8_0, French-English | 4.03 | 4.01 | 0.15 % |
| Q8_0, Chinese-English | 13.27 | 13.26 | 0.39 % |
| Q4_K, French-English | 4.17 | 4.16 | 0.68 % |
| Q4_K, Chinese-English | 13.21 | 13.29 | 1.12 % |

The links differ because the CPU rounds activations to 8 bits for quantized weights
and the GPU does not. On a CPU alone, unpacking the Q4_K weights to F32 changes as
many (0.79 and 1.06 %). Metal took 4 to 8 times as long as the CPU there, but that was
a [virtual machine of GitHub](https://github.com/CrispStrobe/CrispEmbed/actions/runs/51756483070),
so measure on your own Mac before you choose. CUDA and Vulkan were not tested.

German-English was not scored: its gold set is not in the
awesome-align repository.

## Checking against the originals

`tools/dump_word_align_reference.py` runs the original Python code, and
`tests/word_align_parity.py` compares a GGUF with its output:

```bash
python tools/dump_word_align_reference.py pairs --awesome ./awesome-align --simalign ./simalign \
  --method awesome --model aneuraz/awesome-align-with-co \
  --pairs awesome-align/examples/enfr.src-tgt --hidden 3 --output enfr.jsonl
```

```bash
python tests/word_align_parity.py --model awesome-align-co-f32.gguf \
  --reference enfr.jsonl --gold awesome-align/examples/enfr.gold --one-based
```

`test-word-align` replays the extraction rules alone in CI, without a model, and
checks where paragraphs are divided.
