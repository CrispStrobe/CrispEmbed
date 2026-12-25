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

Converted files are on Hugging Face:

| Repository | For |
|---|---|
| [cstr/awesome-align-co-GGUF](https://huggingface.co/cstr/awesome-align-co-GGUF) | German, French, Romanian and Chinese with English |
| [cstr/philberta-word-alignment-GGUF](https://huggingface.co/cstr/philberta-word-alignment-GGUF) | Ancient Greek with English and Latin |
| [cstr/ugarit-grc-alignment-GGUF](https://huggingface.co/cstr/ugarit-grc-alignment-GGUF) | Ancient Greek with many languages |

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

With `window` set, sentence ends that belong together are looked for in windows
of that many subwords, and each part between them is aligned alone. The number of
sentences may differ between the two sides. A text without `.`, `!`, `?` or
similar marks is divided where few links cross.

Without `window`, texts are aligned as a whole like in the original projects. Only
texts beyond the encoder's limit (510 subwords per side for mBERT and XLM-R) are
divided anyway. `CRISPEMBED_WORD_ALIGN_WINDOW=0` turns every division off; words
beyond the limit then get no links, and a warning goes to stderr.

Alignment error rate on joined sentence pairs, lower is better. "Whole" is
`CRISPEMBED_WORD_ALIGN_WINDOW=0`, so the 500 to 750-word texts are also cut off:

| Model | Text | Sentence by sentence | Whole | `window` 128 |
|---|---|---|---|---|
| awesome-align Q8_0 | fr-en, 61 words | 4.0 | 4.6 | 4.0 |
| | fr-en, 152 words | 4.0 | 7.6 | 4.0 |
| | fr-en, 610 words | 4.0 | 50.9 | 4.0 |
| | same, every seventh sentence not translated | 4.5 | 29.2 | 6.4 |
| | same as 610 words, without `.` `!` `?` | 4.7 | 47.0 | 10.1 |
| | ro-en, 663 words | 18.6 | 63.3 | 22.2 |
| | zh-en, 761 words | 13.0 | 53.7 | 13.0 |
| | ja-en, 502 words | 36.4 | 67.8 | 36.7 |
| SimAlign, multilingual MiniLM | fr-en, 64 words | 11.7 | 11.4 | 12.2 |
| | fr-en, 163 words | 11.6 | 31.8 | 13.4 |
| | fr-en, 660 words | 13.1 | 65.9 | 13.8 |
| | same, without `.` `!` `?` | 12.1 | 66.8 | 34.0 |
| | zh-en, 746 words | 29.4 | 79.8 | 64.5 |

These are small samples, 20 to 80 sentence pairs per row. A model that is weak on
a language pair also finds the sentence ends less often, as the last row shows.
Dividing takes two to seven times as long, because most words go through the
encoder at least twice.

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
| `matching` | SimAlign | `itermax` | See below |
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

Only CPU was tested. German-English was not scored: its gold set is not in the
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
