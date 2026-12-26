# Diacritizer model format

`src/diacritizer.cpp` adds vowel points and accents to text. It reads one GGUF
file with the architecture `diacritizer`, version 1, written by
`models/convert-diacritizer-to-gguf.py`. The C interface is
`src/diacritizer.h`. Which models are worth using, and for what, is in
[diacritics.md](diacritics.md).

## Models

| Model | Language | Licence | Network | File |
|---|---|---|---|---|
| [Nakdimon 2.0.0](https://github.com/elazarg/nakdimon) | Hebrew | MIT | 2 bidirectional LSTM layers, 3 heads | 21 MB, `f16` 16 MB |
| [Ichkil 0.3.0](https://huggingface.co/ichkil/ichkil) | Arabic | MIT | 3 bidirectional GRU layers, 2 attention blocks, 8 experts, 1 head | 22 MB, `f16` 12 MB, `q8_0` 7.5 MB |

```bash
python models/convert-diacritizer-to-gguf.py nakdimon Nakdimon.onnx hebrew.json nakdimon.gguf
```

```bash
python models/convert-diacritizer-to-gguf.py ichkil model.onnx config.json ichkil.gguf --type q8_0
```

Converted files are published, and `crispembed --diacritize` downloads them by name:
`nakdimon`, `ichkil`, `older-hebrew-points`, `rabbinic-hebrew-points` and `ancient-greek-accents`.

## What the engine does

1. Characters in `char.skip` are kept from the model and stay in the text:
   marks, accents, tatweel, joiners. If `char.spaces` is there, a run of spaces
   is one space for the model, and it sees none at the ends.
2. Text longer than `window` is split. With `overlap`, windows overlap, and each
   character is taken from the window where it is nearest to the middle.
   Without it, the text is cut after a sentence, else after a word.
3. Each head gives a label to each of its letters. A label is a set of marks.
   Labels that contradict the marks that are already there are left out; if none
   is left, the letter stays as it is. Holam haser (U+05BA) counts as holam and
   qamats qatan (U+05C7) as qamats if the model does not have them, and a letter
   with rafe (U+05BF) gets no dagesh.
4. New marks are put in canonical order around those that are there. Nothing
   else changes: the table of letters in the result is enough to get the input
   back.

With `CRISPEMBED_DIACRITIZER_GREEK_SPELLING`, which the command line, Python, Rust
and Dart set for models of language `grc`, Greek comes out as it is printed:

- An acute on the last syllable is a grave before another word. It stays before a
  pause, before an enclitic without an accent, and on τίς and τί.
- Letters that the text has with marks (ά, ὁ) are read as letter and marks.
- A word that has an accent gets no second one.
- What changes is in composed form (NFC); all else stays byte for byte.

Without the flag the marks of the model are appended to letters without marks, and
nothing else. `CRISPEMBED_DIACRITIZER_GREEK=0` turns the flag off.

This differs from the original programs in two ways. Nakdimon reads a Hebrew
accent as a foreign letter and so predicts something else around it; here the
model does not see accents. Ichkil writes shadda before the vowel; here the
order is canonical.

A letter may be written in parts, such as alif and hamza above, also with a vowel
between them as in NFD. The precomposed Hebrew and Arabic letters of the
presentation forms (U+FB1D to U+FDFF, U+FE70 to U+FEFC) are not in the
vocabularies: they stay as they are, and the model sees an unknown character.
Normalise such text first: NFC is enough for Hebrew, Arabic needs NFKC.

## Metadata

All keys start with `diacritizer.`.

| Key | Meaning |
|---|---|
| `version` | 1 |
| `source_sha256` | the file that was converted |
| `language` | BCP 47 code |
| `rnn.kind`, `rnn.layers`, `rnn.merge` | `lstm` or `gru`; number; `sum` or `concat` of the two directions |
| `residual` | the embedding is added to the last recurrent layer |
| `attention_layers`, `attention_heads` | 0 if there are none |
| `window`, `overlap` | in characters |
| `unknown_id` | number of a character that is not in the vocabulary |
| `char.codepoints`, `char.ids` | the vocabulary, with every variant that is read as another character |
| `char.skip`, `char.spaces` | see above |
| `heads` | their names |
| `head.NAME.labels` | the marks of each label, as text |
| `head.NAME.letters` | code points of the letters that get a label |

## Tensors

Shapes are in the order of numpy. `G` is 4 for LSTM and 3 for GRU, `H` the
number of hidden units.

| Tensor | Shape | |
|---|---|---|
| `embed.weight` | vocabulary, width | |
| `rnn.N.{fwd,bwd}.wx` | G·H, input | may be `f16` or `q8_0` |
| `rnn.N.{fwd,bwd}.wh` | H, G·H | transposed, `f32` |
| `rnn.N.{fwd,bwd}.bx`, `.bh` | G·H | an LSTM has the sum of both in `bx` |
| `norm.{weight,bias}` | width | after the recurrent layers |
| `attn.N.{norm1,norm2,qkv,out,up,down}.{weight,bias}`, `.scale1`, `.scale2` | | blocks with the norm first |
| `dense.{weight,bias}` | | |
| `ff.{up,down}.{weight,bias}` | | with a GELU between them. The converter makes one such layer of the experts of Ichkil, whose mean it is |
| `head_norm.{weight,bias}` | | |
| `head.NAME.{weight,bias}` | labels, width | |

The gates are in the order of PyTorch: input, forget, cell, output for the
LSTM; reset, update, new for the GRU, with the reset gate after the product.

## Checks

`tests/test_diacritizer.cpp` needs no published weights. It compares two tiny
random models with PyTorch (`tools/diacritics/make_fixture.py`) and checks the
rules above, invalid text and damaged files. It also builds alone, with only
ggml:

```bash
cmake -S tools/diacritics -B build-diacritics && cmake --build build-diacritics && ctest --test-dir build-diacritics
```

`tests/test_diacritizer_clients.py` runs the same tiny model through the
command line (`--diacritize`), Python and Dart, and
`crispembed/tests/diacritizer_api.rs` through Rust.

`tools/diacritics/parity.py` compares a converted model with ONNX Runtime.
Results are in PERFORMANCE.md.

`crispembed_diacritizer_read_words` does the same and also returns the words. A word is a run of
letters with at least one that the model has marks for. Its certainty is the probability of the label
where the model is least sure, among the labels that agree with the marks in the text. Other readings
of a word change the label of one letter; in Greek the accent may also move from one letter to another.
They are sorted by the scores that they lose. The command line has them with `--json`, Python, Rust and
Dart as `read_words` and `readWords`.

`CRISPEMBED_DIACRITIZER=0` turns the engine off, `CRISPEMBED_DIACRITIZER_GREEK=0` only
what it does beyond the model for Greek.
