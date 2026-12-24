---
license: mit
language:
  - he
tags:
  - gguf
  - hebrew
  - niqqud
  - diacritization
  - crispembed
library_name: crispembed
pipeline_tag: token-classification
---

# Nakdimon 2.0.0 for CrispEmbed (GGUF)

Adds vowel points (niqqud) to **modern Hebrew**. These files are conversions of
[Nakdimon 2.0.0](https://github.com/elazarg/nakdimon) by Elazar Gershuni and
Yuval Pinter for [CrispEmbed](https://github.com/CrispStrobe/CrispEmbed), which
runs them with ggml, without Python or ONNX Runtime.

| File | Size | Difference to the original |
|---|---:|---|
| `nakdimon-f32.gguf` | 21.3 MB | none: the same labels for 72,354 letters, scores within 0.00003 |
| `nakdimon-f16.gguf` | 15.8 MB | no word differs on the same texts |

## Use

```bash
crispembed --diacritize nakdimon-f16.gguf 'שלום עולם'
```

```python
from crispembed import CrispDiacritizer

with CrispDiacritizer("nakdimon-f16.gguf") as marks:
    print(marks.restore("שלום עולם").text)
```

There are also wrappers for Rust (`Diacritizer`) and Dart (`CrispDiacritizer`),
and a C interface, `src/diacritizer.h`. The letters cannot change: without the
added marks, the result is the input byte for byte. Marks that are already there
stay, and the new ones agree with them.

## Quality

The authors report their results in the
[original repository](https://github.com/elazarg/nakdimon). The model is for
modern Hebrew. **Do not use it for the Bible**: on 22,779 words of Ruth, Jonah,
Malachi, Ecclesiastes and Isaiah it gets 58.1 % of the words right, fewer than a
plain word list (65.3 %). See the
[measurements](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/diacritics.md).

## Model and training data

Two bidirectional LSTM layers over characters, 5.3 million weights, three
outputs for each letter (vowel, dagesh, shin or sin dot). The original was
trained on the
[hebrew_diacritized](https://github.com/elazarg/hebrew_diacritized) corpus,
modern and older texts. That corpus names no licence for its modern works. The
authors publish code and weights under the MIT licence.

## Source

- Weights: `Nakdimon.onnx` at commit
  [66ec5b6](https://github.com/elazarg/nakdimon/tree/66ec5b615b448f442565bf8b13320ae8565f9c4b),
  SHA-256 `8e5a1c6793319ba2624995e9317b638f4b0a95d6caf334df64c1881de20081f5`
- Paper: [Restoring Hebrew Diacritics Without a Dictionary](https://aclanthology.org/2022.findings-naacl.75/)
- Converted with `models/convert-diacritizer-to-gguf.py`;
  [format](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/diacritizer-format.md)
- Licence: MIT, see `LICENSE`
