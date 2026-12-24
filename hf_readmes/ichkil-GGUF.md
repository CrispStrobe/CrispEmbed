---
license: mit
language:
  - ar
tags:
  - gguf
  - arabic
  - tashkeel
  - diacritization
  - crispembed
library_name: crispembed
pipeline_tag: token-classification
base_model: ichkil/ichkil
base_model_relation: quantized
---

# Ichkil 0.3.0 for CrispEmbed (GGUF)

Adds vowel signs (tashkeel) to **Arabic**, classical and modern. These files are
conversions of [Ichkil 0.3.0](https://huggingface.co/ichkil/ichkil) by Maaouia
BenHamed for [CrispEmbed](https://github.com/CrispStrobe/CrispEmbed), which runs
them with ggml, without Python or ONNX Runtime.

| File | Size | Difference to the original |
|---|---:|---|
| `ichkil-f32.gguf` | 22.2 MB | none: the same labels for 24,276 letters, scores within 0.00003 |
| `ichkil-f16.gguf` | 12.2 MB | no word differs on the same texts |
| `ichkil-q8_0.gguf` | 7.5 MB | 3 words of 2,641 differ |

## Use

```bash
crispembed --diacritize ichkil-q8_0.gguf 'ذهب الولد إلى المدرسة'
```

```python
from crispembed import CrispDiacritizer

with CrispDiacritizer("ichkil-q8_0.gguf") as marks:
    print(marks.restore("ذهب الولد إلى المدرسة").text)
```

There are also wrappers for Rust (`Diacritizer`) and Dart (`CrispDiacritizer`),
and a C interface, `src/diacritizer.h`. The letters cannot change: without the
added marks, the result is the input byte for byte. Marks that are already there
stay, and the new ones agree with them.

## Quality

Measured with `ichkil-q8_0.gguf` and
[CrispEmbed's scorer](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/diacritics.md).
Only letters that carry a sign in the reference count, so these figures are not
comparable with published ones.

| Text | Words | Signs wrong | Words right | Right without case endings |
|---|---:|---:|---:|---:|
| CATT benchmark (news) | 11,236 | 3.9 % | 88.9 % | 93.6 % |
| WikiNews | 17,001 | 4.0 % | 88.3 % | 94.3 % |
| Fadel test, first 600 lines (classical) | 29,205 | 1.7 % | 96.3 % | 97.9 % |
| Qur'an, 500 verses in Uthmani spelling | 5,398 | 10.8 % | 79.0 % | 84.4 % |

The author removed the first three texts from the training data with a filter
for common stretches of eight words; we did not check that. Do not use the model
to add signs to the Qur'an: take them from an edition.

## Model and training data

Three bidirectional GRU layers over characters, two attention blocks and eight
expert layers, 5.6 million weights, 16 labels. The author publishes the weights
under the MIT licence and names as training data: Sadeed-Tashkeela, Tashkeela
with the training part of Fadel's version (Tashkeela is GPL-2.0), Shamela,
Hadith and Arabic Wikipedia from `Abdou/arabic-tashkeel-dataset`,
`Muhammad7777/Synthetic-Arabic-Diacritization-Dataset`,
`riotu-lab/tashkeel-arabic-sentences`, MSA-25k, DIA2-Tashkeela-Gold and names
from CamelProp.

## Source

- Weights: `model.onnx`, SHA-256 `9779e1aca89cebc77a9b92037b7d700c422cdf6c3774d4883f4652f641f3f705`
- Converted with `models/convert-diacritizer-to-gguf.py`;
  [format](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/diacritizer-format.md)
- Licence: MIT, see `LICENSE`
