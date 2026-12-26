---
license: mit
language:
- ar
tags:
- gguf
- crispembed
- experimental
- token-classification
---

# CrispArabic GGUF

Experimental Arabic surface-token tagging, entity labeling and dependency scoring for CrispEmbed. These are **integration models trained on 20 hand-written sentences**. They are useful for testing the native runtime, training pipeline and quantization. Expect errors on new text. No general accuracy, dialect coverage or production suitability has been established.

Start with `ar_core_sm-q8_0.gguf`. The three widths (32, 96, 192) share the same data. The larger sizes have no proven accuracy advantage. Architecture `crisp_ar_v1` uses hashed lexical, prefix, suffix and neighboring-token features, a tanh hidden layer, three label heads and biaffine attachment scores. The decoder builds a single rooted tree. Entities in this head cover one token.

Use a CrispEmbed build with the optional Arabic NLP module. The runtime changes are on a local development branch and may be unavailable in released builds. Example with a downloaded model file

```sh
CRISPEMBED_ARABIC_NLP=1 crisp-ar --model ar_core_sm-q8_0.gguf 'سافر أحمد إلى القاهرة.'
```

These files do not contain the separate Camel Morph databases, Ichkil diacritizer, XLM-R NER or E5 embeddings. Each optional resource has its own terms.

## Precision measurements

Portable ggml CPU, single inference thread. The panel combines the 20 training examples and 16 additional sentences. **Agreement compares native inference to the PyTorch model, not to human annotations.** The minimum is over per-token POS, relation, entity and arc score vectors across all 36 sentences. A matching token requires the same POS, relation, head index and entity label. See [precision.json](precision.json) for all trials, protected matrices, actual tensor types, error diagnostics and checksums. The publication index selects a zero-based trial for each file.

| File | Bytes | Minimum cosine | Matching tokens | Exact sentences |
|---|---:|---:|---:|---:|
| ar_core_sm-f32.gguf | 139712 | 1.00000000 | 171/171 | 36/36 |
| ar_core_sm-f16.gguf | 70176 | 1.00000000 | 171/171 | 36/36 |
| ar_core_sm-q8_0.gguf | 37536 | 0.99998033 | 171/171 | 36/36 |
| ar_core_sm-q4_k.gguf | 20128 | 0.99409515 | 170/171 | 35/36 |
| ar_core_md-f32.gguf | 443072 | 1.00000000 | 171/171 | 36/36 |
| ar_core_md-f16.gguf | 221984 | 0.99999994 | 171/171 | 36/36 |
| ar_core_md-q8_0.gguf | 118304 | 0.99998218 | 171/171 | 36/36 |
| ar_core_md-q4_k.gguf | 72032 | 0.99834889 | 171/171 | 36/36 |
| ar_core_lg-f32.gguf | 959552 | 1.00000000 | 171/171 | 36/36 |
| ar_core_lg-f16.gguf | 480416 | 1.00000000 | 171/171 | 36/36 |
| ar_core_lg-q8_0.gguf | 255776 | 0.99999189 | 171/171 | 36/36 |
| ar_core_lg-q4_k.gguf | 135968 | 0.99741954 | 171/171 | 36/36 |

Small Q4_K changes one token on example 22 (zero-based). Protecting the encoder removes that difference but also eliminates the only Q4_K matrix. Medium Q4_K keeps the label head in F16 and the arc matrix in Q8_0. Small and large Q4_K use Q4_0 for both narrow heads because their row widths are below the 256-element block size. The arc bias remains F32 throughout. All Q8_0 variants preserve all decoded decisions on this panel.

The training examples are original project material. Model weights are provided under the MIT license. No third-party model weights were used to fit these heads.
