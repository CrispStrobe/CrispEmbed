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

The **ar_v2** series provides experimental Arabic surface tagging, entity labeling and dependency scoring. Start with `ar_v2_md-q8_0.gguf`. Use a CrispEmbed build supporting `crisp_ar_v2` with the Arabic module enabled. The implementation is on a local branch and may be absent from public releases.

```sh
CRISPEMBED_ARABIC_NLP=1 crisp-ar --model ar_v2_md-q8_0.gguf 'سافر أحمد إلى القاهرة.'
```

These compact models make substantial errors. In particular, most syntax supervision comes from automatic annotations. Check interpretations against the source before scholarly use. The models do not supply a verified reading of sacred texts. No source texts or third-party model tensors ship in the GGUFs. Weights are released under MIT. Source material retains its own terms.

The three v2 widths trained on 1,436,233 surface tokens. Development used 272,184 tokens and the held-out splits contained 256,256 tokens before the separate PADT evaluation. These datasets supply different labels. The counts below include punctuation and tokens with some missing labels.

| Training source | Tokens |
|---|---:|
| abudawud | 51,867 |
| bukhari | 47,814 |
| iahlt | 768,373 |
| ibnmajah | 60,953 |
| logic | 7,261 |
| malik | 47,587 |
| muslim | 56,134 |
| nasai | 58,737 |
| philosophy | 4,667 |
| quran | 64,628 |
| tatoeba | 220,082 |
| theology | 6,101 |
| tirmidhi | 42,029 |

### Held-out scores (%)

The native decoder receives pretokenized sentences. MASAQ measures supported stem categories. IAHLT measures token micro-F1 over PER, LOC and ORG. PADT measures surface POS, unlabeled attachment and coarse labeled attachment. All 680 test sentences are used with ambiguous projections masked. Results on hadith and book passages measure agreement with the teacher, with no independent gold syntax for those domains.

| GGUF | MASAQ POS | IAHLT F1 | PADT POS | PADT UAS | PADT LAS |
|---|---:|---:|---:|---:|---:|
| ar_core_sm-f32 | 31.65 | 8.30 | 37.18 | 6.81 | 3.07 |
| ar_core_md-f32 | 31.79 | 8.37 | 36.12 | 7.66 | 3.51 |
| ar_core_lg-f32 | 33.48 | 8.13 | 36.67 | 7.63 | 3.85 |
| ar_v2_sm-f32 | 68.16 | 79.54 | 62.47 | 40.04 | 26.27 |
| ar_v2_sm-f16 | 68.16 | 79.54 | 62.48 | 40.03 | 26.27 |
| ar_v2_sm-q8_0 | 68.16 | 79.53 | 62.51 | 39.90 | 26.17 |
| ar_v2_sm-q4_0 | 68.38 | 79.32 | 61.64 | 39.81 | 25.91 |
| ar_v2_md-f32 | 71.24 | 80.38 | 67.43 | 39.42 | 27.70 |
| ar_v2_md-f16 | 71.26 | 80.38 | 67.43 | 39.44 | 27.71 |
| ar_v2_md-q8_0 | 71.21 | 80.34 | 67.47 | 39.46 | 27.70 |
| ar_v2_md-q4_0 | 70.66 | 80.27 | 67.06 | 39.02 | 27.43 |
| ar_v2_lg-f32 | 65.03 | 80.59 | 64.09 | 37.59 | 25.33 |
| ar_v2_lg-f16 | 65.02 | 80.60 | 64.09 | 37.58 | 25.33 |
| ar_v2_lg-q8_0 | 65.15 | 80.61 | 64.12 | 37.57 | 25.32 |
| ar_v2_lg-q4_0 | 64.62 | 80.54 | 63.66 | 36.78 | 24.83 |

For `سافر أحمد إلى القاهرة.` the medium Q8_0 runtime finds the person and place, but assigns X to أحمد and NOUN to القاهرة. Dependency accuracy remains limited even on newswire. The hadith and historical book scores should not be used as evidence of scholarly reliability.

### Conversion fidelity

Minimum output cosine across POS, relations, entities and arcs on a separate 36-sentence panel. Exact tokens require all four decoded decisions to match. Biases stay F32. Only the listed matrices receive explicit F16 overrides in the quantized variants.

| GGUF | Bytes | Minimum cosine | Exact tokens | F16 overrides |
|---|---:|---:|---:|---|
| ar_v2_sm-f32 | 4,215,744 | 1.000000 | 171/171 | none |
| ar_v2_sm-f16 | 2,108,416 | 1.000000 | 171/171 | none |
| ar_v2_sm-q8_0 | 1,120,576 | 0.999796 | 171/171 | none |
| ar_v2_sm-q4_0 | 599,616 | 0.974921 | 167/171 | mixer, arc |
| ar_v2_md-f32 | 12,743,872 | 1.000000 | 171/171 | none |
| ar_v2_md-f16 | 6,372,608 | 1.000000 | 171/171 | none |
| ar_v2_md-q8_0 | 3,394,688 | 0.999824 | 171/171 | arc |
| ar_v2_md-q4_0 | 1,837,376 | 0.991883 | 165/171 | mixer, labels |
| ar_v2_lg-f32 | 25,781,824 | 1.000000 | 171/171 | none |
| ar_v2_lg-f16 | 12,891,776 | 1.000000 | 171/171 | none |
| ar_v2_lg-q8_0 | 6,849,536 | 0.999910 | 171/171 | none |
| ar_v2_lg-q4_0 | 3,635,840 | 0.984755 | 169/171 | labels |

## Data and attribution

* [MASAQ v3](https://doi.org/10.17632/9yvrzxktmr.3), Majdi Sawalha, Sane Yagi, Faisal Alshargi, Bassam Hammo and Abdallah Alshdaifat, 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source credits [Tanzil](https://tanzil.net/), © 2007–2021 Tanzil Project, [CC BY 3.0 with a verbatim-text notice](https://tanzil.net/docs/Text_License). Keep the source intact. No Qurʾan text ships with these models. Group segments by word ID within each verse. Map supported stem categories to coarse POS and mask the rest. Skip examples with embedded whitespace inside word fields. A stem category can differ from a contextual syntactic tag.
* [Hadith for LaTeX](https://ctan.org/pkg/hadith), public domain. The same source used in CrispFolio supplies Bukhārī, Muslim, Abū Dāwūd, Tirmidhī, Nasāʾī, Ibn Mājah and Mālik. Sample up to 2,600 clauses per collection. Reserve Bukhārī chapters 1, 5 and 27 and Mālik chapters 1, 14 and 58 entirely for CrispFolio.
* Public-domain editions from Bibliotheca Alexandrina via the Internet Archive. Run fresh OCR on al-Ghazālī’s [Miʿyār al-ʿilm](https://archive.org/details/AAlexandrina-141230), al-Bayḍāwī’s [Ṭawāliʿ al-anwār](https://archive.org/details/AAlexandrina-188001) and Muḥammad ʿAbduh’s [Risālat al-tawḥīd](https://archive.org/details/AAlexandrina-193574). Use scan pages 26–115 for the first book and 16–115 for the others. Break at OCR confidence below 65. Retain groups of at least five tokens. OCR errors and incomplete sentences remain.
* [Tatoeba contributors](https://tatoeba.org/en/downloads), Arabic detailed export, [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/). Select attributed sentences of 5–45 tokens without Latin letters. Preserve author and sentence ID in the source snapshot.
* [Arabic IAHLT NER](https://huggingface.co/datasets/HebArabNlpProject/arabic-iahlt-NER), Israeli Association of Human Language Technologies, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Project overlapping annotations to tokens, taking the longest supported span first. Merge GPE into LOC and keep PER and ORG. Other categories map to O. Only the entity loss applies to these examples.
* [Stanford Stanza Arabic](https://huggingface.co/stanfordnlp/stanza-ar), Apache 2.0. Use the pretrained models to label pretokenized sentences outside IAHLT. The teacher supplies dependencies and entities, plus POS outside MASAQ. Its annotations can carry modern Arabic biases and errors on Classical Arabic. No teacher tensors are copied.

CrispFolio’s 1,002 held-out vocalization readings supply no dependency supervision. They stay outside fitting and checkpoint selection. The digital OpenITI editions, WikiANN and the PADT training and development splits are excluded. The optional [UD Arabic PADT test set](https://universaldependencies.org/treebanks/ar_padt/index.html), CC BY-NC-SA 3.0, is a separate evaluation input only.

## Splits and interpretation

Assign whole surahs, hadith chapters or OCR pages by their number modulo ten. Remainder 0 is test and 1 is development. Apply the same rule to Tatoeba sentence IDs. Follow IAHLT’s official splits. Drop exact duplicate normalized sequences, preferring test to development to training within each source group. IAHLT takes priority over other sources in the final merge. Paraphrases, repeated passages and related chains of transmission can cross these boundaries. Page splits test other pages of the same book.

Use the native decoder with supplied token boundaries for evaluation. Report MASAQ stem POS accuracy and IAHLT token micro-F1 over the three non-O classes separately. PADT collapses multiword tokens and masks dependents with multiple external attachments. UAS counts correct heads including the root. LAS also requires the correct coarse relation, with unsupported relations mapped to other. This is a surface-token benchmark with punctuation, distinct from official UD evaluation. Other dependency scores measure teacher agreement. Do not interpret aggregate scores across different annotation sources as gold performance.


See [training details](TRAINING.md), [precision trials](v2/precision.json) and [per-domain scores](v2/metrics.json).

## Legacy v1 fixtures

Experimental Arabic surface-token tagging, entity labeling and dependency scoring for CrispEmbed. These are **integration models trained on 20 hand-written sentences**. They are useful for testing the native runtime, training pipeline and quantization. Expect errors on new text. No general accuracy, dialect coverage or production suitability has been established.

Start with `ar_core_sm-q8_0.gguf`. The three widths (32, 96, 192) share the same data. The larger sizes have no proven accuracy advantage. Architecture `crisp_ar_v1` uses hashed lexical, prefix, suffix and neighboring-token features, a tanh hidden layer, three label heads and biaffine attachment scores. The decoder builds a single rooted tree. Entities in this head cover one token.

Use a CrispEmbed build with the optional Arabic NLP module. The runtime changes are on a local development branch and may be unavailable in released builds. Example with a downloaded model file

```sh
CRISPEMBED_ARABIC_NLP=1 crisp-ar --model ar_core_sm-q8_0.gguf 'سافر أحمد إلى القاهرة.'
```

These files do not contain the separate Camel Morph databases, Ichkil diacritizer, XLM-R NER or E5 embeddings. Each optional resource has its own terms.

### V1 precision measurements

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
