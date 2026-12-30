# Matched Tafsir encoder comparison

Adapting the contextual encoder raised coarse nominal and finite-verb agreement on pointed Qurʾanic words from **77.10% to 87.79%**. The first run compares 8,560 targets in the same 22 reserved surahs as the published Tafsir checkpoint.

| Supplied-token panel | Targets | General Arabic | Published Tafsir | Classifier | Character layers | Contextual encoder |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reserved surahs, pointed | 8,560 | 1,738 (20.30%) | 6,600 (77.10%) | 6,725 (78.56%) | 7,316 (85.47%) | 7,515 (87.79%) |
| Same verses without short vowels | 8,560 | 5,581 (65.20%) | 7,041 (82.25%) | 7,238 (84.56%) | 7,310 (85.40%) | 7,564 (88.36%) |
| Modern Arabic PADT | 23,537 | 22,310 (94.79%) | 22,259 (94.57%) | 22,255 (94.55%) | 22,274 (94.63%) | 22,272 (94.63%) |
| Arabic PUD | 20,747 | 16,430 (79.19%) | 16,388 (78.99%) | 16,417 (79.13%) | 16,391 (79.00%) | 16,369 (78.90%) |

The encoder gained 10.69 percentage points over the published Tafsir model, with a 95% paired surah interval of +9.63 to +11.99. The gain over the matched classifier arm was 9.23 points, with an interval of +8.05 to +10.62. The same encoder arm improved the coarse labels by 6.11 points with short vowels removed. The [first run](first.json) records the per-arm development counts, input hashes, paired estimates and native precision panel.

The [second training seed](repeat.json) reproduced the gain on the same passages. The contextual encoder scored **88.04%** (7,536 of 8,560), and the classifier scored **77.51%** (6,635 of 8,560). The contextual encoder gained 10.93 points over the published model with a paired surah interval of +9.87 to +12.10, and 10.53 points over the classifier with an interval of +9.17 to +11.89. The gain over the published model remained 6.04 points with short vowels removed. Both second-seed GGUFs matched all 79 native precision-panel references.

The modern panels measure the established supplied-token UPOS inventory. The contextual encoder scored 94.55% raw span-plus-POS F1 on PADT and 62.26% on PUD. The general Arabic checkpoint scored 94.75% and 62.23%, respectively. The Qurʾanic figure measures two coarse categories on supplied word boundaries. The first- and second-seed contextual encoders scored 78.90% and 78.67% supplied-token UPOS on PUD. General Arabic scored 79.19%. Full independent Qurʾanic POS verification remains open.

This experiment starts with the published Tafsir mixed-precision checkpoint. The three arms train the final classifier, the character encoder and classifier, or all contextual layers and the classifier. The word embedding table is frozen. All arms use the same 384 replay and Tafsir batches, the same reserved surahs, and the same temperature-scaled replay loss. The added layers use one fifth of the classifier learning rate.

The supervised loss covers the nominal and finite-verb classes used in the existing [Tafsir evaluation](../arabic-tafsir/README.md). Training uses the same pinned CC BY 4.0 Tafsir Center annotations and the existing permissive Arabic replay. Both the pointed and unpointed views preserve the original word labels. Whole and five-word overlaps with the reserved partitions are excluded from replay. Development selects by pointed agreement, unpointed agreement and then modern POS. The report compares all three fixed endpoints on reserved surahs, PADT and PUD. It also checks raw span and tag F1 for the development-selected arm.

The [explicit grammar experiment](../tafsir-grammar/README.md) starts from this contextual export and adds four classes from the aligned word syntax descriptions.

## Hosted run

Use the [continuation setup](../../../../tools/nlp/V3.md), the pinned Arabic Q8 defaults and Tafsir mixed GGUF, the Arabic splitter, Arabic v2 F32 base, and the pinned Tafsir alignment. Place the general model at `baseline/ar.gguf` and the Tafsir model at `baseline/ar-tafsir.gguf`. Fetch PADT and PUD into `data` for evaluation.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp
python tools/nlp/tafsir_rows.py tafsir-input --out tafsir-aligned.jsonl
python tools/nlp/tafsir_encoder_fit.py tafsir-aligned.jsonl
bash tools/nlp/eval_tafsir_encoder.sh
```

For a hosted CPU worker, pass `--device cpu --threads 4` to the fitter. The native check retains the F16 POS linear matrices and arc projection. It uses `crispembed-diff-arabic` to compare each export with the corresponding fitted reference.

The first comparison ran on Kaggle CPU with four PyTorch threads. All three GGUF exports agreed with their prequantization references on 79 native POS decisions in the fixed precision panel.

## Checkpoint

The export uses the first-seed encoder selected on development and carries the SHA-256 in [SHA256SUMS](SHA256SUMS). The weight release is intended for Qurʾanic Arabic. General Arabic remains the standard model for modern text.

Try [Qurʾanic Arabic (contextual)](https://crispstrobe.github.io/CrispEmbed/nlp/#ar-tafsir-encoder) in the browser or [download the GGUF](https://huggingface.co/cstr/CrispNLP-GGUF/tree/main/arabic-tafsir-encoder) and use it with the standalone C++ analyzer or the CrispEmbed model alias.

```sh
crisp-ar --language ar --model ar_v3_tafsir-encoder-mixed.gguf 'إِذَا جَآءَ نَصْرُ ٱللَّهِ وَٱلْفَتْحُ'
crispembed --nlp ar nlp-ar-v3-tafsir-encoder 'إِذَا جَآءَ نَصْرُ ٱللَّهِ وَٱلْفَتْحُ'
```

The [hosted runtime check](runtime-qa.json) verified the standalone Linux analyzer on five Qurʾanic and mixed-register passages, including the UTF-8 byte ranges of every output token. Chromium using the published WASM runtime produced identical JSON for all 37 tokens across those passages.

The [CrispFolio](https://github.com/CrispStrobe/CrispFolio/releases/tag/nlp-linux-preview-5) and [CrispOffice](https://github.com/CrispStrobe/CrispOffice/releases/tag/nlp-linux-preview-5) Linux previews also use this GGUF. Select the contextual model in the picker or pass `ar-tafsir-encoder` to the [app CLIs](../../../multilingual-corpora.md#try-the-released-tools).

The training labels use Tafsir Center for Qurʾanic Studies [annotations](https://huggingface.co/datasets/tafsircenter/tafsir-mcp-data) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) as detailed in the [original adaptation report](../arabic-tafsir/README.md). CrispNLP aligns and collapses the nominal and finite-verb descriptions into two coarse labels.
