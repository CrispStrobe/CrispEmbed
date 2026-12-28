# Tafsir Arabic POS adaptation

On pointed Qurʾanic words from 22 reserved surahs, coarse stem agreement rose from **20.30% to 77.13%**. The matched continuation reached 23.81%. The variant loses 45 correct tags on PADT and 39 on PUD relative to the general Arabic release. Use the variant for Qurʾanic text and the general checkpoint for general Arabic.

| Panel | Scored words | Released Arabic | Matched continuation | Tafsir supervision |
| --- | ---: | ---: | ---: | ---: |
| Reserved Tafsir verses, pointed | 8,560 | 1,738 | 2,038 | 6,602 |
| Same verses without short vowels | 8,560 | 5,581 | 5,656 | 7,045 |
| Arabic PADT | 23,537 | 22,310 | 22,312 | 22,265 |
| Arabic PUD | 20,747 | 16,430 | 16,279 | 16,391 |

The pointed gain against the matched control is 53.32 percentage points with a 95% interval of +51.80 to +55.22. Without short vowels the gain is 16.23 points with an interval of +14.41 to +19.02. The [first run](first.json) resamples complete surahs and uses paired sentence resampling on the two modern treebanks.

The [second seed](repeat.json) reaches 6,649 of 8,560 pointed targets (77.68%) and 7,098 without short vowels. The respective gains over its matched control are +53.05 and +15.85 points. Relative to the general release, PADT changes by −0.21 points and PUD by −0.22. Both second-seed exports match all 79 native precision decisions.

## Training and scope

The [pinned CrispFolio exports](../../../../tools/nlp/tafsir_sources.json) match morphology to syntax at the level of verse, word index and original spelling. Tafsir Center for Quranic Studies licenses its [source data](https://huggingface.co/datasets/tafsircenter/tafsir-mcp-data) under CC BY 4.0. The derived supervision uses explicit nominal and finite-verb descriptions. It masks particles, ambiguous entries and built nouns. Refer to the [coverage audit](../sequence-pos/README.md#tafsir-center-cross-check) for the stated mapping.

We reserve 1,110 verses in surahs whose ID is a multiple of five. We set aside 1,309 development verses in surahs whose ID has remainder one. Screening full sentences and normalized five-word spans removes 895 fit verses that overlap reserved verses or earlier accepted fit verses. Training uses 2,919 retained verses in both pointed and vowel-stripped forms, yielding 45,380 observed coarse targets. The replay excludes whole or five-word overlaps with either reserved partition. Earlier Arabic corpora include Qurʾanic material, so the reserved surahs establish separation for this adaptation and replay, with possible upstream exposure. These results measure two coarse stem categories on supplied word boundaries.

Each arm updates only an additive final classifier with 256 AdamW steps on a fixed sample of 8,000 permitted replay sentences. Both arms use the shipped Q8 encoder and splitter, with identical replay batches. The Tafsir arm adds a coarse log-sum probability loss at weight 0.25. We compare the fixed final update. The native export patches `pos.upos_clf.weight` in Q8_0 and its F32 bias. All other tensor bytes match the released checkpoint. Both first-seed exports reproduce all 79 POS decisions in the native `crispembed-diff-arabic` panel, so the adaptation needs no additional high-precision tensor.

## Released precision

The alias and browser use `ar_v3_tafsir-mixed.gguf`, with the same fit as the first Q8 trial. A repeated phrase exposed one tag disagreement between native and WebAssembly. Keeping only the final classifier or recurrent weights at higher precision did not resolve it. The selected file keeps the POS linear weights in F16, with unchanged quantized word and character tables and unchanged splitter, dependency and entity weights. All 37 tokens in the [five browser precision cases](precision-browser.json) matched native output. The 79-token native precision panel also agrees with the prequantization classifier.

The [mixed export](mixed.json) recognizes 6,600 of 8,560 pointed targets (77.10%) and 7,041 without short vowels (82.25%). Relative to the general Arabic model, PADT changes by −0.22 points and PUD by −0.20. The compact Q8 trial remains available for reproducing the table.

## Use

```sh
crispembed --nlp ar nlp-ar-v3-tafsir 'إِذَا جَآءَ نَصْرُ ٱللَّهِ وَٱلْفَتْحُ'
crisp-ar --language ar --model ar_v3_tafsir-mixed.gguf 'إِذَا جَآءَ نَصْرُ ٱللَّهِ وَٱلْفَتْحُ'
```

[Browser demo](https://crispstrobe.github.io/CrispEmbed/nlp/#ar-tafsir) · [GGUF and source credits](https://huggingface.co/cstr/CrispNLP-GGUF/tree/main/arabic-tafsir)

The [CrispFolio](https://github.com/CrispStrobe/CrispFolio/releases/tag/nlp-linux-preview-4) and [CrispOffice](https://github.com/CrispStrobe/CrispOffice/releases/tag/nlp-linux-preview-4) Linux previews offer the same model in the picker and with the CLI selector `ar-tafsir`. Both packages use the pinned mixed GGUF.


## Reproduce

Restore the pinned Arabic training rows, splitter, shipped Q8 model and native build using the [continuation setup](../../../../tools/nlp/V3.md). Fetch PADT and PUD into `data`. On a CUDA worker, use a fresh output directory for each seed.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=1
python tools/nlp/tafsir_rows.py tafsir-input --out tafsir-aligned.jsonl
python tools/nlp/tafsir_pos_fit.py tafsir-aligned.jsonl --seed 281226
python tools/nlp/tafsir_pos_check.py tafsir-aligned.jsonl . tafsir-check.json
python tools/nlp/tafsir_precision.py tafsir tafsir/ar-mixed.gguf --group linear
python tools/nlp/tafsir_pos_check.py tafsir-aligned.jsonl . tafsir-mixed.json --mixed tafsir/ar-mixed.gguf
```
