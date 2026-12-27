# Arabic names and part-of-speech training

The [released Arabic Q8](https://huggingface.co/cstr/CrispNLP-GGUF/resolve/534282385c96b41eda3925255e86c92f7f6634fc/followup/ar_v3_continued-q8_0.gguf) keeps its POS weights. All four new training runs scored below the release on PADT and PUD. A separate change to the C++ entity decoder improved **entity token F1 from 80.03% to 81.61%** on Arabic IAHLT. The decoder now recognizes more people, places and organizations. Its precision falls by 3.25 percentage points.

## Try it

```sh
crispembed --nlp ar nlp-ar-v3-continued 'سافر محمد من دمشق إلى بغداد.'
```

Look for محمد as a person and دمشق and بغداد as locations. The original decoder misses محمد here. Set `CRISPEMBED_NLP_LEGACY_DECODE=1` for the previous decisions, including the older dependency decoder. The new thresholds apply only when the Arabic v3 model declares the measured POS and base checkpoint hashes. They do not affect POS prediction, splitting or external entity models. No new GGUF is required.

## Entity results

The Israeli Association of Human Language Technologies provides the [Arabic IAHLT named entity dataset](https://huggingface.co/datasets/HebArabNlpProject/arabic-iahlt-NER/tree/f3b43f40dcef6ea30c46aee455ede12f8333601a) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original medium v2 entity head used the training split. We kept its weights fixed. We selected margins on the official validation split and then evaluated the selected rule on the official test split. No test annotation entered the fit.

The [test comparison](entities.json) covers all 4,915 records, 7,574 tokenized sentences, 3,214 document IDs and 178,877 surface tokens. Inputs use the shared Python surface tokenizer and supplied boundaries. We convert character offsets to UTF-8 bytes, map GPE to LOC and project the longest overlapping supported mention onto each token as in the v2 training recipe. Scores measure individual typed tokens. They give no credit for predicting the wrong entity type and do not measure exact multiword mentions.

| Test measure | Original | Calibrated |
| --- | ---: | ---: |
| Predicted entity tokens | 17,027 | 19,001 |
| Correct of 19,957 labeled entity tokens | 14,799 | 15,897 |
| False positives | 2,228 | 3,104 |
| Precision | 86.91% | 83.66% |
| Recall | 74.15% | 79.66% |
| Micro F1 | 80.03% | 81.61% |
| Person F1 | 83.88% | 86.96% |
| Location F1 | 83.17% | 83.71% |
| Organization F1 | 72.87% | 73.66% |

The [native replay](native.json) checked all 178,877 calibrated decisions and unchanged POS predictions against the original executable's audit scores. It also checked the legacy switch on 2,771 tokens across 64 sentences where at least one decision changed.

### Shared text and documents

The official splits share document IDs. The [screened comparison](screened.json) removes test sentences that match a normalized full sentence or share five consecutive lexical tokens with IAHLT training, validation or the additional POS training books. The strictest comparison also drops document IDs present in IAHLT training or validation. Intervals use 10,000 paired resamples of entire document IDs. These screens cannot detect all quotations or textual variants.

| Test subset | Documents | Tokens | Original F1 | Calibrated F1 | 95% interval for change in points |
| --- | ---: | ---: | ---: | ---: | ---: |
| Official test | 3,214 | 178,877 | 80.03% | 81.61% | +1.27 to +1.91 |
| Exclude shared text | 2,592 | 124,564 | 78.63% | 80.37% | +1.31 to +2.18 |
| Also exclude shared documents | 205 | 6,799 | 74.67% | 76.58% | +0.14 to +3.53 |

Only 205 documents remain under the stricter check. The results describe modern IAHLT texts. They do not establish accuracy on Quranic, hadith or philosophical prose.

### How the thresholds work

The [validation sweep](calibration.json) used 180,259 tokens. For each token, the decoder takes the highest person, location or organization score and subtracts the outside score. It emits the best type only if this difference exceeds the threshold and the POS tag is not punctuation. We tried a common threshold, thresholds by POS group, by entity class and by both. We searched from −4 to +4 in quarter steps to maximize micro F1 and preferred the first simpler rule within 0.1 point of the best. This chose six thresholds with 81.60% validation F1 against 80.01% originally.

| Predicted POS | Person | Location | Organization |
| --- | ---: | ---: | ---: |
| X | −2.00 | −1.50 | −0.50 |
| Other | +0.25 | −0.75 | −0.25 |

X often marks a name in the Arabic teacher's annotation conventions. In the [training alignment](alignment.json), 21,808 of 24,807 tokens fully inside person mentions received automatic X tags and only 206 received PROPN. There were also 36,590 X tags outside annotated entities. An X tag alone is insufficient to identify a name.

## Four POS training runs

The [matched continuations](registers.json) start from the same [continued Arabic weights](../followup/README.md) with the original vocabulary and splitter. All use seed 271235, 4,844 AdamW steps, batches of up to 48 sentences, four passes of 1,211 steps and the average of the parent and four endpoints. We evaluated that final average for every run. Training uses the existing permitted component labels from 391,411 book surfaces and 709,886 modern IAHLT surfaces. The modern rows are the same 30,840 sentences as in the POS training input. The [book register](../distilled/ar.sources.json) credits the Arabic E-Book Corpus and Hindawi editions.

Control and entities use 2,572 modern and 2,272 book updates. Modern and joint use 4,360 modern and 484 book updates. Entities and joint add a temporary classifier predicting entity categories at each surface's representative component, with loss weight 0.25. We weight positive examples three times as much as outside tokens. We use the innermost fully containing annotation and mask partial or conflicting spans, including 8,570 masked surfaces. This training objective is separate from the longest-overlap entity evaluation above. The temporary classifier is discarded after training.

| Model | Book development correct / 28,012 | PADT correct / 23,537 | PADT POS | PUD correct / 20,747 | PUD POS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Released | 24,928 | 22,310 | 94.79% | 16,430 | 79.19% |
| Control | 24,860 | 22,267 | 94.60% | 16,427 | 79.18% |
| Entities | 24,837 | 22,279 | 94.66% | 16,426 | 79.17% |
| Modern | 24,802 | 22,263 | 94.59% | 16,427 | 79.18% |
| Joint | 24,790 | 22,268 | 94.61% | 16,421 | 79.15% |

The entity loss gained 12 decisions against the control on PADT but lost 31 against the release. All four runs used `crispembed-quantize` Q8_0 with `arc.weight` in F16 and matched the reference on all 79 panel decisions through `crispembed-diff-arabic`. No candidate replaces the release. The experiments use a single seed. The two UD sets remain evaluation-only, use the [16-tag comparison](../transfer/README.md) and have been inspected before. Full results include raw POS span scores, literal component scores, screened comparisons and sentence bootstrap intervals. Arabic still needs 51 additional correct decisions on PADT to reach 95%.

## Linux desktop and CLI

Download preview 2 for [CrispFolio](https://github.com/CrispStrobe/CrispFolio/releases/tag/nlp-linux-preview-2) or [CrispOffice](https://github.com/CrispStrobe/CrispOffice/releases/tag/nlp-linux-preview-2). Both launchers use the calibrated helper by default. A configured executable path takes precedence. The packages keep the original app binaries and verse scanner. On hosted Linux, both desktop apps started under Xvfb with their own packaged helper selected. Both CLIs matched native predictions on 37 tokens in five languages and recognized the three names above. The graphical check covered startup and the helper path.

### Upgrade the first preview by hand

The [release](https://github.com/CrispStrobe/CrispEmbed/releases/tag/crispnlp-wasm-v3) includes the offline browser bundle and an unsigned Linux x86-64 helper. The Linux helper needs glibc 2.38 and GLIBCXX_3.4.32 or newer. Check the release checksums before use. To use the helper with the [CrispFolio](https://github.com/CrispStrobe/CrispFolio/releases/tag/nlp-linux-preview-1) and [CrispOffice](https://github.com/CrispStrobe/CrispOffice/releases/tag/nlp-linux-preview-1) previews, set these variables before starting the applications or CLIs from the same shell.

```sh
export CRISPNLP_EXECUTABLE="$PWD/crisp-ar"
export CRISPOFFICE_CRISP_AR="$CRISPNLP_EXECUTABLE"
```

The first previews contain the earlier helper. On hosted Linux their two compiled CLIs reproduced the five native samples with the new helper and returned the same three names for the Arabic example. Chromium reproduced all five native example documents, doubled inputs and Arabic entity byte offsets using the rebuilt WebAssembly module.

## Reproduce the experiments

Follow the [hosted setup](../../../../tools/nlp/V3.md) with the standalone CMake tools built in `build`. Use the release file as `baseline/ar.gguf` and the [pinned Arabic IAHLT files](https://huggingface.co/datasets/HebArabNlpProject/arabic-iahlt-NER/tree/f3b43f40dcef6ea30c46aee455ede12f8333601a). The calibration and native replay need only the inference model and the validation and test files. All scripts check input digests.

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=1
mkdir -p baseline
curl -fL https://huggingface.co/cstr/CrispNLP-GGUF/resolve/534282385c96b41eda3925255e86c92f7f6634fc/followup/ar_v3_continued-q8_0.gguf -o baseline/ar.gguf
root=https://huggingface.co/datasets/HebArabNlpProject/arabic-iahlt-NER/resolve/f3b43f40dcef6ea30c46aee455ede12f8333601a
for split in val test; do
  curl -fL "$root/iahlt_ner_$split.jsonl" -o "$split.ner"
  python tools/nlp/arabic_entity_margin.py build/eval-crisp-ar "$split"
  python tools/nlp/calibrate_arabic_entities.py "$split"
done
python tools/nlp/verify_arabic_entities.py build/eval-crisp-ar
```

For the training and overlap checks, restore the original `ar.soft.jsonl`, `ar.refined.pt`, `ar.split.pt` and `ar_v2_md-f32.gguf` from the Arabic continuation workspace. The inference download does not contain these training artifacts. Use a fresh directory for each run. The report reads the four completed exports and can run alongside training.

```sh
curl -fL "$root/iahlt_ner_train.jsonl" -o ar.ner
python tools/nlp/arabic_entities.py
python tools/nlp/screen_arabic_entities.py
python tools/nlp/arabic_registers.py
bash tools/nlp/eval_arabic_registers.sh control entities modern joint
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/report_arabic_registers.py
```
