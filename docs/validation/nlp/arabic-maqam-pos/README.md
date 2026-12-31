# Arabic POS with expert MAQAM annotations

MAQAM publishes fine-grained, manually assigned POS labels for 77,429 words across 6,236 verses. This experiment fits a selector on those annotations and compares it with the decimal and closed-class extension to the Arabic native tagger. It measures transfer to PADT, PUD and independent passages separately from the Qurʾanic result. [MAQAM publication](https://aclanthology.org/2026.arabicnlp-main.11/) · [Dataset, terms and attribution](https://github.com/CAMeL-Lab/MAQAM-Quranic-Corpus/tree/2e52c1354a901e998a311c94f43d14c99f467f6f#license)

## Annotation intake

The original MAQAM annotations are © 2026 New York University Abu Dhabi, CC BY 4.0. The fitter uses the expert POS field, with clitic fields used only to mask ambiguous projections. It joins the annotations by surah, verse and word position to the separate, pinned Tafsir Center edition used in the earlier experiments. Tanzil spellings serve as alignment witnesses. The trained input uses Tafsir Center text. Verse length must match and at least one MAQAM spelling must match the corresponding Tafsir Center word after normalizing Arabic marks and common letter variants. The projection preserves native word positions, masks ambiguous categories and masks words with attached clitics other than the definite article in eligible nominal classes. [Tafsir Center sources](https://huggingface.co/datasets/tafsircenter/tafsir-mcp-data) · [Earlier grammar projection](../arabic-tafsir/README.md)

The intake keeps the original MAQAM test surahs 45–57 and every earlier Tafsir test surah outside training and calibration. The earlier Tafsir development surahs remain separate. The fitter removes exact normalized passages and shared five-word phrases with either reserved partition before choosing up to 1,400 training verses by hash.

Interjections are masked because the compact Arabic model uses a 16-tag output vocabulary without INTJ.

| Partition | Surahs | Retained verses | Projectable labels |
| --- | ---: | ---: | ---: |
| Training pool | 62 | 3,473 | 28,417 |
| Development | 20 | 1,101 | 7,574 |
| Evaluation | 32 | 1,546 | 10,541 |

The intake excludes five verses with different word counts and masks 825 spellings that fail the position check. [Source hashes and label inventory](intake.json)

## Native evaluation

The experiment reuses the native POS candidates and compares the existing logit and component feature sets. Each fit estimates whether an alternative would gain a correct tag. The models only consider native decisions where the earlier selector kept the released tag, and preserve PROPN, X, PUNCT and SYM in both directions. The fit requires positive gains in the retained MAQAM development sample and nonnegative gains on both Hindawi development works and the modern replay panel. The calibration samples use up to 800 sentences per fold. One arm and cutoff are sealed before either treebank is scored.

After removing 596 training verses that share a sentence or a five-word phrase with reserved material, the fitter uses 1,400 verses and 2,788 labelled proposals per feature set. The logits arm gains up to 85 tags on MAQAM development. Its strictest tested cutoff gains 63 and loses 53 on the modern replay. Every tested setting loses accuracy on both Hindawi works and the modern replay, so the sealed gate abstains. [Fit and calibration curves](fit.json)

The POS comparison uses identical supplied boundaries. The native raw-text comparison requires identical predicted span counts and reports exact span-and-tag F1. The screened panels exclude previously used phrases. An additional screen also excludes shared sentences and phrases with the new MAQAM input. The reviewed IAHLT morphology and Al-Ansari labels serve only to measure transfer.

| Held-out panel | Earlier lexical selector | MAQAM gate |
| --- | ---: | ---: |
| PADT, supplied tokens | 22,348 / 23,537 | 22,348 / 23,537 |
| PUD, supplied tokens | 16,445 / 20,747 | 16,445 / 20,747 |
| Official MAQAM held-out surahs, screened | 287 / 2,388 | 287 / 2,388 |

The inactive gate also reproduces the lexical control on raw span-and-tag F1, Al-Ansari and reviewed IAHLT. The official MAQAM figure measures the general selector on pointed text under this whole-word projection. All three native checks passed on Colab CPU. [Held-out scores](scores.json)

## Reproduce

Use the native build and the exact replay, splitter checkpoints, lexical receipts and evaluation archive from the earlier experiment. The first two commands obtain the allowed Tafsir Center edition and use its forms to align the pinned MAQAM annotations. [Earlier input and build commands](../arabic-context-prior/README.md#reproduce)

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/tafsir_rows.py tafsir-input --out tafsir-aligned.jsonl
python tools/nlp/maqam_pos_rows.py tafsir-aligned.jsonl --rows maqam-pos.jsonl --receipt maqam-intake.json
python tools/nlp/arabic_maqam_pos.py maqam-pos.jsonl maqam-intake.json
seal=$(sha256sum ar.maqam-pos-fit.json | cut -d ' ' -f 1)
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/arabic_maqam_pos.py maqam-pos.jsonl maqam-intake.json --evaluate-seal "$seal" --audit-archive arabic-audit.zip
```
