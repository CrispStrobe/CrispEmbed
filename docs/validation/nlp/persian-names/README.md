# Persian names and POS across two treebanks

Adding weak supervision from named entities raised PerDT proper-noun F1 from **46.53% to 51.54%** and recovered 28 net POS decisions. On Seraji it lost 153 decisions. The released Persian model remains the default.

| Model | PerDT correct / 23,770 | PerDT proper-noun precision | PerDT proper-noun recall | Seraji correct / 15,897 |
| --- | ---: | ---: | ---: | ---: |
| Released | 22,130 (93.10%) | 71.80% | 34.41% | 13,503 (84.94%) |
| Classifier row only | 22,132 (93.11%) | 71.99% | 34.50% | 13,500 (84.92%) |
| Classifier row with name supervision | 22,158 (93.22%) | 68.15% | 41.44% | 13,350 (83.98%) |

The [paired comparisons](persian-names.json) resample sentences 10,000 times. Against the release, name supervision gained 0.12 points on PerDT, with a 95% interval of +0.02 to +0.22. It lost 0.96 points on Seraji, with an interval of −1.17 to −0.77. On raw text, surface span-and-tag F1 rose from 93.04% to 93.15% on PerDT and fell from 84.94% to 83.98% on Seraji. Both treebanks remain evaluation-only. PerDT has 1,110 scored proper nouns. The evaluated Seraji inventory has none. Our predictions use PROPN and are scored as mismatches when the Seraji annotation uses another tag. Proper-noun recall is undefined on that panel.

## What was trained

We used the released Persian distilled Q8 directly. The training code reads the compact POS weights and splitter with the format and digest checks in the script. It freezes the character and sentence encoders and fits an additive delta to the PROPN classifier row and bias. The comparison fits that same row with or without the name loss, and otherwise holds the POS rows, regularization and 140 full-batch updates fixed. Both runs use the existing permitted Persian labels. The name arm adds a positive-only loss at weight 0.025 on 3,391 words from 2,718 screened sentences. These are single-token person names or human settlement names, drawn from the Farsi train split. Multiword names and unlabeled words supply no name loss. Entity annotations are weak UPOS supervision.

The [MultiCoNER v2 authors](https://aclanthology.org/2023.semeval-1.310/) are Besnik Fetahu, Sudipta Kar, Zhiyu Chen, Oleg Rokhlenko and Shervin Malmasi. Their [dataset](https://huggingface.co/datasets/MultiCoNER/multiconer_v2) is CC BY 4.0. We screened normalized full sentences and five-word sequences against the original Persian POS rows, MultiCoNER dev, both UD test texts and other selected sentences. No UD label enters training. The screen rejected 469 candidate training rows. It cannot detect all overlap with the original POS teacher.

The native checks verified byte equality for all untouched tensors and classifier rows. Only the PROPN row and its F32 bias differ. The [precision comparison](persian-precision.json) shows that the updated Q8_0 row reproduces all 156 native POS decisions against its prequantization reference in `crispembed-diff-arabic`. No additional F16 retention was needed on this panel.

## Review new Persian examples

The [blind POS panel](persian.review.json) includes 48 MultiCoNER development examples with 873 supplied tokens. It preserves the supplied written forms and joins them with spaces. It does not claim to reconstruct original whitespace. The panel omits entity labels and POS predictions. Its builder checks exact normalized sentences and five-word windows against the original POS rows, the entire MultiCoNER training file, both UD test texts and selected passages. It retains 681 candidates before the final sample from 823 length-eligible sentences.

Prepare two separate blank sheets with the [CrispFolio review scripts](https://github.com/CrispStrobe/CrispFolio/blob/a85e772b1b6cda5eccea87db362e63ec91ca62d0/docs/nlp-review-panels.md). Use one written convention for proper names, common nouns and compound names. Adjudicate boundaries and POS labels before using the panel for evaluation.

## Reproduce

Use the [continuation workspace](../../../../tools/nlp/V3.md), the pinned `fa.soft.jsonl`, `fa.split.pt`, `baseline/fa.gguf` from the demo manifest and the native evaluator and diff tools in `build`. Use a hosted CUDA worker.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=1
base=https://huggingface.co/datasets/MultiCoNER/multiconer_v2/resolve/4be2d62c912977ee26ed14d2553a4fe17ca3d980/FA-Farsi
for part in train dev; do curl -fsSL "$base/fa_$part.conll" -o "fa_$part.conll"; done
python tools/nlp/fetch_ud.py perdt data
python tools/nlp/fetch_ud.py fa_seraji data
python tools/nlp/persian_names.py
python tools/nlp/report_persian_names.py
python tools/nlp/report_persian_names.py --precision
python tools/nlp/persian_names_review.py
```
