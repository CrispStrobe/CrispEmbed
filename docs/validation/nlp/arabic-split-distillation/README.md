# Arabic POS across clitic splits

Distillation gained seven POS decisions against its matched continuation on PADT and lost 52 on PUD. The released Arabic Q8 scored higher than both continuations. It remains at **94.79% on PADT**, 51 net correct decisions short of 95%.

| Model | Development / 28,012 | PADT / 23,537 | PUD / 20,747 | PUD raw component span and tag F1 |
| --- | ---: | ---: | ---: | ---: |
| Released | 24,928 | 22,310 (94.79%) | 16,430 (79.19%) | 74.27% |
| Predicted splits with cross-entropy | 24,975 | 22,301 (94.75%) | 16,160 (77.89%) | 73.01% |
| Predicted splits with cross-entropy and distillation | 24,927 | 22,308 (94.78%) | 16,108 (77.64%) | 72.83% |

The [paired results](split-distillation.json) resample sentences 10,000 times. Distillation changed PADT by +0.03 points against the control, with a 95% interval of −0.06 to +0.11. It changed PUD by −0.25 points, with an interval of −0.37 to −0.13. Against the release, its PUD interval was −1.80 to −1.31 points. Raw PUD surface span and tag F1 differed by less than 0.01 points, while component span and tag F1 fell by 1.44 points. All models used the same splitter. The choice of surface or component evaluation changes how many grammatical words the score covers.

Both continuations reuse the 58,097 training sentences and 1,101,297 written words from the [continued Arabic dataset](../followup/README.md). In 25,375 sentences the predicted expansion changed the component strings. In another 1,951, it kept the strings and changed at least one representative. The frozen tagger read the supplied components. The student read the predicted components. We aligned them by written word and applied the auxiliary loss only in sentences with a changed split or representative and on words where the teacher agreed with the existing training tag. Of 691,300 observed labels in these sentences, 673,922 passed that check. The labels are largely automatic. Agreement does not establish that the label is correct.

The matched runs use identical batches, seed 281226, three epochs and 3,633 optimizer steps. They export the final update. The auxiliary loss compares POS probabilities at temperature 2 with coefficient 0.5 after temperature scaling. Both Q8_0 models keep `arc.weight` in F16 and match 79 of 79 reference decisions in `crispembed-diff-arabic`. PADT and PUD remain evaluation-only. This is a one-seed comparison on reused benchmarks.

## Reproduction on a hosted CUDA worker

Use [the continuation workspace](../../../../tools/nlp/V3.md), including the verified `ar.soft.jsonl`, `ar.refined.pt`, `ar.split.pt`, medium v2 F32 base, native evaluator and quantizer, and released `baseline/ar.gguf`.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=1
python tools/nlp/arabic_split_distill.py
bash tools/nlp/eval_arabic_registers.sh split-control split-distill
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/report_arabic_split.py
```

## Modern Arabic annotation panel

The [blind POS panel](modern-iahlt.review.json) contains 48 passages from 48 document IDs in the official IAHLT test split. The sampler found 364 eligible sentences from document IDs absent from IAHLT training and validation. Of those, 280 survived a normalized full-sentence and five-word overlap check against the two IAHLT splits, the continued POS source file, PADT and PUD. A deterministic sample takes at most one passage per document and screens overlaps among the selected passages. The panel retains the source text and does not include POS labels or model predictions.

Israeli Association of Human Language Technologies supplied the Arabic IAHLT text under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original test split has previously been used for named-entity evaluation. The screen can miss differently segmented or paraphrased text and cannot establish independence from the upstream teacher's training. Treat the passages as evaluation candidates and have two reviewers annotate and adjudicate them before scoring.

To reproduce the panel, keep the same POS and UD files and fetch the three pinned IAHLT splits.

```sh
base=https://huggingface.co/datasets/HebArabNlpProject/arabic-iahlt-NER/resolve/f3b43f40dcef6ea30c46aee455ede12f8333601a
for split in train val test; do
    curl -fsSL "$base/iahlt_ner_$split.jsonl" -o "$split.ner"
done
python tools/nlp/arabic_modern_review.py
```

Open the file with the [CrispFolio blind review tool](https://github.com/CrispStrobe/CrispFolio/blob/4957ff17/tool/review_nlp.html). The same panel generates a blank JSON sheet with `python tool/compare_nlp_reviews.py modern-iahlt.review.json` from the CrispFolio checkout with the panel in the working directory.
