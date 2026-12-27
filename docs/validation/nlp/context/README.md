# How far is each sentence tagger from 95%?

The five default GGUFs are pinned in the [browser manifest](../../../../examples/wasm-nlp/models.json). The [audit](context.json) verifies the artifact and external evaluation hashes, counts per-tag errors and reports the integer number of additional correct decisions needed at fixed coverage. These are repeatedly used test sets. The figures do not establish accuracy on unseen historical books.

| Language | Benchmark | Correct | POS | Excluding gold punctuation | Joint span and POS F1 | Net corrections to reach 95% |
|---|---|---:|---:|---:|---:|---:|
| Arabic | PADT | 22,310/23,537 | 94.79% | 94.29% | 94.75% | 51 |
| Ancient Greek | Perseus | 18,309/20,924 | 87.50% | 85.92% | 87.44% | 1,569 |
| Hebrew | IAHLT Knesset | 1,693/1,844 | 91.81% | 90.42% | 90.82% | 59 |
| Persian | PerDT | 22,130/23,770 | 93.10% | 92.42% | 93.04% | 452 |
| Latin | ITTB | 28,667/29,839 | 96.07% | 95.43% | 95.50% | 0 |

## Which mistakes recur?

Arabic has 287 gold X tokens labelled NOUN and 133 errors in the opposite direction. Review foreign words, names, unknowns and token alignment before changing the tag policy. In Persian the largest single confusion is 592 proper names labelled common nouns. Hebrew has 20 of the same error on a much smaller panel. A historical name lexicon needs separate testing in each script.

In Greek the largest error is 496 adverbs labelled coordinating conjunctions. Another 448 gold common nouns were tagged PROPN. [Perseus](https://universaldependencies.org/treebanks/grc_perseus/index.html) and [PROIEL](https://universaldependencies.org/treebanks/grc_proiel/index.html) differ in their use of PROPN. Even crediting those 448 decisions would leave a shortfall of 1,121. We retain the original gold tags and count every mismatch.

## Training experiment

We continued each default checkpoint for six epochs on the corresponding hash-checked permitted rows. Epoch zero remained eligible. Two linear heads predicted the next and previous observed POS tags in the same sentence. They shared the last hidden features of the sentence tagger. Padding, unlabelled neighbours and sentence boundaries never supplied a target. We dropped the auxiliary heads before GGUF export. The experiment changes neither the parser nor the named entity model.

The continuation control used auxiliary weight zero and seed 291226. The additional run used weight 0.25 and seed 301226. Comparing these two runs cannot isolate the effect of the auxiliary objective because the seeds differ. For each development winner we checked the native F32 and Q8 logits against PyTorch, ran the POS tensor comparison, and compared the Q8 model with its deployed counterpart using 10,000 paired sentence resamples. The Q8 files retain the F16 arc projection for Arabic and Greek and the F16 relation projection for Persian.

| Language | Default | Continued without neighbours | Continued with neighbours |
|---|---:|---:|---:|
| Arabic | 94.79% | Epoch zero | Epoch zero |
| Greek | 87.50% | 86.92% | 87.09% |
| Hebrew | 91.81% | 91.49% | Epoch zero |
| Persian | 93.10% | 93.08% | 93.01% |
| Latin | 96.07% | 96.03% | 96.03% |

All seven development winners lost correct decisions against the deployed Q8 files. The Greek auxiliary run, for example, fixed 240 and broke 326. The other three runs retained epoch zero and did not trigger a repeat test. No production POS weights changed.

## Reproduction

Use the [continuation workspace](../../../../tools/nlp/V3.md) with the same soft JSONL, splitter, teacher base and selected parent checkpoint digests, the prepared evaluation splits, native tools in `build` and the released Q8s in `baseline/{ar,fa,grc,he,la}.gguf`. Keep the Latin parent at `replay/la.refined.pt`. The two runs must use clean output directories. Move the first directory before fitting the second.

```bash
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=1
for run in control adjacent; do
  if [ "$run" = control ]; then seed=291226; weight=0; else seed=301226; weight=0.25; fi
  for lang in ar grc he fa la; do
    python tools/nlp/context_pos.py "$lang" --seed "$seed" --aux "$weight" || exit 1
    if test -s "context/$lang/best.pt"; then
      bash tools/nlp/eval_context.sh "$lang" || exit 1
    fi
  done
  mv context "$run"
done
python tools/nlp/report_context.py context.json control adjacent
```

The report contains aggregate counts and hashes. The 48 additional [review passages](https://github.com/CrispStrobe/CrispFolio/blob/9c244458/docs/nlp-review-panels.md) are awaiting independent annotation. They supplied no labels or model-selection signals here.

## Precision check

The Persian control matched 155 of 156 probe tags after Q8 quantization. Keeping its character embedding, character LSTM, transformation and relation projection in F16 restored all 156. The [paired result](fa-mixed.json) still lost nine decisions against the deployed model. Check the sweep in the audit before changing tensor storage. Repeat this comparison on the file selected by `precision_v3.py --repair-q8` with

```bash
python tools/nlp/paired_pos.py fa build/eval-crisp-ar perdt.jsonl baseline/fa.gguf \
  control/fa/fa_v3_md-mixed.gguf fa-mixed.json
```

## Matched-seed repeat and focused corrections

The [repeat](matched.json) used seed 291226, six epochs, the same parent and training data hashes, and the same development denominators as the control. Only the adjacent-tag loss weight changed from zero to 0.25. Arabic and Hebrew selected the initial checkpoint. The three new development winners lost 4 Persian, 175 Ancient Greek and 24 Latin correct predictions on their external tests compared with the deployed Q8 files. This is one matched seed.

A [separate experiment](contrast.json) froze the sentence encoder and refit the log odds of two competing tags on observed, permitted training labels. The update adds opposite shifts to the two classifier rows. It preserves their mean score and leaves every other row unchanged. [The fitter](../../../../tools/nlp/contrast_pos.py) selects the smallest scale maximizing the total number of correct development decisions, including scale zero. The pairs were motivated by earlier aggregate benchmark errors. Treat the results as exploratory.

| Language | Contrast | Scale | Development gain | Test change vs deployed Q8 |
|---|---|---:|---:|---:|
| Arabic | X and NOUN | 0 | 0 | Unchanged |
| Ancient Greek | ADV and CCONJ | 0.5 | 4 | −8 |
| Hebrew | PROPN and NOUN | 0 | 0 | Unchanged |
| Persian | PROPN and NOUN | 0.25 | 2 | +11 |

Persian improved from 22,130 to 22,141 of 23,770 (93.15%). It corrected 28 decisions and lost 17. The paired 95% sentence bootstrap interval for the gain was −0.009 to +0.103 percentage points. The existing model remains the default. Neither Greek nor Latin gained from keeping additional recurrent weights in F16. This restored all probe decisions but lost 11 and 26 external decisions respectively against the defaults. See the [Greek](grc-mixed.json) and [Latin](la-mixed.json) replays. The original component scores and tensor sweeps are retained in the two reports above.

To reproduce, start in independent copies of the workspace above. For the matched run use the original loop with seed 291226 and weight 0.25. Collect the results with `python tools/nlp/report_context.py matched.json context`. For the focused experiment run

```bash
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=1
for lang in fa he grc ar; do
  python tools/nlp/contrast_pos.py "$lang" || exit 1
  if test -s "context/$lang/best.pt"; then
    bash tools/nlp/eval_context.sh "$lang" || exit 1
  fi
done
python tools/nlp/report_context.py --contrast contrast.json context
```

The [dependency and entity changes](../trees/README.md) are independent of these POS experiments and use the five original taggers.

## Later splitter and Hebrew data experiments

The [native replay results](../replay/README.md) measure the effect of replacing the Arabic splitter with fixed POS weights, replaying representative selection errors and extending Hebrew training with science, philosophy and religious scholarship. The five default scores above still apply.
