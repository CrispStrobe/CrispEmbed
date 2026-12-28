# Greek POS with weighted training

The weighted GGUF reached **88.66% on Perseus**, compared with 87.50% for the expanded Greek release. On screened PROIEL it scored 81.86%, compared with 81.88% for the release. The second seed lost 0.52 points against its matched control on Perseus. The published file is an experimental option for reproducing the first result.

| Objective | Development / 28,641 | Perseus / 20,924 | Screened PROIEL / 8,003 |
| --- | ---: | ---: | ---: |
| Cross-entropy | 27,030 | 18,309 | 6,553 |
| Weighted ADV and NOUN | 27,031 | 18,552 | 6,551 |
| Focal loss | 27,053 | 18,333 | 6,555 |

On Perseus the weighted run corrected 243 net decisions. The paired 95% sentence bootstrap interval is +0.82 to +1.50 percentage points. Correct NOUN predictions rose from 3,721 to 3,915 and correct ADV predictions from 1,725 to 1,803. The [full comparison](loss.json) records gains and losses by tag and confusion. The focal run's interval includes zero.

The [second-seed run](repeat.json) used seed 261227 for both objectives and repeated the same optimizer budget. The weighted export scored 18,297 of 20,924, compared with 18,405 for its control. The paired change was −0.52 points, with a 95% interval of −0.86 to −0.17. This experiment provides insufficient evidence for a default change.

The [raw-text comparison](raw.json) scores exact UTF-8 byte spans with UPOS. Perseus span-and-tag F1 rose from 87.44% to 88.58%. It fell from 80.99% to 80.79% on the overlap-screened PROIEL subset. The supplied-token comparison omits interjections under the original 16-tag protocol. The raw comparison includes all aligned tags.

Each Q8_0 export retains `arc.weight` in F16. Both alternative objectives match all 143 reference tags in the native `crispembed-diff-arabic` panel. The control matches 142 and recovers the last tag with either the character group or recurrent group retained in F16. The accuracy table uses standard Q8 with the same tensor override for all arms.

## Download

Use the registry alias or pass the downloaded GGUF to the standalone helper.

```sh
crispembed --nlp grc nlp-grc-v3-weighted 'Ὁ παῖς γράφει ἐπιστολήν.'
crisp-ar --language grc --model grc_v3_weighted-q8_0.gguf 'Ὁ παῖς γράφει ἐπιστολήν.'
```

The [weighted GGUF and training credits](https://huggingface.co/cstr/CrispNLP-GGUF/tree/main/greek-loss) include the published checksum. Its benchmark does not establish accuracy on patristic texts or at the 95% target.

## Reproduce

Use the [Greek training inputs and native build](../transfer/README.md#reproduction-on-a-hosted-cuda-worker). The [source recipe](../../../../tools/nlp/greek_source.py) verifies the Greek source files and records the CC0 philosophy text and CC BY 4.0 MACULA credits. The objective experiment reuses the 25,122 training rows from the expanded Greek model. The evaluation treebanks supply no training labels. In a fresh workspace run

```bash
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=1
for arm in full focused focal; do
    mkdir "$arm"
    (cd "$arm" && python ../tools/nlp/greek_budget.py "$arm")
    bash tools/nlp/eval_greek_budget.sh "$arm"
done
python tools/nlp/report_greek_budget.py loss.json --loss-study
python tools/nlp/greek_loss_spans.py
```

The first runs use seed 261226, the same vocabulary and batches, 14 validation intervals and 7,336 optimizer updates. For the repeat, pass `--seed 261227` to `greek_budget.py` for the `full` and `focused` runs in a fresh directory. Compare their Q8 files with `tools/nlp/paired_pos.py` on the same prepared Perseus input. The report scores the last update in each arm. The focused run increases the cross-entropy weights for ADV and NOUN to 1.5. The focal run multiplies each token's cross-entropy by one minus the probability assigned to its target. The two objectives were chosen after earlier benchmark error analysis. Both seeds use the same test sets.
