# Does the same POS model work on another collection?

The [Latin follow-up](../latin-editions/README.md) repeats these comparisons with four more training volumes. Its largest gain was on LLCT, where it corrected 322 decisions and introduced 130 errors.

**None of the five released taggers reached 95% on the eight additional tests.** Latin scores 96.07% on ITTB, 85.25% on Dante and 79.16% on charters. A model that tags one author's work well can still struggle with other genres and annotation conventions.

## Released GGUFs on eight additional test sets

We checked the [shipping model hashes](../../../../examples/wasm-nlp/models.json) and used the native evaluator with supplied boundaries. The [test-only manifest](../../../../tools/nlp/transfer_sources.json) pins the repositories, contributors, licences and Git blob IDs. Each link below goes to the evaluated revision. The additional corpora supplied no training examples or development labels. The reports contain aggregate measurements only.

| Test | Correct / scored | POS | Sentences removed | Screened correct / scored | Screened POS | Raw F1 |
|---|---:|---:|---:|---:|---:|---:|
| [Arabic PUD](https://github.com/UniversalDependencies/UD_Arabic-PUD/tree/c606299bc9eb8baa6c61c8dd3efc9a0fbf73aa87) | 16,430 / 20,747 | 79.19% | 11 | 16,221 / 20,485 | 79.18% | 62.23% |
| [Hebrew HTB](https://github.com/UniversalDependencies/UD_Hebrew-HTB/tree/9c6125f816a5f94e9db7f7e700197b1362e300d0) | 6,921 / 8,494 | 81.48% | 0 | 6,921 / 8,494 | 81.48% | 79.95% |
| [Persian Seraji](https://github.com/UniversalDependencies/UD_Persian-Seraji/tree/5af470685991bc4669468d6e4dcfe2e097cd7ee7) | 13,503 / 15,897 | 84.94% | 1 | 13,470 / 15,857 | 84.95% | 84.94% |
| [Ancient Greek PROIEL](https://github.com/UniversalDependencies/UD_Ancient_Greek-PROIEL/tree/67c85ccd0db2cf19106a20691e4475b8e1e88047) | 11,397 / 13,272 | 85.87% | 354 | 6,553 / 8,003 | 81.88% | 84.95% |
| [Latin LLCT](https://github.com/UniversalDependencies/UD_Latin-LLCT/tree/9c3ae5a1f9cae9cd4380cff7d98a34409f2a07d7) | 19,058 / 24,075 | 79.16% | 0 | 19,058 / 24,075 | 79.16% | 79.00% |
| [Latin UDante](https://github.com/UniversalDependencies/UD_Latin-UDante/tree/7acfe95ccff6ac8f122ba4695391ed03cfb29f89) | 11,407 / 13,380 | 85.25% | 0 | 11,407 / 13,380 | 85.25% | 85.10% |
| [Latin PROIEL](https://github.com/UniversalDependencies/UD_Latin-PROIEL/tree/56e6e8c8f6b1c6388dba17c807a9da19f6141b23) | 11,465 / 14,057 | 81.56% | 137 | 9,108 / 11,238 | 81.05% | 81.26% |
| [Latin Perseus](https://github.com/UniversalDependencies/UD_Latin-Perseus/tree/63aba6ffd132ea5c0f453cad901bbd4547e1e70a) | 9,287 / 10,733 | 86.53% | 46 | 8,776 / 10,131 | 86.63% | 86.36% |

[Full measurements](transfer.json) include sentence and label coverage, per-corpus errors and punctuation-free scores. The POS columns follow the [existing 16-tag comparison](../context/README.md). A surface made of several words gets the tag of its single component governed from outside the group or by the root. Ambiguous cases and interjections are masked. Raw F1 scores exact UTF-8 byte spans and tags on original sentence text, including interjections, before screening. All eight sets had text aligned to the supplied surfaces.

For the screened score, we removed a sentence if its normalized words occurred as a whole sentence or shared five consecutive lexical tokens with any POS training row. We used the same expanded Greek training set for all Greek comparisons. The screen folds case and compatibility variants, removes combining marks, punctuation and Arabic elongation, and skips empty tokens. It can remove stock phrases and miss differently tokenized or paraphrased passages. It cannot establish independence from the upstream teacher's training data. The Greek PROIEL result is especially sensitive to overlap. Of 1,047 sentences, 354 met a removal criterion and 78 matched complete training sentences.

## What goes wrong with names?

The [vocabulary audit](names.json) reproduced the original and additional scores on all 13 treebanks. It separates multiword tokens and checks single non-punctuation forms against the GGUF's lowercased word vocabulary. For Hebrew HTB, 2,326 of 2,688 known forms were right, compared with 1,258 of 1,908 unknown forms. The character encoder can still label a word missing from the word table.

The Arabic model can emit PROPN. On PUD it did so nine times against 1,728 gold proper nouns, with eight correct. It predicted X on 1,131 of those names and NOUN on 521. PADT has only 28 scored PROPN instances. The gap cannot be explained by a missing output class.

We tested a fixed rule that changes NOUN or X to PROPN when the same model marks the token as a person, location or organization. On PUD this fixed 839 decisions and lost 84, raising POS to 82.83%. On PADT it fixed three and lost 1,062. On Hebrew HTB it fixed five and lost 82. This exploratory rule remains in the audit. The application still presents entity and grammatical predictions separately. A useful next training set needs independent proper-name labels and a consistent convention for foreign words, organizations and titles.

## Segmentation and original byte offsets

The new C++ `Context::component_spans` call runs the v3 POS encoder on the predicted expansion. It returns separate tags only where the parts concatenate to the exact original bytes. If a split restores a letter, it returns the original surface and its predicted representative tag. Every span is half-open. The normal document, dependencies, entities, token indices and JSON remain unchanged.

```bash
printf '%s\n' 'وقال الفيلسوف إن العقل جوهر.' | build/eval-crisp-ar baseline/ar.gguf ar --component-spans
```

For the first word, this produces `0:2:CCONJ 2:8:VERB`. Use `--spans` for one decision on the written word. The [paired raw-text results](boundaries.json) show why the two modes serve different token conventions. PUD supplies separate word boundaries where PADT groups clitics. Both modes use the same released files and sentence text.

| Test | Surface boundary F1 | Component boundary F1 | Surface span + POS F1 | Component span + POS F1 |
|---|---:|---:|---:|---:|
| Arabic PUD | 80.90% | 93.39% | 62.23% | 74.27% |
| Arabic PADT | 99.97% | 83.83% | 94.75% | 79.80% |
| Hebrew HTB | 97.71% | 61.63% | 79.95% | 50.84% |
| Hebrew IAHLT Knesset | 98.95% | 65.40% | 90.82% | 60.49% |
| Persian Seraji | 100.00% | 99.48% | 84.94% | 84.49% |
| Persian PerDT | 99.89% | 98.60% | 93.04% | 91.81% |

The POS-only entry point initializes ggml CPU kernels explicitly. An early cold start bypassed the graph initialization and produced incorrect quantized predictions. We discarded those measurements. The [cold-start check](../../../../tools/nlp/check_component_spans.py) starts each mode separately, checks that pieces cover every surface without gaps, and requires identical tags wherever the boundaries stayed the same.

## What did more Greek text buy at the same update count?

The [three runs](budget.json) all used seed 261226, 524 optimizer steps per validation interval, 14 intervals and **7,336 updates**. Each comparison scores the final update. The smaller dataset cycled through shuffled batches without dropping the tail. The larger one used 14 passes. This holds optimizer steps and learning-rate schedule constant. Vocabulary, number of examples seen per work and token counts differ. These results cover one seed.

| Greek training | Development correct / 28,641 | Perseus / 20,924 | Screened PROIEL / 8,003 |
|---|---:|---:|---:|
| Original 9,488 rows | 26,862 | 17,799 (85.06%) | 6,537 (81.68%) |
| Expanded 25,122 rows | 27,030 | 18,309 (87.50%) | 6,553 (81.88%) |
| Expanded with punctuation omitted in a random quarter of batches | 27,036 | 18,284 (87.38%) | 6,479 (80.96%) |

The additional text fixed 1,091 Perseus decisions and lost 581. The change was +2.44 percentage points with a 95% sentence bootstrap interval of +1.95 to +2.91. On screened PROIEL the change was +0.20 points (−0.43 to +0.85). The punctuation experiment retained the vocabulary and batch membership, removing PUNCT-labelled training components only. It improved development by six decisions and lost 25 on Perseus and 74 on screened PROIEL. Keep the existing Greek release.

All three exports used `crispembed-quantize` Q8_0 and retained `arc.weight` in F16. Against the 143-token reference panel the capped model and punctuation variant matched every tag. The expanded run matched 142. Keeping the character group or recurrent group in F16 recovered the last panel decision. The table uses the same standard precision across all three. The new expanded Q8 has a different hash from the release, with zero changes in correctness on the two external comparisons. [Earlier precision experiments](../context/README.md#precision-check) explain why probe agreement alone is insufficient to promote a different quantization.

## Reproduction on a hosted CUDA worker

Start with the [continuation workspace](../../../../tools/nlp/V3.md), built standalone evaluation and quantization tools, the five pinned `*.soft.jsonl` files, the five primary test sets in `data`, `perseus.jsonl`, the medium Greek v2 F32 base and released Q8s in `baseline/{ar,grc,he,la,fa}.gguf`. The two inventories have distinct names. [fetch_ud.py](../../../../tools/nlp/fetch_ud.py) accepts either inventory. Training preparation sees only the primary one.

```bash
set -euo pipefail
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=1
for source in ar_pud grc_proiel he_htb fa_seraji la_llct la_proiel la_perseus la_udante; do
    python tools/nlp/fetch_ud.py "$source" data
done
python tools/nlp/transfer_pos.py transfer.json
python tools/nlp/audit_transfer.py build/eval-crisp-ar names.json
python tools/nlp/check_component_spans.py build/eval-crisp-ar
python tools/nlp/component_boundaries.py build/eval-crisp-ar boundaries.json

# Regenerate the original capped source in a fresh directory.
python tools/nlp/greek_source.py
for arm in capped full edition; do
    mkdir "$arm"
    (cd "$arm" && python ../tools/nlp/greek_budget.py "$arm")
done
bash tools/nlp/eval_greek_budget.sh capped full edition
python tools/nlp/report_greek_budget.py budget.json
```

The [budget trainer](../../../../tools/nlp/greek_budget.py) matches raw sentences to the existing permitted Greek annotations by exact split, source and words. It checks the original and expanded file digests and rejects any missing holdout. The test sources never enter training. See the [Greek credits](../refinement/grc.expand.jsonl.receipt.json) for Plato, Aristotle and MACULA SBLGNT. We ran the stages separately on a hosted T4 with some jobs overlapping. The scripts above show the serial order.
