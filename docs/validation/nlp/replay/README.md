# How often does a better split give a better tag?

**The Arabic splitter improved the net score by 16 words out of 23,537.** It corrected 100 errors and introduced 84. On Hebrew, adding science books helped more on the parliamentary test than adding scholarship, even though scholarship scored better on development data. None of the first seven changes has a paired 95% interval that excludes zero. The [five defaults](../context/README.md) stay in place.

## Native results

Each row compares a development winner with the released Q8 for the same language. “Fixed” and “lost” count individual POS decisions. Raw F1 requires both the right span and the right POS tag. The last column gives the 95% interval for the change in percentage points, with 10,000 resamples of whole sentences. [Scores, per-tag errors and artifact digests](replay.json)

| Candidate | Dev correct | Test correct | POS | Raw F1 | Fixed | Lost | Interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| Arabic, refreshed splitter | 24,929 | 22,326 / 23,537 | 94.85% | 94.84% | 100 | 84 | −0.051 to +0.184 |
| Arabic, refreshed splitter and bare spellings | 24,934 | 22,326 / 23,537 | 94.85% | 94.84% | 103 | 87 | −0.053 to +0.186 |
| Arabic, refreshed splitter and POS updates | 24,943 | 22,325 / 23,537 | 94.85% | 94.83% | 139 | 124 | −0.069 to +0.200 |
| Persian, POS updates | 16,962 | 22,113 / 23,770 | 93.03% | 92.96% | 110 | 127 | −0.196 to +0.051 |
| Hebrew, POS updates | 15,816 | 1,691 / 1,844 | 91.70% | 90.61% | 8 | 10 | −0.556 to +0.329 |
| Hebrew, add science | 15,910 | 1,700 / 1,844 | 92.19% | 91.04% | 22 | 15 | −0.154 to +0.922 |
| Hebrew, add scholarship | 15,937 | 1,693 / 1,844 | 91.81% | 90.77% | 17 | 17 | −0.591 to +0.562 |

The released models score 22,310 on PADT, 22,130 on PerDT and 1,693 on IAHLT Knesset. Development denominators are 28,012, 17,552 and 18,494 respectively. These external benchmarks have been reused. The intervals describe variation across sentences, and do not account for model selection, repeated experiments or differences between historical texts and modern prose.

## Arabic segmentation

We froze the POS weights and trained two splitters on 1,101,297 permitted training surfaces. The 256 edit rules including identity covered 1,091,049 surfaces. On development data, the original, ordinary and affix-favoring dropout variants got 26,028, 26,087 and 26,096 splits and representative indices exactly right. Their POS counts were 24,928, 24,929 and 24,917. We selected ordinary dropout by POS, with ties favoring the incumbent.

The [diagnostic](split-effect.json) first obtains both native GGUF predictions. It then groups the decisions by comparing each matching Python splitter checkpoint with the annotated components and the component whose head is outside the group. Gold boundaries and heads never enter inference. Context can change a tag on a word whose own split stayed the same.

| Split and representative vs gold | Words | Fixed tags | Lost tags |
|---|---:|---:|---:|
| Became exact | 487 | 76 | 5 |
| Stopped being exact | 120 | 2 | 50 |
| Changed, still wrong | 69 | 5 | 11 |
| Unchanged, exact | 22,538 | 16 | 15 |
| Unchanged, wrong | 323 | 1 | 3 |

Of the 487 newly exact words, 403 already had the right tag. Losing just 120 previously exact splits cost 50 correct tags. A useful next test would train a decision on out-of-fold training sentences to preserve the incumbent when a proposed edit risks changing a correct tag. The best observed Arabic count is still 35 decisions short of 95%.

A separate variant added 1,388 missing unvocalized spellings by averaging matching entries in the training vocabulary. It kept existing entries and preserved hamza and madda. This changed which words were right with no net gain over the new splitter alone.

## Replaying production mistakes

Training now detects the case where the splitter recovers the same components but picks a different representative for the surface tag. On the original training rows that happened in 2,107 Arabic, 12 Persian and 709 Hebrew sentences. A sentence enters the extra pass once if the components or representative changed, or if it belongs to the permitted Hebrew Knesset training subset. The additional pass uses the actual predicted decomposition with the original surface target at the predicted position.

For each POS update we used four epochs of AdamW, accumulating losses until a batch crossed 1,024 observed labels or reached the epoch boundary. Gradients are divided by the actual observed count. The evaluated parameters average the parent and all completed epochs. Selection keeps the earliest maximum development POS, including epoch zero. We mask the four special tag IDs during decoding.

## What the Hebrew books contributed

The [CrispFolio adapter](../hebrew-classics.md) selected public-domain Project Ben-Yehuda editions. We checked the source digests, screened prior data and reserved evaluation texts, then reproduced both row files and source receipts byte for byte. The Knesset test projection was used for overlap exclusion and scoring only. The new passages have automatic Stanza 1.11 labels. They supplied no development or test rows.

| Sample | Rows | Surface tokens | Component labels | Records |
|---|---:|---:|---:|---|
| 12 volumes of Aaron Bernstein’s science work | 26,377 | 350,692 | 482,391 | [Credits](science.sources.json) · [Teacher](science.labels.json) |
| Seven works on philosophy, faith, scripture and Talmud | 17,953 | 218,205 | 302,689 | [Credits](thought.sources.json) · [Teacher](thought.labels.json) |

Seed 271229 used the same parent, development partition, optimizer settings and number of epochs for all three Hebrew runs. Compared with that retrained control, [science](benyehuda12-paired.json) fixed 21 and lost 12, and [scholarship](benyehuda7-paired.json) fixed 16 and lost 14. The samples differ in size, authors and number of optimizer steps. The test consists of 131 scored parliamentary sentences. It cannot tell us which model reads Spinoza or Talmudic commentary better. For that, the reserved historical passages still need independent annotation.

## Matched Hebrew runs

We repeated both supplements and their control with two additional seeds. Each cell below gives the number of correct tags out of the same 1,844 positions. Links compare each Q8 directly with the control for that seed. The [additional runs](repeats.json) preserve all epoch scores and native evaluations.

| Seed | Control | Science | Scholarship |
|---|---:|---:|---:|
| 271229 | 1,691 | [1,700](benyehuda12-paired.json) | [1,693](benyehuda7-paired.json) |
| 271230 | 1,693 | [1,703](benyehuda12-271230-paired.json) | [1,694](benyehuda7-271230-paired.json) |
| 271231 | 1,691 | [1,695](benyehuda12-271231-paired.json) | [1,699](benyehuda7-271231-paired.json) |

Both supplements beat their matched controls all three times. Averaged over the seeds, science gained **0.416 percentage points** (95% interval −0.128 to +0.976) and scholarship gained **0.199 points** (−0.237 to +0.642). Science corrected 11 of the same words every time and broke seven every time. Scholarship consistently corrected ten and broke seven.

The [stability check](stability.json) uses the [native predictions](../../../../tools/nlp/hebrew_stability.py) for all nine Hebrew runs. It keeps all three versions of each sentence together in each bootstrap draw. The 5,532 decisions per group cover 1,844 distinct positions. The intervals condition on these three seeds. Neither rules out a loss on a different sample. A fair comparison of the two collections also needs matched training budgets and independent genre tests.

## Reproduction on a hosted CUDA worker

Start in a fresh [v3 continuation workspace](../../../../tools/nlp/V3.md) with the pinned ggml submodule, compiled native tools and Stanza Hebrew processors. Preserve the original language files at the root, including the three `*.soft.jsonl` files, `*.split.pt`, v2 medium F32s, `ar.refined.pt`, `fa.soft.pt`, `he.soft.pt`, `he.raw` and the test projections `padt.jsonl`, `perdt.jsonl` and `iahlt-knesset.jsonl`. Keep the original CoNLL-U data in `data/` and the shipped GGUFs in `baseline/{ar,fa,he}.gguf`. Use the same input hashes as the [previous audit](../context/README.md#reproduction).

```bash
bash tools/nlp/run_replay.sh
bash tools/nlp/repeat_hebrew.sh
```

[Run the seven comparisons](../../../../tools/nlp/run_replay.sh) before [repeating Hebrew](../../../../tools/nlp/repeat_hebrew.sh). The first script writes `replay.json`, `split-effect.json`, two paired comparisons and the teacher files under `verified/` and `thought/`. The second reuses those inputs and writes `repeats.json`, four more paired comparisons and `stability.json`. Use a new directory for another run. Training on another CUDA stack can change individual decisions.

The hosted runs used a T4 and executed the stages separately, with independent jobs overlapping. The scripts show the serial order. Each selected checkpoint went through F32 export, `crispembed-quantize` Q8_0 and the `crispembed-diff-arabic` precision check. The flat splitter buffers stay F32. We retained `arc.weight` in F16 for Arabic and `labels.weight` in F16 for Persian. The native evaluations use the Q8 files with those settings. Precision-panel agreement measures fidelity to the source tagger, independent of external POS accuracy.
On all 13 candidates, Q8 reproduced the reference POS tags for every token on the corresponding probe panel (79 Arabic, 156 Persian and 45 Hebrew).
