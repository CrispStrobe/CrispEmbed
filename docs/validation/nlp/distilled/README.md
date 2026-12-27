# Distilled sentence taggers

The [training and evaluation record](distillation.json) includes the development history, training input hashes, teacher identities, per-tag errors and paired comparisons. Scores below use the original 16-tag supplied-token protocol including punctuation. Raw F1 requires both the correct UTF-8 span and the correct POS tag. Differences use the strongest previously published compact Q8 for each language. Intervals use 10,000 paired sentence resamples with seed 261226.

| Candidate | Previous POS | New POS | Raw F1 | Fixed | Regressed | Change in points with 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Arabic Q8 | 85.58% | 93.97% | 93.93% | 2,218 | 244 | +8.39 [7.78, 9.03] |
| Hebrew Q8 | 91.27% | 91.81% | 90.82% | 34 | 24 | +0.54 [−0.20, 1.25] |
| Persian Q8 | 92.46% | 93.10% | 93.04% | 419 | 267 | +0.64 [0.42, 0.87] |
| Latin Q8 | 95.72% | 96.07% | 95.50% | 266 | 160 | +0.36 [0.22, 0.49] |
| Latin [mixed](la.mixed.json) | 95.72% | 96.08% | 95.50% | 269 | 162 | +0.36 [0.22, 0.50] |
| Greek Q8, rejected | 87.50% | 87.07% | 86.99% | 550 | 641 | −0.43 [−0.81, −0.07] |

## Training and controls

Each compact student starts with random POS weights and trains for 16 epochs. For each training word, the student learns its hard label. Where Stanza 1.11 agrees, the student also learns from the teacher’s distribution over tags and its activation before classification. A temporary projection aligns the hidden dimensions during training. Neither the projection nor any teacher weights or pretrained vectors ship in the GGUFs. Syntax and entity weights are unchanged. The splitter is unchanged for each language.

Arabic uses the [expanded source register](ar.sources.json). The original 12 training titles and 15 additional titles supply 391,411 tokens. The text field of the Arabic IAHLT NER training split supplies 709,886 more. The source’s named entity labels do not supply POS supervision. After [expansion](ar.soft.jsonl.receipt.json) there are 58,097 training sentences and 1,321,530 component labels. The held-out book rows stayed byte-identical. Additional text, longer training and the new objectives changed together. Separate runs would be needed to isolate their effects.

All four other languages reuse identical training rows from earlier runs. Hebrew and Persian passed the development comparison directly. The first Greek and Latin runs failed it. A six-epoch follow-up using hard labels passed development for both, then regressed on Perseus and improved on ITTB. Hebrew also received a follow-up with predicted splits. It scored 91.76% on Knesset, one fewer correct tag than the 16-epoch model. We offer the first Hebrew student as the experimental download. Its gain against the earlier component model remains uncertain. Against the original 90.62% model it gained 22 of 1,844 decisions, +1.19 points [0.39, 1.99].

Only Latin exceeds 95% here. These benchmarks have been used across multiple experiments. The intervals do not capture training variability or transfer to new authors. Knesset is parliamentary Hebrew. ITTB is specialized scholastic Latin. No scores here establish accuracy on Quranic, hadith or Biblical texts.

## Precision and use

Arabic kept the arc projection in F16 and matched 79 of 79 reference decisions. Persian kept the label projection in F16. Hebrew and Persian Q8 matched 45 of 45 and 156 of 156 reference decisions respectively. Latin Q8 matched 135 of 136. Preserving the character matrices in F16 recovered the last decision at a cost of 60,448 bytes. The Latin mixed file made one more correct prediction than Q8 on the 29,839 scored ITTB tokens.

Verify [SHA256SUMS](SHA256SUMS) before use. The [training recipe](https://github.com/CrispStrobe/CrispEmbed/blob/crispnlp-v3-distilled/tools/nlp/V3.md) describes the runtime and evaluation commands. The weights use the MIT license. Keep the credits from the [original model collection](https://huggingface.co/cstr/CrispNLP-GGUF/tree/87678f0c067aca28ae0e8730777e9a775290ea35) and the additional Arabic credits in the source register when redistributing.

## Arabic overlap check

The [additional PADT comparison](overlap.json) removed 31 sentences with fewer than five lexical tokens and 13 with any five-token sequence shared with the training data after normalization and punctuation removal. On the remaining 636 sentences the previous model got 19,621 of 22,889 decisions right. The distilled model got 21,498 right, an increase of 8.20 points [7.59, 8.83]. The check cannot exclude paraphrases or overlap in the teacher's own training history.
