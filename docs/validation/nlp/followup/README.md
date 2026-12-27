# Continued Arabic POS training

The Arabic Q8 file `ar_v3_continued-q8_0.gguf` improved on the [distilled release](https://huggingface.co/cstr/CrispNLP-GGUF/tree/934d40a24a42e39d5a577bf756dae58f9e01f211/distilled) by 193 correct decisions on PADT. Verify [SHA256SUMS](SHA256SUMS) before loading. The other two runs below are comparisons only.

| Q8 trial | Supplied-token POS | Raw span and POS F1 | Change in points [95% interval] | Fixed / broken |
| --- | ---: | ---: | ---: | ---: |
| Arabic continued, PADT | 94.79% | 94.75% | +0.82 [0.64, 1.00] | 296 / 103 |
| Arabic hard-label control, PADT | 93.80% | 93.77% | −0.17 [−0.33, −0.01] | 172 / 212 |
| Persian continued, PerDT | 93.19% | 93.12% | +0.09 [−0.06, 0.24] | 185 / 164 |

Each comparison uses the corresponding distilled Q8 baseline, 23,537 scored Arabic tokens or 23,770 Persian tokens and 10,000 paired sentence bootstrap draws. Supplied boundaries use the original 16-tag protocol including punctuation. Raw F1 requires exact aligned spans and tags. [Aggregate results](followup.json) include per-tag errors, development scores, data hashes and numerical comparisons. Keep the existing Persian model because the interval includes zero.

## What changed

We continued training for six epochs on the same permitted component labels and replayed training examples where the production splitter changed the segmentation. Epoch five reached 24,928 of 28,012 on Arabic development, up from 24,832. The matched 16-epoch Arabic control started from scratch on the same rows as the original distilled student with identical seed and optimizer schedule. It retained hard targets, including predicted labels, and omitted the teacher distribution and feature objectives. This comparison does not isolate the effect of replay from additional training.

The [training recipe](https://github.com/CrispStrobe/CrispEmbed/blob/feature/crisp-arabic/tools/nlp/V3.md#continued-arabic-and-persian-training) includes the ggml export and paired evaluation. Arabic keeps `arc.weight` in F16 and matches the reference on 79 of 79 panel tokens after Q8_0 quantization. Persian keeps `labels.weight` in F16 and matches 156 of 156.

## Overlap and limitations

The [overlap check](overlap.json) removed 31 short sentences and 13 with a normalized five-word match in training. In the remaining 636 sentences the Arabic candidate got 21,686 of 22,889 right, up from 21,498. The gain was +0.82 points [0.64, 1.00]. This check cannot exclude paraphrases or overlap in upstream teacher training.

These benchmarks have been reused. Intervals describe sentence sampling within a benchmark. They do not measure variation between training runs. Both languages remain below 95%. PADT does not validate readings of Quran, hadith, theology or philosophy. Syntax and entity heads are unchanged. Only the POS task was evaluated here.

The weights are MIT licensed. Retain the [original credits](https://huggingface.co/cstr/CrispNLP-GGUF/tree/87678f0c067aca28ae0e8730777e9a775290ea35) and [additional Arabic source credits](https://huggingface.co/cstr/CrispNLP-GGUF/blob/934d40a24a42e39d5a577bf756dae58f9e01f211/distilled/ar.sources.json). No new corpus was added for this comparison.

## Projected surface targets

The [next experiment](surface.json) used only labels projected through the inference splitter, dropout 0.22 and label smoothing 0.025. Run `python tools/nlp/projected_pos.py` in the continuation workspace. Use the resulting `ar.projected.pt` as the compact checkpoint in the same export and scoring steps, with the published continued Q8 file as the comparison. The script checks training and splitter digests and keeps epoch zero eligible.

Epoch four gained 62 development decisions. Q8 with the arc projection in F16 matched 79 of 79 panel tokens. PADT rose to 22,313 of 23,537 (94.80%). Raw span and POS F1 reached 94.79%. The trial fixed 86 predictions and broke 83. The paired change of +0.013 points [−0.098, +0.122] does not justify replacing the published default.
