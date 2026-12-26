# Sentence POS results, December 2026

**The five-language release threshold remains unmet.** The compact checkpoints start from random POS weights and use the permitted training texts. Latin is the only compact checkpoint to exceed 95%. The converted checkpoints bundle a frozen third-party POS model and vectors. Their results describe local evaluation. They cannot establish that the same accuracy is achievable from the permitted training corpus alone.

| Pinned test | Previous medium Q8 | Compact Q8 | Frozen Q8 without splits | Frozen Q8 with native pipeline |
| --- | ---: | ---: | ---: | ---: |
| Arabic PADT | 67.47% | 85.58% | 85.95% | 94.63% |
| Ancient Greek Perseus | 83.12% | 85.25% | 92.00% | 92.00% |
| Hebrew IAHLT Knesset | 87.42% | 90.62% | 84.06% | 96.80% |
| Persian PerDT | 91.13% | 92.46% | 96.91% | 97.16% |
| Latin ITTB | 92.55% | 95.72% | 98.84% | 98.84% |

These scores use the [previous 16-tag surface protocol](../pos-audit/README.md), including punctuation, on 99,914 scored tokens. They count a multiword token once, using its externally governed component and masking ambiguous cases. The native splitter predicts both the expansion and the representative. Greek and Latin use identity expansion. The two POS families use the same v2 medium syntax and entity weights. All results are from the standalone hosted Linux ggml build. [Replay instructions](../../../../tools/nlp/V3.md) describe the source exclusions, sampling and inventories. The [scorecard](scorecard.json) gives denominators, raw span coverage, unseen-word counts, checkpoint hashes and precision measurements.

### Raw text and punctuation

The following check allows all 17 tags. It scores the predictions on each original sentence with the native tokenizer and requires an exact UTF-8 byte span and POS match. Coverage is the share of scorable pretokenized tokens retained after aligning the original text. The last two columns measure pretokenized POS accuracy after punctuation is excluded.

| Test | Aligned coverage | Compact span F1 | Frozen span F1 | Compact excluding punctuation | Frozen excluding punctuation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Arabic | 97.26% | 85.55% | 94.62% | 84.40% | 94.13% |
| Ancient Greek | 100% | 85.20% | 91.96% | 83.38% | 91.02% |
| Hebrew | 94.67% | 89.74% | 95.72% | 88.80% | 96.20% |
| Persian | 99.88% | 92.38% | 97.04% | 91.71% | 96.87% |
| Latin | 99.997% | 95.18% | 98.11% | 95.02% | 98.65% |

## Follow-up experiments

See [Greek and Hebrew refinements](../refinement/README.md) for additional trained files and paired comparisons against these original checkpoints.

## What changed

- Arabic gained 8.69 percentage points from the learned splitter in the frozen comparison. On 28,012 author-held-out development surfaces, the baseline splitter matched 26,028 expansions and representative indices. Adding 8,285 unvocalized training variants gave 25,873 matches. Dropping lexical and surrounding context features more frequently gave 25,991. We retained the original. These are comparisons to silver labels. The experimental Arabic material adds philosophy and theology. The compact POS training here does not cover the full Quran and hadith collections used for earlier work.
- Hebrew gained 12.74 points in the frozen comparison. The first-party Knesset data supply human training examples. The additional historical Hebrew labels are predictions. Parliamentary results do not validate Biblical or medieval usage.
- The Greek compact model gained 2.13 points. Frozen F32 and Q8 agree on the precision panel and Greek remains below threshold. Reviewed Greek labels across more authors and genres are the main missing evidence. The [earlier Greek transformer comparison](../pos-audit/README.md) also fell short.
- Latin cleared the threshold on the ITTB test, a specialized corpus. Persian cleared it only with the converted model. Agreement with teacher-tagged domain panels cannot substitute for independent annotation.

## Precision

The same 559 surface tokens per family were compared with PyTorch. F32 and F16 reproduced all 1,118 argmax decisions. Q8 changed one compact Latin decision and Q4 changed twelve decisions across the two families. Keeping the compact Latin character embedding, character LSTM and character projection at F16 restored panel agreement. It yielded 95.70% on ITTB alongside 95.72% for ordinary Q8. The difference is too small to justify a general accuracy claim. The existing F16 overrides for the Arabic and Greek arc projection and Persian label projection were retained. Splitter tensors stay F32. There is no global quantizer policy change.

## Scope

All ten Q8 files passed a native CLI smoke test. The regression checks covered v2, a synthetic v3 forced split, the 512-token boundary, wrong-language rejection and the six existing Python source checks. The workflow is manual. The [compact prerelease](https://github.com/CrispStrobe/CrispEmbed/releases/tag/crispnlp-v3-compact) contains five Q8 files and one Latin mixed file. Reference conversions remain local. The [six published files](release-full.json) passed standalone, main CLI and HTTP comparisons on Colab CPU, including language mismatch rejection. A second [registry replay](../../../../tools/nlp/check_release.py) resolved all aliases into an empty cache, repeated inference offline and compared server responses. Python, Rust and Dart loaded all six files through the native library. See [measurements](../../../../PERFORMANCE.md) for standalone startup times.

Additional validation is needed for packaged applications, other hardware backends, independent historical-domain test sets, lemma and morphology quality, and dependency and entity performance.

## Desktop integration

The compiled CrispFolio and CrispOffice commands used the five Q8 models on the same two sentences per language. Across 37 tokens, both returned the standalone token texts, POS, grammatical splits, heads and relations. CrispOffice's UTF-16 indices matched the converted native UTF-8 byte ranges. See [check_apps.py](../../../../tools/nlp/check_apps.py) for the comparison. The additional Latin mixed model is available directly in CrispEmbed.

Separate Flutter tests exercised passage selection, text entry, stale results and navigation. The Office command also analyzed an extracted DOCX paragraph. These checks cover Linux CPU and Flutter test hosts. Signed installers, mobile devices and web deployment were outside the run.
