# Adjacent POS scores

The Greek sequence decoder gains 68 correct tags on Perseus and loses 25 on PROIEL. Arabic development selects a small class bias and zero adjacent-tag weight. Keep the existing default decoders.

| Supplied-token panel | Scored tags | Released Q8 | Development-selected decoder | Change in points [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| Arabic PADT | 23,537 | 22,310 | 22,312 | +0.01 [0.00, 0.02] |
| Arabic PUD | 20,747 | 16,430 | 16,429 | −0.005 [−0.024, 0.010] |
| Greek Perseus | 20,924 | 18,309 | 18,377 | +0.32 [0.18, 0.47] |
| Greek PROIEL | 13,272 | 11,397 | 11,372 | −0.19 [−0.34, −0.04] |
| Greek screened PROIEL | 8,003 | 6,553 | 6,530 | −0.29 [−0.53, −0.05] |

The [Arabic](ar.sequence.json) and [Greek](grc.sequence.json) results preserve the original 16-tag evaluation inventory. They include per-tag scores, exact sentence and five-word overlap screens, and 10,000 paired sentence resamples. The study takes its cue from the independently developed [CrispNLP reading selector](https://github.com/CrispStrobe/CrispNLP/blob/fc310af/validation/selector/README.md). CrispNLP's complete-reading metric covers a different task.

The fit holds the shipped Q8 graph and Arabic splitter fixed. A bias-only control learns one score per tag. The sequence arm fits a centered matrix of adjacent-tag residuals with a conditional pairwise loss. Each objective uses 256 updates on the pinned permissive training rows and ignores unlabelled words or pairs. A Viterbi pass uses the residuals and the frozen emissions to select one sequence. Bias and transition strength come from the same five-value grid on the original development rows. The Arabic gain comes entirely from its bias. Native Q8 emissions reproduced the default predictions on all four panels.

## Tafsir Center cross-check

The pinned CrispFolio exports align both annotation layers on 6,236 verses and 77,432 orthographic words. The audit scores 50,889 explicit nominal or finite verb descriptions. Nominals admit ADJ, NOUN, NUM and PROPN. Finite verbs admit AUX and VERB. The projection omits built nouns, particles and entries with ambiguous descriptions. It scores coarse agreement on supplied words.

| Input | Released Q8 | Selected decoder | Scored words |
| --- | ---: | ---: | ---: |
| Pointed | 10,836 | 10,792 | 50,889 |
| Without short vowels | 34,585 | 34,575 | 50,889 |

The [Qurʾanic audit](tafsir-pos.json) reports overlap with the unmodified POS training rows and paired resampling by surah. A normalized five-word screen marks 59 verses. Earlier Arabic data includes Qurʾanic material. For practical reading on the released general checkpoint, CrispFolio offers **Predict without vowel marks** and `folio nlp ar --without-vowels`. The app retains the original byte offsets.

The aligned input credits Tafsir Center for Quranic Studies and uses its [CC BY 4.0 dataset](https://huggingface.co/datasets/tafsircenter/tafsir-mcp-data). See the [trained Tafsir variant](../arabic-tafsir/README.md) for a separate experiment with new supervision and reserved surahs.

## Reproduce

Restore the pinned Arabic and Greek soft-label rows, Arabic splitter, Q8 defaults and native evaluation tools using the [continuation setup](../../../../tools/nlp/V3.md). Fetch PADT, PUD, Perseus and PROIEL with `tools/nlp/fetch_ud.py`.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=1
python tools/nlp/sequence_pos.py ar ar.sequence.json
python tools/nlp/sequence_pos.py grc grc.sequence.json
python tools/nlp/tafsir_rows.py tafsir-input --out tafsir-aligned.jsonl
python tools/nlp/tafsir_pos_audit.py tafsir-aligned.jsonl ar.sequence.json tafsir-pos.json
```
