# Combining the Arabic local neural ranker with the current selector

The archived local neural ranker gained four correct tags on PADT and four on PUD when compared with released Q8. This comparison checks for additional gains over the stronger selector that combines splitter and lexical evidence. It restores the archived two-seed ranker and reuses the native CAMeL Morph proofing database without training new weights. [Earlier local ranker](../arabic-context-rank/README.md) · [Grammatical cue comparison](../arabic-grammar-pos/README.md)

The comparison checks identical native spans and released labels in the two inference paths. The ranker can supply one of the two released alternatives on a decision the preceding selector has kept. It preserves X, PROPN, PUNCT and SYM. It considers the original neural margin grid and zero to two other native votes. A gate needs at least one development improvement and no negative fold across the two Hindawi works, modern replay and provisional Tatoeba review. The previous ranker was already selected on the two Hindawi works. PADT, PUD and the independent passage audits enter after sealing.

The selected residual-adjusted margin is 2.0 with zero required votes. It corrects eight tags and breaks three across the four development samples. The native Arabic morphology contract passed on Colab CPU.

| Held-out treebank | Supplied-token POS, complete | Supplied-token POS, overlap screened | Exact span and POS F1 |
| --- | ---: | ---: | ---: |
| PADT | 22,348 / 23,537 | 21,873 / 23,046 | 94.91% |
| PUD | 16,448 / 20,747 | 16,238 / 20,485 | 62.29% |

Both supplied-token and raw scores tie the preceding selector. The ranker fixes one PUD tag and breaks another. It gains or loses zero correct tags on PADT and the three independent passage checks. [Sealed fit](fit.json) · [Paired scores](scores.json)

## Reproduce

Restore the pinned Arabic Q8, replay and ChainBank files from the earlier stages. Run the existing Arabic morphology contract and use the exact restored `ar.context-local.json` and `ar.context-rank-fit.json` from the local neural experiment to check the ranker and proofing database. The preceding grammar fit and scores are `ar.grammar-pos-fit.json` and `ar.grammar-pos-scores.json` in the working directory. [Earlier morphology build and weights](../arabic-context-rank/README.md#reproduce) · [Grammar receipts](../arabic-grammar-pos/README.md)

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
grammar=$(sha256sum ar.grammar-pos-fit.json | cut -d ' ' -f 1)
python tools/nlp/arabic_local_compose.py --grammar-seal "$grammar"
seal=$(sha256sum ar.local-compose-fit.json | cut -d ' ' -f 1)
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/arabic_local_compose.py --grammar-seal "$grammar" --evaluate-seal "$seal" --audit-archive arabic-audit.zip
```
