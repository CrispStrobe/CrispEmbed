# Modern Arabic homograph review from CrispFolio

The pinned CrispFolio Tatoeba pack contains 20,000 Arabic–English sentence pairs. A search for the 12 unvocalized forms in the contrastive experiment finds 284 Arabic sentences. The overlap screen removes one replay match and finds no matching sentences or five-word phrases in PADT or PUD. A further 28 candidates share an English sentence ID or a normalized Arabic passage with another selected row. [CrispFolio source inventory](https://github.com/CrispStrobe/CrispFolio/blob/210911d3a6613029ae127b33e7fdb3aa6cccc62a/docs/ARABIC-LEXICAL-SOURCES.md#credited-examples) · [Contrastive experiment](../arabic-contrast-pos/README.md)

The resulting review packet contains 187 training candidates with 191 target spans and 68 development candidates with 68 target spans. All sentences by one Arabic contributor stay together. The deterministic development selection aims at one quarter of the sentences while covering different target forms. The packet preserves original written text, target UTF-8 byte ranges, author credits and source IDs. The linked English sentence ID is available for resolving disagreements after the initial Arabic annotation. The packet contains no POS labels or model predictions. [Review packet](review.json)

Tatoeba's Arabic entries are CC BY 2.0 FR. Each linked English entry retains its own licence in the packet. Candidate selection and the contributor split change the collection, while the copied sentences retain their original wording. [Pinned source manifest](https://huggingface.co/datasets/cstr/crispfolio-sources/blob/f6386aedea224dd6841c7654f9348eeb32c6523b/sources/tatoeba-2026-12-26/manifest.json) · [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/)

The review packet SHA-256 is `760e517f6626f320ddc17d8a36318397c8fb67fb5c717d0fbebbffbb1917ed11`.

Both partitions require independent annotation before use. Reviewers should tag the marked word in its Arabic context and record uncertain or disputed cases for adjudication. Use the passage ID and the target's start and end byte positions to join each annotation back to its source. Keep the two partitions separate when fitting or tuning. PADT and PUD are read only for normalized text overlap. The tool uses none of their labels.

## Reproduce

Restore the pinned Arabic replay at `ar.soft.jsonl`. The program verifies the source archive and uses the same normalized full-sentence and five-word screen as the earlier review. [Earlier replay source and checksums](../arabic-lexical-pos/README.md#reproduce)

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/arabic_tatoeba_review.py --out ar.tatoeba-review.json
```
