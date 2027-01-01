# Modern Arabic homograph review from CrispFolio

The pinned CrispFolio Tatoeba pack contains 20,000 Arabic–English sentence pairs. A search for the 12 unvocalized forms in the contrastive experiment finds 284 Arabic sentences. The overlap screen removes one replay match and finds no matching sentences or five-word phrases in PADT or PUD. A further 28 candidates share an English sentence ID or a normalized Arabic passage with another selected row. [CrispFolio source inventory](https://github.com/CrispStrobe/CrispFolio/blob/210911d3a6613029ae127b33e7fdb3aa6cccc62a/docs/ARABIC-LEXICAL-SOURCES.md#credited-examples) · [Contrastive experiment](../arabic-contrast-pos/README.md)

The resulting review packet contains 187 training candidates with 191 target spans and 68 development candidates with 68 target spans. All sentences by one Arabic contributor stay together. The deterministic development selection aims at one quarter of the sentences while covering different target forms. The packet preserves original written text, target UTF-8 byte ranges, author credits and source IDs. The linked English sentence ID is available for resolving disagreements after the initial Arabic annotation. The packet contains no POS labels or model predictions. [Review packet](review.json)

Tatoeba's Arabic entries are CC BY 2.0 FR. Each linked English entry retains its own licence in the packet. Candidate selection and the contributor split change the collection, while the copied sentences retain their original wording. [Pinned source manifest](https://huggingface.co/datasets/cstr/crispfolio-sources/blob/f6386aedea224dd6841c7654f9348eeb32c6523b/sources/tatoeba-2026-12-26/manifest.json) · [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/)

The review packet SHA-256 is `760e517f6626f320ddc17d8a36318397c8fb67fb5c717d0fbebbffbb1917ed11`.

Both partitions require independent annotation before use. Reviewers should tag the marked word in its Arabic context and record uncertain or disputed cases for adjudication. Use the passage ID and the target's start and end byte positions to join each annotation back to its source. Keep the two partitions separate when fitting or tuning. PADT and PUD are read only for normalized text overlap. The tool uses none of their labels.

## Independent review in CrispFolio

Export both partitions as blank CoNLL-U templates and a target index for each one. The index lists the sentence ID, one-based local token ID, zero-based pack token number and original UTF-8 byte range. It preserves the attribution and source for each marked word. Reviewers can work in separate directories for independent passes. [CrispFolio treebank editing guide](https://github.com/CrispStrobe/CrispFolio/blob/9e9eaaed6c9b951b5872c24c7fdb0f39b4770d23/docs/DH_WORKBENCH.md#3-universal-dependencies-conll-u-treebank-editing--external-nlp-bridges)

```sh
python tools/nlp/arabic_tatoeba_conllu.py export review
folio import review/train.conllu --id=tat.ar.train --title="Arabic Tatoeba training review" --language=ar --licence=CC-BY-2.0-FR --attribution="Tatoeba contributors"
folio import review/dev.conllu --id=tat.ar.dev --title="Arabic Tatoeba review" --language=ar --licence=CC-BY-2.0-FR --attribution="Tatoeba contributors"
```

In the study pane use **Edit UD treebank**, or call `folio correct-token tat.ar.dev --token=N --pos=VERB` with the pack token number from the corresponding index. Assign only NOUN or VERB to a marked token. Leave a blank UPOS for an unresolved case.

```sh
mkdir reviewed
folio export tat.ar.dev --format=conllu --out=reviewed/dev.conllu
folio export tat.ar.train --format=conllu --out=reviewed/train.conllu
python tools/nlp/arabic_tatoeba_conllu.py collect reviewed reviewer.json --reviewer "Reviewer name"
```

The collector checks the complete sentence IDs, token order and exact written token forms before mapping the supplied tags back to the original spans. Retain the source packet and contributor credits alongside each review. Reconcile disagreements before fitting a new selector. The separate [provisional labels](../arabic-natural-pos/README.md) document a model-assisted experiment.

The Colab CLI round-trip imported and exported all 255 passages. It wrote one test correction in each pack and recovered those two marked labels at the original targets. [CrispFolio revision used in the test](https://github.com/CrispStrobe/CrispFolio/tree/b13ea808996d4708bdd629eb36b2c5160f1d2347)

## Reproduce

Restore the pinned Arabic replay at `ar.soft.jsonl`. The program verifies the source archive and uses the same normalized full-sentence and five-word screen as the earlier review. [Earlier replay source and checksums](../arabic-lexical-pos/README.md#reproduce)

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/arabic_tatoeba_review.py --out ar.tatoeba-review.json
```
