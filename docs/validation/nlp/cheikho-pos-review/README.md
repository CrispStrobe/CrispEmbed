# Cheikho classical Arabic POS review

The frozen packet contains 27 passages and 215 word targets from four works in Cheikho's 1923 collection. Of those targets, 131 have normalized spellings absent from the labelled Tafsir training fold. Eleven passages form a model-assisted pilot. The remaining 16 are reserved for human review and produce no pilot predictions. [Review packet](packet.json)

| Section | Selected passages | Targets | Unseen targets | Pilot passages |
| --- | ---: | ---: | ---: | ---: |
| Political treatise attributed to Themistius | 8 | 64 | 40 | 3 |
| Household management treatise | 8 | 63 | 39 | 3 |
| Anecdotes by Bar Hebraeus | 8 | 64 | 40 | 3 |
| Letter attributed to Plato | 3 | 24 | 12 | 2 |
| Total | 27 | 215 | 131 | 11 |

## Pilot results

Two model-assisted reviewers independently tagged 87 of 88 pilot targets each. They agreed on 86 of their 87 shared labels. Both omitted an ambiguous use of صار. They assigned different tags to one instance of إن. The models were evaluated after the two reviews were sealed. [First review](pilot-a.json) · [Second review](pilot-b.json) · [Native scores](pilot-scores.json)

| GGUF | Original spelling | Vowels removed | Vowels removed, unseen spellings |
| --- | ---: | ---: | ---: |
| Published general Arabic | 49 / 86 | 52 / 86 | 29 / 53 |
| Published contextual Tafsir | 52 / 86 | **56 / 86** | **31 / 53** |
| Experimental classical replay | 52 / 86 | 54 / 86 | 30 / 53 |
| Experimental rare-word Tafsir continuation | 51 / 86 | 54 / 86 | 30 / 53 |

All four models recovered all 86 raw target spans in both spelling views. Exact raw span and tag agreement equalled the supplied-token counts. On the vowel-stripped contextual baseline, five of the 30 differences were ADP versus PRON for forms such as به, منها and فيه. The pilot tags the preposition in those written words. Another five differences were PRON versus DET, and six were VERB versus X or CCONJ. Human adjudication can assess how the written-word convention accounts for those differences. This exact-tag pilot uses a different reference and label scope from the six-category Qurʾanic experiment.

Native Arabic contract, classical ranking and dependency-tree checks passed on CrispEmbed `4d84959483d4963414eb81a7db5fc7dbf9cb51b3`. The two experimental checkpoints remain research artifacts.

A native component trace recovers ten of the contextual model's 30 bare-word errors under the pilot's lexical-base convention. The same projection loses 474 correct decisions on PADT with the general model. The annotation protocol benefits from separate component tags and a record of the chosen word-level representative. [Clitic audit and transfer results](../cheikho-clitic-projection/README.md)

## Source and split

The packet pins Cheikho's attributed collection, the Hindawi TXT edition as mirrored in Hallberg v1, and half-open UTF-8 byte offsets into the source file. The source colophon identifies the original text as public domain. The Hallberg release is CC BY 4.0. Main-text ranges omit the identified introductions, appended quotations and notes. Inline editorial markers are filtered where recognized. The household treatise has uncertain authorship. [Edition and licence record](https://github.com/CrispStrobe/CrispFolio/blob/23b9730076370b8290b3dc8d6918f888ab253207/docs/hq-arabic-etexts.md#hq-ar-06--three-additional-classical-editions) · [Hallberg v1](https://doi.org/10.5878/7rbh-gy93)

Selection uses normalized whole-sentence and five-word overlap checks against the Arabic replay corpus, Tafsir train and held-out surahs, both classical replay editions, PADT/PUD test strings and the Al-Ansari source passages. Each selected passage comes from a distinct physical source line within its section. Ranking uses source-position hashes and the presence of unlabelled normalized spellings. The selection phase runs without model predictions. The shorter letter contributes all three eligible source lines after screening.

## Review protocol

Read the original sentence in context and tag only entries marked `target`. Use the 0-based index in the `tokens` array. Use the lexical base for attached conjunctions, adpositions, articles and pronominal suffixes. For example, assign VERB to فقال and ADP to به. Give independently written function words their contextual tags. Distinguish finite verbs from participles and verbal nouns, demonstratives used as determiners from stand-alone pronouns, and auxiliary from lexical uses of a copula. Leave a target absent when its reading is genuinely ambiguous.

Each reviewer submits a separate JSON file with `schema: 1`, the exact `packet_sha256`, a distinct `reviewer` name, `review_kind: "human"` or `"pilot"`, and a `labels` object keyed by passage ID. Each passage value maps a canonical decimal token index such as `"4"` to one UPOS tag. Reviewers receive identical targets without native predictions or the other review. The scorer reports coverage and exact label agreement. It scores native models only on spans where the two reviewers agree. The pilot uses two model-assisted annotations. Human review and adjudication are needed for a gold benchmark.

Native scoring uses both original and vowel-stripped spellings. Stripping ordinary vowel marks, shadda, sukūn and superscript alif also remaps the byte spans. Supplied-token agreement measures the tag with the packet's word boundaries. Raw exact span and tag agreement additionally requires the native tokenizer to recover both byte offsets. Each result records its consensus count and unseen subset.

## Reproduce

Use the pinned classical replay workspace, with `tafsir-aligned.jsonl`, `ar.soft.jsonl`, PADT/PUD from `fetch_ud.py` in `data`, and the version 2.0 Al-Ansari archive. Build the native `eval-crisp-ar` target for model scoring. [Input setup](../tafsir-classical-replay/README.md#reproduce)

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp
python tools/nlp/cheikho_pos_review.py tafsir-aligned.jsonl arabic-audit.zip packet.json
python tools/nlp/arabic_classical_review_score.py packet.json review-a.json review-b.json
python tools/nlp/arabic_classical_review_score.py packet.json review-a.json review-b.json \
  --binary build/eval-crisp-ar --model published=baseline/ar.gguf > scores.json
```
