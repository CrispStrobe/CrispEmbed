# Arabic proper-name candidates from entity supervision

The [earlier Arabic POS selector](../arabic-pos-evidence/README.md) could reach 86.34% at best on PUD with its available tags. This experiment adds `PROPN` as a candidate for selected Arabic words. It measures how many reference tags that adds beyond the released tagger's top three and beyond the earlier multi-model proposal set. A separate override probe measures what would happen if the extra candidate became the surface tag.

## Held-out results

| POS panel | Scored tags | Released Q8 correct | Correct with learned name override | Correct candidates added beyond top three |
| --- | ---: | ---: | ---: | ---: |
| PUD | 20,747 | 16,430 | 17,345 | 955 |
| PADT | 23,537 | 22,310 | 21,113 | 3 |
| Reviewed IAHLT, overlap screened | 2,529 | 1,673 | 1,696 | 32 |
| Al-Ansari classical, shared spans | 3,380 | 2,478 | 2,541 | 86 |
| Al-Ansari modern, shared spans | 4,006 | 3,284 | 3,273 | 28 |

On PUD the learned gate adds 955 correct `PROPN` tags to the earlier multi-model proposal set. Its perfect-selection ceiling rises from 17,912 to 18,867 tags, or 90.94%. That leaves at least 843 additional candidate matches to reach 95%. Treating every accepted proposal as the surface tag improves PUD by 4.41 percentage points, with a paired 95% interval of +4.01 to +4.83 points. The same experiment drops PADT by 5.09 points. The PUD reference has 1,728 `PROPN` tags on these surfaces, while PADT has 28. The name model stays in experimental evaluation tooling. [Sealed fit](fit.json) · [Paired evaluation and candidate coverage](scores.json)

The manually reviewed IAHLT test has 238 annotation copies and yields 141 usable sentences from five documents. It has 2,980 supported, agreed labels before overlap screening. The screen removes seven sentences. The learned gate gains 23 tags on the retained words. Its five-document paired interval spans zero. On the separate NER test, the learned candidate gate has 75.67% precision and 93.92% recall for person and place membership among the eligible POS decisions.

The contract, dependency-tree and classical-ranking checks passed on Colab CPU. The evaluator was compiled from CrispEmbed `433981b2daa9bd1a7e0297086d94629fc5c27d3e` plus the diagnostic change, with ggml `1954f130d2ba20a40cd026b321edb61603b67906`. The fit and scores have SHA-256 `7aab9de8222a98d035c87b7c4ce84782086734e1dc54428d3b4dfb3d175b344c` and `590417eae8a4a1f89989444b4c735a39afbdb264cd485c5d3f74880b00aa6e43`.

## Sources and splits

The [cleaned Arabic IAHLT NER release](https://huggingface.co/datasets/HebArabNlpProject/arabic-iahlt-NER/tree/f3b43f40dcef6ea30c46aee455ede12f8333601a) supplies CC BY 4.0 entity annotations. The name model uses its official training split. Validation selects thresholds and the official test measures entity transfer. Document IDs and shared normalized sentences or five-word fragments are screened across splits. The upstream entity labels identify people and places. They do not give word-level UPOS.

The [separate IAHLT Arabic POS release](https://github.com/IAHLT/Arabic-Morphology-IAHLT/tree/2ce98cc1671ceac70e6db0af37068f3ca393e64c) supplies an evaluation-only test of Stanza annotations reviewed and corrected by annotators. It uses CC BY-NC-SA 4.0. All five AlArab test articles were reserved by article URL or document ID before deriving train and validation entity rows. Repeated annotations of a sentence were grouped by document, paragraph and sentence ID. The source supplies POS without dependency heads. Standalone words use their scored surface tags and fused multiword groups are masked. Where multiple annotation copies share the same boundaries, they must agree on each scored UPOS label. Sentence groups with inconsistent boundaries were skipped. The paired scorer fields named for sentences count and resample articles on this panel. The fit reads no POS annotation from this release.

PADT, PUD and Al-Ansari likewise supply evaluation labels only. The report includes full supplied-token and overlap-screened PADT and PUD scores. Al-Ansari uses exact shared raw byte spans and combines CCONJ and SCONJ into CONJ. The independent panel screen covers the original POS replay rows and the entity train and validation texts. This measures known textual overlap. The published tagger's upstream annotations may have earlier exposure to the same sources.

Wikidata's CC0 Arabic labels and GeoNames' CC BY 4.0 Arabic alternate names can supply additional spelling candidates. A future snapshot can pin Wikidata revisions and join GeoNames alternate names to populated places or administrative areas. Neither source supplies contextual POS labels. [Wikidata data access](https://www.wikidata.org/wiki/Wikidata:Data_access) · [GeoNames data and terms](https://download.geonames.org/export/dump/readme.txt)

## Fit

A fully contained IAHLT token with a PER, GPE or LOC annotation is a positive name example. Partial or unresolved overlapping spans are masked. Other entity and non-entity tokens are negative for this proxy task. The Arabic word must have a released POS of X, NOUN or ADJ to enter the name selector. Candidate words inherit their original spelling and span. The 42,000-token fit sample supplies 2,697 eligible positive examples and 21,143 eligible negative examples. The word counts use 6,739 permitted training documents.

The evaluator reads the released native POS logits and the entity-head margins for PER, LOC and ORG. The control subtracts the larger of zero and the ORG margin from the larger PER or LOC margin. The fitted logistic model also sees the native PROPN score and rank, the released class, a definite-article flag, normalized word length and counts of positive and negative entity evidence in distinct training documents. Each fit token's name counts exclude its own document. Sentences are selected by stable hashes under fixed token budgets. The word-level counts are regenerated from the pinned permitted source. No newly trained tensors are inserted in the release GGUF.

The candidate and override thresholds maximize the number of detected positive tokens at minimum validation precisions of 75% and 90%, respectively, with at least 30 predictions. The same test procedure measures the margin control and learned model. The calibration applies to the entity proxy task. Exact POS precision and accuracy are measured independently.

## Reproduce

Retain the pinned `ar.soft.jsonl` used for the previous selector and the [released Q8](../../../../examples/wasm-nlp/models.json) as `baseline/ar.gguf`. Keep the original [Al-Ansari archive](https://zenodo.org/records/25401656/files/arabic-seg-pos-lemma-eval-corpus-v2.0.zip) as `arabic-audit.zip`. Fit and evaluation verify the source hashes.

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m pip install gguf==0.17.1 scipy
cmake -S tools/arabic_nlp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target eval-crisp-ar test-crisp-ar test-crisp-tree test-classical
ctest --test-dir build --output-on-failure -R 'crisp-ar-(contract|tree|classical)$'
python tools/nlp/arabic_name_candidates.py
seal=$(sha256sum ar.name-candidates-fit.json | cut -d ' ' -f 1)
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/arabic_name_candidates.py --evaluate-seal "$seal" --audit-archive arabic-audit.zip
```
