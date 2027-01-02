# Arabic proper-name guards for adjacent words

The [MASSIVE fit](../arabic-massive-names/README.md) supplies extra correct proper-name candidates on PUD. Its singleton override loses written tags in calibration. This comparison checks whether the released model's adjacent proper-name decisions can qualify a narrower override.

The trial reuses the sealed MASSIVE-enhanced scorer with its native POS logits, entity margins and IAHLT spelling features. All three profiles start from an eligible written tag of X, NOUN or ADJ and propose PROPN. The singleton profile uses the original MASSIVE spelling support. The adjacency profile requires an immediate, already decoded PROPN in the same sentence. Both words must favor the same person or place entity class over both the O and ORG scores. The phrase profile adds an exact typed name of two to four words that contains both positions.

The phrase index takes complete spans from the permissive IAHLT entity training split and the pinned MASSIVE person, place and artist slots. It removes vowel marks and tatweel, keeps base letters, and excludes punctuation and mixed-script spans. The IAHLT loader excludes the five reserved articles from the manually reviewed morphology benchmark. [IAHLT source and reserve](../arabic-name-candidates/README.md#sources-and-splits) · [MASSIVE source and terms](../arabic-massive-names/README.md)

A qualifying threshold needs at least 12 proposals at 90% minimum entity precision on the IAHLT validation panel. It also needs positive total written POS gain and nonnegative net change on both Hindawi folds and the modern replay fold. The modern replay uses teacher labels. A profile abstains if every threshold fails. The fit seals the thresholds before opening PADT, PUD and reviewed IAHLT morphology. The fixed candidate-threshold diagnostic counts repairs and new errors separately from the guarded output.

For raw input, evaluate literal component spans and POS together. An accepted proper-name override changes the written and representative component POS together. It preserves the clitic cuts and all other component tags. Full treebanks and overlap-screened comparisons use the same denominators and screening as in the MASSIVE experiment.

## Results

The source index contains 9,516 typed phrases. At the lowest candidate threshold the adjacent rule makes seven proposals on IAHLT validation, below the required 12. The attested-phrase rule makes zero there. Across 26,956 written calibration words the adjacent and phrase rules each expose only two candidates, both in modern replay. All three profiles abstain. [Sealed calibration](fit.json)

| Candidate-threshold diagnostic | PADT repairs | PADT new errors | PUD repairs | PUD new errors |
| --- | ---: | ---: | ---: | ---: |
| Singleton spelling | 3 | 193 | 44 | 12 |
| Adjacent native name | 0 | 6 | 0 | 0 |
| Adjacent native name and attested phrase | 0 | 0 | 0 | 0 |

The diagnostic applies proposed changes for measurement. The guarded runs tie the released 22,310 PADT and 16,430 PUD written tags. Literal span and POS F1 also ties at 92.80% and 74.27%. On the 2,529 overlap-screened words from reviewed IAHLT morphology, the singleton diagnostic fixes two tags. Both adjacency profiles expose zero there. The adjacency requirement misses the PUD name contexts where the earlier candidate fit adds useful alternatives. [Full, screened and independent scores](scores.json)

Kaggle CPU passed the Arabic contract, classical and dependency tree tests. A small mask fixture also verified type agreement, punctuation exclusion and sentence boundaries. The native evaluator was built from CrispEmbed `08a5bf2d41664a0e26011eaa4ff0c1a7dbe673d6` with the activation diagnostic from PR #472 and ggml `1954f130d2ba20a40cd026b321edb61603b67906`.

## Blind name-focused news review

The same phrase index selects additional contexts from the pinned Global Voices archive. The sampler excludes articles and contributors from the first review packet and screens whole sentences and five-word sequences against that packet, the permissive replay, PADT and PUD. It keeps the original contributor partition and prevents matched name spellings from crossing partitions. Each output preserves the credited source, original text and UTF-8 token ranges. The review templates have blank POS fields and disclose no candidate tags.

The name-focused sample has 96 passages from 80 normalized bylines and 2,296 written tokens. All 96 match an attested phrase, compared with 10 of 128 in the first packet. It contains 64 training, 16 development and 16 test passages. The matched-name split gives 48 distinct phrases in training, 18 in development and 17 in test. These are selection counts. Source review and human POS and clitic annotation are pending. [Sampling and export receipt](press-review-receipt.json)

Use the existing CrispFolio review workflow for written POS and the paired JSON for literal components. The packet can help measure the use of PROPN, NOUN and X in news names, including multiword names with ordinary nouns. [CrispFolio review instructions](../arabic-joint-review/README.md#written-pos-review-in-crispfolio)

## Reproduce

Restore the source files, exact released GGUF and Arabic evaluation build from the [MASSIVE comparison](../arabic-massive-names/README.md#reproduce). The phrase guard reads its checked-in sealed fit and uses the same Arabic replay and IAHLT train and validation files. Stage PADT, PUD and the reviewed IAHLT morphology test for held-out evaluation.

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python tools/nlp/arabic_name_phrase_guard.py
seal=$(sha256sum ar.name-phrase-fit.json | cut -d ' ' -f 1)
python tools/nlp/arabic_name_phrase_guard.py --evaluate-seal "$seal"
```

For the name-focused packet, also restore the [pinned Arabic news archive](https://nlp.ilsp.gr/pgv/archives/ara.zip) as `ara.zip` and the [first review packet](../arabic-joint-review/README.md#independent-modern-review) as `arabic-press-review.json`. Both files are checked against the original receipts.

```sh
python tools/nlp/arabic_press_name_review.py ara.zip ar.soft.jsonl data arabic-press-review.json arabic-press-name-review.json
for part in train dev test; do
    python tools/nlp/arabic_press_conllu.py export arabic-press-name-review.json "review/$part" --split "$part"
done
```
