# Hebrew government morphology for POS

The Israel National Digital Agency and the Academy of the Hebrew Language publish a morphologically annotated modern Hebrew corpus. Version 7 contains about 350,000 words and includes literal and rewritten multiword analyses with Universal POS, lemmas and morphological features. The document inventory identifies government writing, including Bank of Israel economic communications, agricultural guidance and public-service material. [Catalogue](https://data.gov.il/datasets/cio/corpus) · [Resource pins](sources.json)

The catalogue lists Other (Open). The portal’s dataset license permits redistribution, adaptation and commercial use with attribution and excludes third-party rights. The projection selects four identifiable first-party source groups. The Knesset entries are outside this source selection. [Portal terms](https://data.gov.il/he/terms-of-use)

For a multiword token the converter assigns written-word POS only if one component carries a lexical tag from the selected classes. Multiword tokens without a unique lexical representative are left unlabelled. Literal split supervision requires the component spellings to concatenate to the original token. The result uses the historical Hebrew experiment’s written-word record format and carries no dependency annotations.

The first 3,000 datastore rows yield 29 complete sentences from seven Bank of Israel documents. The pilot has 1,286 written words, 1,226 projected POS targets and 540 literal splits with a representative tag. The complete snapshot has 643,505 datastore rows. After the first-party and structure filters, the projection retains 3,029 sentences from 667 documents, including 94,011 written-word POS targets and 37,024 labelled literal splits. [Pilot receipt](pilot.json) · [Full snapshot receipt](snapshot.json)

## Reproduce the pilot

The catalogue’s datastore API serves text and metadata independently. Fetch rows in ascending datastore order. Pass consecutive pages in the same order when extending the snapshot. The converter records input hashes and excludes the final incomplete sentence from a partial snapshot.

```sh
api=https://data.gov.il/api/3/action/datastore_search
curl -fsSG "$api" \
  --data 'resource_id=3b7b5db5-4198-4499-9a6c-568f9b3d154e' \
  --data 'limit=2000' -o metadata.json
curl -fsSG "$api" \
  --data 'resource_id=10a77ebc-5992-4a5d-b65c-e3a6932d9a0f' \
  --data 'limit=3000' --data 'records_format=csv' \
  --data-urlencode 'sort=_id asc' -o annotations.json
python tools/nlp/hebrew_government_source.py metadata.json he.government-pilot.jsonl annotations.json
```

For the full snapshot, fetch consecutive 20,000-row pages through offset 640,000 using the same sort, then pass the page files in order to the converter. The full receipt pins each page hash and the resulting JSONL digest.

## POS comparison with frozen encoders

The fit holds out complete documents within each publisher group. It screens exact and four-word overlap with the released model’s training inputs, its modern controls and the annotated PostRab text. The development and test folds are also screened against each other and kept out of the training fold. Both arms freeze the character and context encoders and start from the published Hebrew POS projection. The control draws both training streams from Knesset. The government arm replaces the second stream with government POS and literal-component targets.

Government development selects the epoch subject to a half-point Knesset development guard. Native Q8 evaluation uses the reserved government documents, the Knesset test set and two historical Hebrew panels. The export keeps the original syntax projections and splitter parameters in F32.

After overlap screening, government replay uses 39,750 written-word tags across 1,422 sentences from 412 documents. Government development keeps 73 documents and the held-out government panel keeps 81.

| Evaluation panel | Scored words | Published Hebrew | Matched control | Government replay |
| --- | ---: | ---: | ---: | ---: |
| Held-out government documents | 12,137 | 9,408 | 9,475 | 9,851 |
| Knesset test | 1,848 | 1,693 | 1,693 | 1,677 |
| Rashi and Maharil | 1,223 | 952 | 941 | 924 |
| PostRab miscellaneous | 1,121 | 834 | 826 | 828 |

Government replay adds 443 correct tags over the published model on the government panel, from 77.52% to 81.17%. The paired 95% sentence-bootstrap interval is +3.07 to +4.22 percentage points. Against the matched control it adds 376 correct tags (+3.10 points, interval +2.57 to +3.63). It loses 16 Knesset tags and 28 Rashi and Maharil tags relative to the published model. Across the two continuation exports, only the POS projection weights and bias change. The production alias stays on the published Hebrew checkpoint.

The gain on government documents includes 472 more correct nouns and 150 more correct punctuation tags, alongside 97 fewer correct verbs and 43 fewer correct adjectives. The government test has 6,438 nouns among its 12,137 scored words. Per-class results make this trade-off visible.

Both Q8 exports match all 45 reference decisions in `crispembed-diff`. On the four evaluation panels, native Q8 agrees with F32 on 32,597 of 32,658 scored decisions across the two fits. [Document split, fit history, per-class results and precision comparisons](validation.json)

After preparing the historical specialist inputs and the full `he.government.jsonl` snapshot, run the fit and evaluation from the same directory.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/hebrew_government_fit.py
bash tools/nlp/eval_hebrew_government.sh
```

## Balancing the POS classes

The class-weighted fit compares two output layers with the same frozen encoder features, data order and Knesset replay. The matched arm uses the original government loss weights. The balanced arm scales each government label by the inverse square root of its weighted training frequency, normalizes the mean multiplier to one and clips each multiplier to the interval 0.55–2.50. The weighting uses training labels.

Both arms select an epoch by macro F1 on government development labels with at least 30 examples. Written-word accuracy breaks ties, and the original half-point Knesset development guard still applies. The earlier government head selected by written-word accuracy is a separate reference.

A fresh evaluation uses the Agricultural Extension Service, agricultural investment and financing, and plant protection and inspection. These source groups and their documents are outside all original government folds. The screen removes exact and shared four-word sequences against every original government document, the earlier Hebrew controls and the annotated PostRab text. The earlier government test is a comparison panel because it helped motivate this fit. [Source selections](sources.json)

The fresh panel retains 393 passages from 224 documents and has 12,603 scored words. Native Q8 results use the same reference positions for every fit.

| Model | Correct tags | POS accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Published Hebrew | 9,540 | 75.70% | 62.19% |
| Earlier government fit | 9,974 | 79.14% | 65.07% |
| Matched unweighted fit | 9,974 | 79.14% | 65.07% |
| Class-weighted fit | 9,832 | 78.01% | 65.16% |

The earlier government gain transfers to these source groups with +3.44 percentage points over the published model and a paired 95% sentence-bootstrap interval of +2.97 to +3.91. Class weighting adds 61 correct adjectives and loses one verb and 243 nouns relative to the matched fit. It gains 0.09 points of macro F1 and loses 1.13 points of word accuracy, with a paired interval of −1.47 to −0.76 for the accuracy change. Knesset ties the unweighted fit. The published general checkpoint stays in use.

Both Q8 exports match all 45 reference decisions in `crispembed-diff`. Across both fits and five panels, Q8 agrees with F32 on 57,740 of 57,864 scored positions. The 43 tensors outside the POS projection have identical types, shapes and bytes. [Source coverage, both fits, per-class results and precision comparisons](balance-validation.json)

On the fresh panel, the unweighted model ranks the reference POS among its first two candidates on 11,675 of 12,603 words (92.64%) and among its first three on 12,127 (96.22%). These counts bound the accuracy of a reranker restricted to those candidates. Inference still picks the first tag, which scores 79.14%.

```sh
python tools/nlp/hebrew_government_source.py --reservation \
  metadata.json he.government-fresh.jsonl annotations-*.json
python tools/nlp/hebrew_government_balance.py --device cuda
bash tools/nlp/eval_hebrew_government_balance.sh
python tools/nlp/hebrew_government_rank_audit.py
```

Use the full original snapshot, prior historical specialist inputs and the same hosted build targets. Keep the earlier government Q8 artifact at `government-head-government/he-q8.gguf` with the digest in [its evaluation report](validation.json).

## Reranking the top three POS tags

Two rerankers use the frozen government Q8 encoder. The first uses spelling,
prefixes and suffixes. The second adds neighboring word forms and native
predicted tags. Estimate the spelling and context counts from five document
folds, withholding each training document’s fold from its own features.
Fit the ranker on 38,446 training words whose gold tag occurs among the three
candidates. Select regularization on the original government development
split. There, the native Q8 model gets 6,616 of 8,113 tags right, the spelling
arm gets 7,329 and the context arm gets 7,403. [Protocol](reranker-protocol.md)

The new evaluation reserves agriculture research and strategy, forestry,
agricultural planning, the open statute book, and the transport and
environment ministries’ websites. It retains 1,819 sentences across 107
documents after screening against both earlier government selections and
the modern and historical controls. [Pre-inference receipt](reranker-seal.json)

| Evaluation panel | Scored words | Published Hebrew | Government Q8 | Spelling | Spelling and context |
| --- | ---: | ---: | ---: | ---: | ---: |
| New government audit | 44,066 | 78.47% | 80.95% | 86.95% | 88.00% |
| Earlier government reservation | 12,603 | 75.70% | 79.14% | 86.69% | 87.68% |
| Original government test | 12,137 | 77.52% | 81.17% | 90.51% | 91.58% |
| Knesset test | 1,848 | 91.61% | 90.75% | 81.98% | 83.12% |
| Rashi and Maharil | 1,223 | 77.84% | 75.55% | 67.29% | 69.66% |

Spelling and context adds 3,105 correct tags on the new audit relative to
the government Q8, a gain of 7.05 percentage points with a paired 95%
sentence-bootstrap interval of +6.73 to +7.37. The gains include 1,712
nouns, 380 adjectives and 344 verbs. The context arm corrects 3,986 tags
and introduces 881 errors. It loses 157 correct tags on Knesset and 100
on Rashi and Maharil compared with the published general model. The same
government-trained evidence loses 72 correct pronouns on Knesset and 57
on Rashi and Maharil compared with the frozen government model.

The new audit still needs 3,086 net additional correct tags to reach 95%.
The best three tags contain the reference on 42,432 words (96.29%). On
Rashi and Maharil they contain the reference on 1,126 of 1,223 words
(92.07%). A top-three reranker cannot reach 95% on that historical panel
with these scores. The rerankers run in the Python evaluation alongside
the native scorer. The release continues to use the published Hebrew Q8
model. [Scores, coefficients, coverage and paired comparisons](reranker-validation.json)

### Reproduce the reranking comparison

Use the full government snapshot, the earlier historical specialist inputs
and the two pinned Q8 checkpoints. Run on a hosted Linux CPU worker. The
measurement used Python 3.13.18, PyTorch 2.14.1+cpu, NumPy 2.4.6 and GGUF
0.17.1. The native evaluation binary was built at CrispEmbed revision
`1701155eb63567b21febe81e15fab821ebaad112` with ggml revision
`1954f130d2ba20a40cd026b321edb61603b67906`. The ranker and source
selection were fixed in `84d991f68c510a92f3da73e9882269a2539a631f`.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cmake -S tools/arabic_nlp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target eval-crisp-ar
python tools/nlp/hebrew_government_source.py --reservation \
  acad-full-meta.json he.government-fresh.jsonl annotations-*.json
python tools/nlp/hebrew_government_source.py --reranker-audit \
  acad-full-meta.json he.government-reranker.jsonl annotations-*.json
python tools/nlp/hebrew_government_rerank.py --seal
python tools/nlp/hebrew_government_rerank.py
```

The snapshot metadata file is named `acad-full-meta.json` in the fit
recipe. The published Q8 checkpoint is `modern.gguf`. Keep the government
Q8 checkpoint at `government-head-government/he-q8.gguf`. The two model
digests and the three projected input digests are recorded in the comparison.

## Contextual encoder continuation

Both continuations start from the published general POS weights and use the
same mixed replay. The matched control updates the classifier. The context
arm also updates the upper sentence layer, its gates and the POS hidden
layer. Inputs use the published splitter. The government, Knesset and
historical training streams supply 39,565, 16,529 and 1,517 scored surface
targets respectively, plus aligned component labels. Both fits select
epoch six under the development guards. [Training protocol](context-protocol.md)

The new audit keeps 370 passages and 12,989 labelled words from 18 documents.
It covers agriculture offices, environmental policy, a science ministry
booklet, a statute and a culture ministry notice. The new audit and both
government comparison panels have zero exact or four-word matches with
the actual three training streams after screening. [Audit seal](context-seal.json)

| Evaluation panel | Scored words | Published Hebrew | Earlier government Q8 | Matched classifier | Context continuation |
| --- | ---: | ---: | ---: | ---: | ---: |
| New government audit | 12,989 | 77.10% | 80.35% | 81.55% | 82.53% |
| Earlier 107-document audit | 44,066 | 78.47% | 80.95% | 81.51% | 82.41% |
| Original government test | 12,137 | 77.52% | 81.17% | 82.20% | 83.83% |
| Knesset test | 1,848 | 91.61% | 90.75% | 90.10% | 90.75% |
| Rashi and Maharil | 1,223 | 77.84% | 75.55% | 76.53% | 77.02% |
| PostRab miscellaneous | 1,121 | 74.40% | 73.86% | 75.02% | 76.54% |

On the new audit, contextual continuation gains 127 correct tags over the
matched classifier, or 0.98 points with a paired 95% sentence-bootstrap
interval of +0.66 to +1.28. It gains 283 tags over the earlier government
checkpoint, including 331 additional correct nouns and 52 fewer correct
adjectives. The new audit still needs 1,620 additional correct tags to reach
95%. The context arm adds 24 correct tags over the published model on
PostRab miscellaneous and loses 16 on Knesset and ten on Rashi and Maharil.
The published general checkpoint stays in use.
[Per-tag scores, fit histories and precision receipts](context-validation.json)

All 45 reference POS choices match in each native F32 and Q8 export.
`crispembed-diff` records per-sentence score drift. On all six panels,
F32 and Q8 differ on 104 of 73,384
scored tags for the classifier fit and 99 of 73,384 for the context fit.
Keep `mixer.weight`, `arc.weight` and `labels.weight` in F32. All tensors
outside the POS model compare byte for byte with the earlier government Q8.
The context continuation changes 12 POS tensors, including the classifier
and both directions of the upper BiLSTM.

### Reproduce the contextual continuation

Use the full government snapshot, the earlier historical specialist inputs
and the two pinned Q8 checkpoints. Recover the distilled training weights
as `he.soft.pt` and their splitter as `he.split.pt`. The F32 syntax input
is `he_v2_md-f32.gguf`. The receipt pins the native and ggml revisions.
The fit used PyTorch 2.14.1+cu130 on a Colab Tesla T4.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cmake -S tools/arabic_nlp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target eval-crisp-ar crispembed-quantize crispembed-diff-arabic
```

Project the two earlier reservations as described above and rebuild
`he.government-reranker-test.jsonl` with `hebrew_government_rerank.py --seal`.
Then project and seal the fresh reservation.

```sh
python tools/nlp/hebrew_government_source.py --context-audit \
  acad-full-meta.json he.government-context.jsonl annotations-*.json
python tools/nlp/hebrew_government_context.py seal
python tools/nlp/hebrew_government_context.py train
for folder in government-context-head government-context-context; do
  python tools/nlp/export_v3.py he he_v2_md-f32.gguf "$folder/he-f32.gguf" \
    --compact "$folder/final.pt" --split he.split.pt
  build/crispembed-quantize "$folder/he-f32.gguf" "$folder/he-q8.gguf" q8_0 \
    --tensor-type mixer.weight=f32 --tensor-type arc.weight=f32 --tensor-type labels.weight=f32
  python tools/nlp/pos_parity.py build/eval-crisp-ar he "$folder/parity.json" \
    "$folder/he-f32.gguf" "$folder/he-q8.gguf" \
    --compact "$folder/final.pt" --split he.split.pt --diff build/crispembed-diff-arabic
done
python tools/nlp/hebrew_government_context.py evaluate
```

## Mixed-source reranking

The published general Hebrew Q8 and the contextual continuation provide up
to five candidates per word. A matched comparison learns from the native
scores with and without spelling and neighboring-word evidence. Both fit
on the same permissive government, Knesset and historical Hebrew partitions.
The loss uses 39,226 government, 16,493 Knesset and 1,501 historical
written-word targets whose tags appear among the candidates. Government
development selects the penalty and threshold under a Knesset and Sefer
HaChinuch development guard. The lexical run raises government development
from 6,285 to 7,105 correct tags with a penalty of 0.03 and threshold of zero.
[Protocol](mixed-reranker-protocol.md)

The independently sealed evaluation covers 629 passages and 30,545
labelled words in 169 research abstracts from the science ministry
register. The catalogue does not establish author-level reuse terms, so
these abstracts are reserved for evaluation. Screening removes overlap
with the four previous government projections and the actual replay
inputs. [Pre-inference seal](research-seal.json)

| Evaluation panel | Scored words | Published Hebrew | Context Q8 | Joint scores | Joint scores and lexical evidence |
| --- | ---: | ---: | ---: | ---: | ---: |
| Research abstracts | 30,545 | 78.84% | 82.95% | 79.68% | 85.56% |
| Earlier 18-document audit | 12,989 | 77.10% | 82.53% | 77.90% | 85.40% |
| Earlier 107-document audit | 44,066 | 78.47% | 82.41% | 79.23% | 84.85% |
| Knesset | 1,848 | 91.61% | 90.75% | 91.67% | 91.94% |
| Rashi and Maharil | 1,223 | 77.84% | 77.02% | 77.51% | 78.00% |
| PostRab miscellaneous | 1,121 | 74.40% | 76.54% | 74.58% | 77.34% |

On the research abstracts the lexical arm adds 2,051 correct tags over
the published model, including 1,598 nouns. Its paired 95% sentence-bootstrap
interval is +6.34 to +7.08 percentage points. It adds six correct tags
on Knesset, two on Rashi and Maharil and 33 on PostRab miscellaneous.
The paired intervals for the first two changes include zero. On the
107-document audit the earlier government-only lexical fit scored 88.00%.
The mixed-model fit recovers the large losses that the government-only
reranker incurred on Knesset and Rashi and Maharil.

The five candidates include the reference on 30,111 of 30,545 research
words (98.58%) and on 1,181 of 1,223 Rashi and Maharil words (96.57%).
The lexical arm still needs 2,885 additional correct tags to reach 95%
on the research panel. The reranker remains an evaluation experiment
using the two native Q8 checkpoints.
[Full scores, development grid and paired comparisons](mixed-reranker-validation.json)

### Reproduce the mixed-source comparison

Use the pinned government snapshot and the same specialist preparation as
for contextual continuation. Build `eval-crisp-ar` at CrispEmbed revision
`62fe694787403c3aea71c1c3bc7cb5609e146cdb` with its pinned ggml submodule.
Run the mixed-source recipe from revision
`04dab10d1d3d52ecece2063b90a1957c8a797bab`. The reference run used a
Kaggle Linux CPU worker. Name the published model `modern.gguf` and the
context continuation's Q8 file `hebrew-context-q8.gguf`.

Prepare the original government projection and all three previous
reservations. Reproduce the earlier reranker and context audit seals with
`hebrew_government_rerank.py --seal` and
`hebrew_government_context.py seal`. Then run the new projection and audit.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/hebrew_government_source.py --research-audit \
  acad-full-meta.json he.government-research.jsonl annotations-*.json
python tools/nlp/hebrew_mixed_rerank.py seal
python tools/nlp/hebrew_mixed_rerank.py run
```

## Nonlinear residual reranking

The two frozen Q8 models and the mixed-source linear fit provide the
same five candidates and lexical features. A 48-unit GELU layer learns a
residual score for each candidate. The fit averages two seeds. The
original government development set selects epoch five and a zero
margin after applying the Knesset and Sefer HaChinuch development
guards. Government development gains 280 correct tags. The two
guard sets reproduce the linear scores, with 3,854 and 207 correct
tags respectively. [Training protocol](neural-reranker-protocol.md)

The new audit keeps 124 passages and 6,163 labelled words from 91
Knesset website documents. It is a different register from the IAHLT
Knesset test. The screen checks all IAHLT Knesset splits, the historical
replay and the earlier government projections. The audit was sealed
before native scoring. [Audit seal](parliament-seal.json)

| Evaluation panel | Scored words | Published Hebrew | Mixed-source linear | Nonlinear residual |
| --- | ---: | ---: | ---: | ---: |
| Knesset websites | 6,163 | 79.69% | 82.95% | 85.45% |
| Research abstracts | 30,545 | 78.84% | 85.56% | 88.25% |
| Earlier 18-document government audit | 12,989 | 77.10% | 85.40% | 88.96% |
| IAHLT Knesset test | 1,848 | 91.61% | 91.94% | 92.26% |
| Rashi and Maharil | 1,223 | 77.84% | 78.00% | 79.56% |
| PostRab miscellaneous | 1,121 | 74.40% | 77.34% | 78.23% |

The residual adds 154 correct tags on Knesset websites relative to the
linear fit, a gain of 2.50 percentage points with a paired 95%
sentence-bootstrap interval of +1.91 to +3.10. On research abstracts
it adds 823 correct tags (+2.69 points, interval +2.40 to +2.99). It
also adds six on IAHLT Knesset, 19 on Rashi and Maharil and ten on
PostRab miscellaneous. The intervals include zero for the IAHLT
Knesset and PostRab miscellaneous changes.

Macro F1 over tags with at least 30 reference examples rises from
71.78% to 76.47% on the website audit and from 63.73% to 70.05% on research
abstracts. Nouns account for 138 of the net 154 additional correct tags
on the websites. The research panel gains 886 correct nouns and loses
56 verbs and 40 subordinating conjunctions.

The five candidates contain the reference on 5,934 website words
(96.28%). The residual still needs 589 additional correct tags there
and 2,062 on the research abstracts to reach 95%. This fit runs in the
evaluation harness on native Q8 scores.
[Per-tag scores, development grid and paired comparisons](neural-reranker-validation.json)

### Reproduce the nonlinear comparison

Use the mixed-source recipe and its two model files. Build
`eval-crisp-ar` at CrispEmbed revision
`dbb57fc326fa45ee5274aa589f5ddbbb82f5dc5c` with its pinned ggml
submodule. The evaluation code was fixed at revision
`c4d5f96788077c4a310487629cdf1e01581576dd`. The fit used PyTorch
2.14.1+cpu on a Colab Linux CPU worker.

Project the five earlier government selections, and regenerate their
three latest audit seals using the commands above. Then project the
website material and compare the resulting seal with the checked-in
receipt.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/hebrew_government_source.py --parliament-audit \
  acad-full-meta.json he.government-parliament.jsonl annotations-*.json
python tools/nlp/hebrew_neural_rerank.py seal
python tools/nlp/hebrew_neural_rerank.py run
```

## Sentence-level POS decoding

The sentence model freezes the neural ranker's five token scores and
learns the transition scores between consecutive tags. Training uses
the same permissive Knesset, government and PostRab inputs as the
independent ranker. The two decoders share a transition matrix.
Viterbi picks the highest-scoring tag sequence. Marginal decoding
picks each word's most probable tag after considering the whole
sentence. Exhaustive checks on short synthetic sequences reproduced
both decoders and the partial-label training likelihood.
[Training protocol](sequence-reranker-protocol.md)

| Government development result | Correct government tags | Correct Knesset tags | Correct Sefer HaChinuch tags |
| --- | ---: | ---: | ---: |
| Independent neural decisions | 7,385 | 3,854 | 207 |
| Best Viterbi setting that met the transfer guards | 7,383 | 3,855 | 208 |
| Best marginal setting that met the transfer guards | 7,381 | 3,856 | 208 |
| Highest government score in the grid | 7,390 | 3,852 | 206 |

Nine of the 48 settings meet both transfer guards. Every eligible
setting falls short of the independent neural ranker on government
development. Both decoders therefore fall back to the independent
ranker for the held-out comparison.
[Development grid and native comparison](sequence-reranker-validation.json)

The new audit selects the generic website source group. Of its
74 catalogue documents, 72 retain usable passages after screening
against all six previous government projections and modern and
historical Hebrew. The group is marked evaluation-only. The seal pins
736 passages and 35,621 written-word tags.
[Website audit seal](web-seal.json)

The independent neural ranker reaches 89.09% on the new panel,
compared with 77.97% for the published general model. It adds 3,959
net correct tags, with a paired 95% sentence-bootstrap interval of
+10.68 to +11.56 points. Macro F1 over tags with at least 30 reference
examples rises from 57.81% to 74.61%. The benchmark still needs
2,106 net additional correct tags to reach 95%.

The largest directional errors are adjectives tagged as nouns (741),
nouns tagged as verbs (406), nouns tagged as adjectives (395), and
verbs tagged as nouns (389). These confusions account for 1,931 of
the remaining 3,887 errors. They identify priorities for reviewing
contextual POS labels in disjoint prose. Simple adjacent tag
transitions did not improve the guarded development result.

### Reproduce the sequence comparison

Use the prior nonlinear recipe and its fitted `he.neural-reranker.pt`
checkpoint. The comparison pins the checkpoint digest. Build
`eval-crisp-ar` at CrispEmbed revision
`5a7fbf8c5dbb273b94bbc192116c87f937234b60` with its pinned ggml
submodule. The sequence evaluation code was fixed at
`654810217759820f7aff46ecc57afc6b3c01d546`. The fit used PyTorch
2.11.0+cpu on a Kaggle Linux worker.

Prepare the six earlier government projections and rerun their audit
seals as above. Then project the website sample and run the comparison.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/hebrew_government_source.py --web-audit \
  acad-full-meta.json he.government-web.jsonl annotations-*.json
python tools/nlp/hebrew_sequence_rerank.py seal
python tools/nlp/hebrew_sequence_rerank.py run
```

## Focused token context

The independent neural ranker made 2,327 errors among nouns,
adjectives and verbs on the earlier website panel. Both new fits
limit their corrections to those three tags. The local fit sees the
existing features and scores. The context fit adds the frozen tag
distributions up to two words to either side. The two fits train on
29,937 eligible government examples, 7,736 Knesset examples and
1,003 historical examples. [Protocol](token-context-protocol.md)

Government development gains five correct tags for the
local fit and seven for the context fit. Both meet the Knesset and
Sefer HaChinuch development guards. The selected minimum score gain
is 0.75 for both fits.

The independent evaluation uses the official IAHLT Wiki r2.18 test
split. After overlap screening it retains 382 sentences and 7,370
written-word POS labels across seven articles. The written-word
projection assigns the tag of the unique component whose dependency
points outside a multiword token. The Wiki annotations are CC BY-SA
4.0 and enter the evaluation only. [Source and credits](https://universaldependencies.org/treebanks/he_iahltwiki/index.html) · [Evaluation seal](wiki-seal.json)

| Evaluation panel | Scored words | Published Hebrew | Independent neural | Local corrections | Context corrections |
| --- | ---: | ---: | ---: | ---: | ---: |
| IAHLT Wiki test | 7,370 | 81.34% | 85.06% | 85.14% | 85.10% |
| Earlier website audit | 35,621 | 77.97% | 89.09% | 89.14% | 89.15% |
| Research abstracts | 30,545 | 78.84% | 88.25% | 88.33% | 88.36% |
| IAHLT Knesset test | 1,848 | 91.61% | 92.26% | 92.26% | 92.32% |
| Rashi and Maharil | 1,223 | 77.84% | 79.56% | 79.56% | 79.64% |
| PostRab miscellaneous | 1,121 | 74.40% | 78.23% | 78.23% | 78.23% |

The local fit adds six correct Wiki tags. The context fit adds three,
with a paired 95% sentence-bootstrap interval of −0.01 to +0.10
percentage points. Context adds 23 correct tags on the earlier website
panel and 35 on the research abstracts. These are small gains relative
to the 95% thresholds.

Only 311 Wiki errors have both the reference and the independent
prediction inside the three-class group. Correcting all 311 would
raise the score to 89.28%. Proper nouns predicted as common nouns
account for 350 of the original 1,101 errors. Improving that
distinction is necessary alongside work on adjectives and verbs.
[Per-tag scores, checkpoint digests and paired comparisons](token-context-validation.json)

### Reproduce the focused fits

Use the sequence comparison's pinned government inputs, native Q8
models and independent neural checkpoint. Build `eval-crisp-ar` at
CrispEmbed revision `f3ddbe1f5c8f9b99c7c93b316ca3b8b2ffacc54a` with
its pinned ggml submodule. The evaluation code after the receipt-writer
fix is at revision `e12e91f2b9263176460213e26194ded3012101b7`.
The fit used PyTorch 2.14.1+cu130 on a Colab Tesla T4.

Recreate the same government projections and seals for the web and
research audits. Put the pinned Wiki file next to the model files
and compare the regenerated seal with the checked-in receipt.
[Wiki file and license pins](wiki-source.json)

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/hebrew_token_context_rerank.py seal
python tools/nlp/hebrew_token_context_rerank.py run --device cuda
```

## Proper-name evidence

Two classifiers refine the common-noun and proper-noun decision over the
frozen neural ranker. Both see native scores and contextual evidence. The
gazetteer arm additionally checks exact Hebrew names, nearby words forming
a listed name, and spellings with one attached Hebrew clitic. On government
development the score moves from 7,385 correct tags to 7,389 with the control
and 7,390 with the gazetteer. Both preserve the Knesset and Sefer HaChinuch
development counts. [Experimental protocol](proper-name-protocol.md)

The gazetteer pins 15,564 distinct Hebrew spellings across four lists.
Wikidata contributes 3,320 given-name and 6,735 family-name spellings
under CC0. GeoNames contributes 6,261 Hebrew-script place spellings from
`cities500.zip` under CC BY 4.0. STEPBible.org and Tyndale House Cambridge
contribute 1,339 unambiguous Hebrew headwords from the licensed TBESH
lexicon under CC BY 4.0. The snapshot records the exact input hashes and
contains the derived spellings. [Pinned gazetteer](proper-names.json) ·
[Wikidata data access](https://www.wikidata.org/wiki/Wikidata:Data_access) ·
[GeoNames attribution and downloads](https://www.geonames.org/export/) ·
[STEPBible lexical source](https://github.com/STEPBible/STEPBible-Data/tree/5de0a47f35f0fc13dfe1430d104e5db8a4285f9c/Lexicons) ·
[CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/)

The audit reserves the official IAHLT Wiki r2.18 development split
for evaluation. It keeps 332 sentences and 6,317 written-word tags
across seven articles after screening overlap. These articles are
separate from the original Wiki test. Both Wiki splits stay outside
training and model selection. [Source pin and credits](wiki-name-source.json) ·
[Audit seal](wiki-name-seal.json)

| Evaluation panel | Scored words | Published Hebrew | Independent neural | Control | Gazetteer |
| --- | ---: | ---: | ---: | ---: | ---: |
| New IAHLT Wiki audit | 6,317 | 82.16% | 85.86% | 85.94% | 86.01% |
| Earlier IAHLT Wiki test | 7,370 | 81.34% | 85.06% | 85.17% | 85.29% |
| Website documents | 35,621 | 77.97% | 89.09% | 89.01% | 88.74% |
| Research abstracts | 30,545 | 78.84% | 88.25% | 88.23% | 88.11% |
| IAHLT Knesset test | 1,848 | 91.61% | 92.26% | 92.32% | 92.21% |
| Rashi and Maharil | 1,223 | 77.84% | 79.56% | 79.56% | 79.39% |
| PostRab miscellaneous | 1,121 | 74.40% | 78.23% | 78.23% | 78.32% |

On the new Wiki audit, the gazetteer has matches on 228 of the 508
proper nouns and 259 of the 2,345 common nouns. The independent
shortlist omits the proper-noun tag for 56 reference names. The
gazetteer fit gains 20 correct proper nouns and loses 11 correct
common nouns, for a net gain of nine tags. The paired 95%
sentence-bootstrap interval is −0.03 to +0.32 percentage points.
The earlier Wiki test gains 17 net tags.

On website documents the gazetteer gains 43 proper nouns and loses
166 common nouns. Overall accuracy falls by 0.35 percentage points,
with a paired interval of −0.44 to −0.26. The original government
training examples eligible for this comparison contain 560 proper
nouns and 20,276 common nouns. On the new Wiki audit, correcting
every swap between the two noun tags would raise the independent
ranker to 90.99%. The result remains below the 95% release target.
[Scores, lexical coverage and checkpoint digests](proper-reranker-validation.json)

### Reproduce the proper-name comparison

Use the government and earlier Wiki preparation from the focused
token-context comparison. Build `eval-crisp-ar` at CrispEmbed
revision `7ef9c781943e2e031d0bf23066c1e40a365fb0d6` with its pinned
ggml submodule. The evaluation code and gazetteer were fixed in
`a02697318e43c731ca521e3b4b294895801b3382`. The reference run used
PyTorch 2.14.1+cpu on a Colab Linux CPU worker.

Keep the checked-in gazetteer for the exact comparison. To regenerate
it from matching raw inputs, supply the Wikidata JSON response for
the [pinned query](wikidata-hebrew-names.rq) and the GeoNames zip
identified by the gazetteer receipt. The builder checks the STEPBible
revision separately.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/hebrew_modern_name_source.py \
  wikidata-names.json docs/validation/nlp/hebrew-government/wikidata-hebrew-names.rq \
  cities500.zip proper-names.json
```

With the same Q8 files, neural checkpoint, seven government
projections and both pinned IAHLT Wiki files, run the new audit.

```sh
python tools/nlp/hebrew_proper_rerank.py seal
python tools/nlp/hebrew_proper_rerank.py run
```

## Entity-supervised POS

Two sentence models add a contextual residual to the independent
neural candidate scores. The control fits POS. The second model
also predicts whether the written word belongs to a person, place
or organization span. Both use the same POS examples, initialization,
candidate features and two convolution layers.
[Protocol](entity-aux-protocol.md)

The auxiliary projection retains 983 aligned Knesset training
sentences with 635 positive name-type targets. Among those, 504
tokens are proper nouns and 78 are common nouns. The same training
sentences have 757 proper-noun POS labels. On Knesset test, 64 of
84 annotated name-type targets are proper nouns. These counts
measure the difference between the two annotation tasks.
[POS and entity label counts](entity-label-overlap.json) ·
[Knesset annotation source and license](https://github.com/IAHLT/UD_Hebrew-IAHLTKnesset/blob/604cb05eacc95e2fc83a5b7b888815f22953b829/COPYING)

Neither fit improves on the 7,385 correct government development
tags from the independent ranker. Twenty-five POS-only settings
and 26 auxiliary settings pass both transfer guards. The best
government score in each grid is 7,385, with 3,854 correct Knesset
tags and 207 correct Sefer HaChinuch tags. Both arms use the
independent neural predictions in the held-out comparison.
[Development grid and comparison](entity-aux-validation.json)

The new independent Wiki audit contains 58,198 written-word
labels in 2,900 passages from 16 articles. Article IDs determine
the sample before inference. These articles come from the upstream
file named as the training split, which is evaluation-only in this
experiment. The screen checks both earlier Wiki files and the
permissive and government inputs. [Dataset source](wiki-entity-source.json) ·
[Pre-inference receipt](wiki-entity-seal.json)

The independent neural ranker scores 84.17% on this audit and
the published general Q8 scores 81.13%. Of 6,492 proper nouns, the
independent ranker gets 2,547 correct and the general checkpoint
gets 2,713 correct. Proper nouns tagged as common nouns account
for 3,209 errors from the independent ranker. The audit needs
6,305 additional net correct tags to reach 95%.

### Reproduce the entity comparison

Build `eval-crisp-ar` at CrispEmbed revision
`e214bdcfcd16e7e1b481cc25ce417189666b2d42` with its pinned ggml
submodule. Use the same Q8 files, neural checkpoint, seven
government projections and earlier Wiki pins as the proper-name
comparison. Prepare the historical specialist inputs and the
official Knesset CoNLL-U and BIOSE files with `fetch_ud.py`.
Place the new Wiki source file alongside these inputs. The host checks
its Git blob and records its SHA-256.

The fitted code is revision `9e31996ae077a6bf906ae3776af4a03f1083755a`.
The run used PyTorch 2.14.1+cu130 on a Colab Tesla T4. The boundary
and gradient checks verified that padding does not enter adjacent
positions and the auxiliary loss reaches the shared context layers.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/hebrew_entity_aux_rerank.py seal
python tools/nlp/hebrew_entity_aux_rerank.py run --device cuda
```
