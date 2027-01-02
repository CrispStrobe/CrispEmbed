## HeOCR page helpers on local CPU

Apple Silicon, 4 CPU threads, single page 800x1113: the scan-table detector
runs in 339 ms graph time (8.4 ms preprocessing, 0.02 ms decode; 0.92 s wall
including model load). The UVDoc grid runs in 6.4 s wall including load and
the bent-page flatten (grid + scalar Catmull-Rom MESH bicubic) in 14.1 s wall.
Both F16 and Q8_0 were measured; Q8_0 shrinks UVDoc from 16 MB to 8.6 MB and
the table detector from 0.44 MB to 0.34 MB.
[Page helpers](docs/heocr-page-helpers.md)

## Matched Arabic splitter training with applicable rules

The compatible objective improves full PUD clitic F1 over the dense
objective on both seeds and loses two and three written tags. Both
objectives improve clitic F1 over distilled Q8 on both treebanks and
lose written POS. Composing with the released written tags recovers
every raw written decision. The strongest observed composition reaches
93.738% clitic F1 on PADT and 74.858% on PUD, up from 93.587% and
74.780% with the previous routed traces.
[Matched runs, Q8 and composition checks](docs/validation/nlp/arabic-compatible-training/README.md)

## Arabic splitter coverage and compatible decoding

The current 255-rule inventory can produce 698 of 719 missing PADT
component spans and 1,382 of 1,448 missing PUD component spans individually.
Sixty-four extra patterns from permitted training replay add 7 and 12
reachable spans. Filtering incompatible rules changes distilled clitic
F1 by under 0.006 percentage points on each full treebank. It loses two
PADT written tags and ties on PUD against the ordinary distilled decoder.
[Coverage and compatible decoding](docs/validation/nlp/arabic-split-reach/README.md)

## Arabic clitic routing and error attribution

Retaining the released component tags on unchanged partitions brings
literal clitic F1 to 93.587% on PADT and 74.780% on PUD, with the
released written predictions preserved. PUD still has 3,943 incorrect
tags on exact component spans and 1,448 missing gold component spans.
At these boundaries its maximum span and tag F1 is 93.981%.
[Full and screened results](docs/validation/nlp/arabic-span-budget/README.md)

## Paired Arabic POS and clitic traces

On 180 WikiNews windows, native routing preserves both exhaustive traces
and cuts median wall time from 3.035 to 2.106 seconds. Single distilled
inference takes 1.527 seconds. Keeping the released written tags raises
literal span and tag F1 from 92.799% to 93.516% on PADT and from 74.268%
to 74.692% on PUD. The independently tested tag rule gains three PADT
tags and loses 14 PUD tags.
[Paired quality and timing](docs/validation/nlp/arabic-paired-pos/README.md)

## Arabic native proper-name classifier training

Both name fits retain 93.64% literal span and tag F1 on PADT and 74.83%
on PUD. Their written POS scores are 22,307 on PADT and 16,425 and
16,424 on PUD from IAHLT and MASSIVE supervision, respectively. The
untrained classifier precision control scores 22,310 and 16,424. Both
Q8 exports preserve all 988 F32 reference decisions.
[Matched results and precision](docs/validation/nlp/arabic-native-name-head/README.md)

## Arabic adjacent-name guards

At the fixed candidate threshold a singleton diagnostic fixes 44 PUD
tags and breaks 12. It fixes three PADT tags and breaks 193. Requiring an
adjacent decoded proper name exposes no PUD decisions. All calibrated
rules abstain and retain the released written POS and clitic scores.
[Full and screened results](docs/validation/nlp/arabic-name-phrase-guard/README.md)

## Arabic name transfer from MASSIVE

Adding 857 MASSIVE name examples raises PUD candidate coverage from
18,867 to 18,894 of 20,747 tags. Resampling the same number of IAHLT
positives raises it to 18,868. The written POS gates abstain. Written POS
ties the released Q8 at 94.79% on PADT and 79.19% on PUD. Literal span and
tag F1 also ties at 92.80% and 74.27%.
[Matched benchmark](docs/validation/nlp/arabic-massive-names/README.md)

## Arabic POS adaptation on native splitter output

On Kaggle CPU, the head fitted on distilled activations scored 94.80%
written POS on PADT and 79.14% on PUD. Its literal span and tag F1 was
93.64% and 74.80%, respectively. The frozen distilled head scored 94.78%
and 79.16% written POS with 93.64% and 74.82% span and tag F1. The F16
matched fit preserved all 988 precision-panel decisions against F32, while
the Q8 fit changed two.
[Matched fits and independent scores](docs/validation/nlp/arabic-native-pos/README.md)

## Single-pass Arabic clitic distillation

The distilled GGUF raises literal span and tag F1 from 92.80% to 93.64%
on PADT and from 74.27% to 74.82% on PUD. Written POS loses two and seven
tags against general Q8. The screened WikiNews gain is 0.79 percentage
points, with a tie on the small independent NoorGhateh panel. Across
180 fixed WikiNews windows, the median is 1.09 seconds for the distilled
GGUF and 3.27 seconds for the archived consensus using fresh evaluator
processes. [Single-pass evaluation](docs/validation/nlp/arabic-single-pass/README.md)

## Arabic literal component selection

The permissively calibrated splitter consensus raises raw literal span and
POS F1 from 92.80% to 94.62% on PADT and from 74.27% to 75.40% on PUD.
It adds 16 supplied POS decisions on PADT and loses four on PUD. It also
raises span and tag F1 on screened WikiNews from 49.40% to 50.78% and on
NoorGhateh from 57.36% to 60.13%, using the published reference splits.
Holding the stronger archived written POS constant, the selected clitic
traces raise literal span and tag F1 from 92.54% to 94.37% on PADT and
from 74.14% to 75.26% on PUD.
[Literal component results](docs/validation/nlp/arabic-literal-selection/README.md)

## Arabic entity catalogs and clitic transfer

The entity catalogs add 16 correct PUD candidates over the archived
name-augmented set. The PUD ceiling rises to 18,883 of 20,747. The guarded
selector abstains and reproduces 22,348 correct PADT tags and 16,448 correct
PUD tags. [Full, screened and raw results](docs/validation/nlp/arabic-catalog-pos/README.md)

On NoorGhateh, both released Arabic GGUFs score 64.02% literal component
boundary F1. The Tafsir contextual encoder has 58.13% boundary-plus-coarse-POS
F1, compared with 57.36% for general Q8. The 261 aligned words contain
145 annotated split words and each model returns 77 predicted split words.
[Independent classical test](docs/validation/nlp/arabic-noorghateh/README.md)

Both models score 62.18% component boundary F1 on screened WikiNews.
The general model reaches 49.40% span and tag F1 and the Tafsir contextual
encoder reaches 49.19%. Each model predicts 2,528 split words across
15,913 assessed written words with 6,809 reference split words.
[Independent modern test](docs/validation/nlp/arabic-wikinews/README.md)

## Arabic written tokens, clitic spans, and joint POS training

The matched joint fit scores 22,307 of 23,537 on PADT and 16,433 of
20,747 on PUD. Compared with released Q8, it loses three PADT tags and
gains three PUD tags. The PUD raw component span and POS F1 changes from
74.27% to 74.35%. The stronger research selector still leads on both
treebanks. [Fit, benchmark and precision evidence](docs/validation/nlp/arabic-joint-review/README.md)

## Arabic POS with natural contexts, inflections and token shapes

The sealed natural and shape selectors both score 22,348 of 23,537
supplied PADT tags (94.95%) and 16,448 of 20,747 supplied PUD tags
(79.28%). Raw span and POS F1 is 94.91% and 62.29% respectively.
The inflection rule raises the classical Al-Ansari audit from 2,484
to 2,485 of 3,380 scored spans. The predictor offers the reference
among its top three tags for all 68 model-assisted Tatoeba development
labels, while the incumbent chooses it 49 times.
[Natural context results](docs/validation/nlp/arabic-natural-pos/README.md) ·
[Token shape results](docs/validation/nlp/arabic-shape-pos/README.md)

The grammatical cue selector abstains. Adding the archived local neural
ranker yields a net gain of five tags in development and ties both full
and overlap-screened treebanks. [Grammatical cues](docs/validation/nlp/arabic-grammar-pos/README.md) ·
[Ranker composition](docs/validation/nlp/arabic-local-compose/README.md)

## Arabic POS precision

The F16 POS recipe reaches 22,345 of 23,537 supplied PADT tags (94.94%)
with the splitter chooser. This gains two tags over Q8 and ties F32.
PADT raw span and POS F1 is 94.89% in F16 and 94.90% in Q8. The F16
incumbent file is 16.85 MB, compared with 12.97 MB for Q8.
[Benchmark](docs/validation/nlp/arabic-pos-precision/README.md)

## Contextual Arabic POS ranking

The local neural ranker reaches 94.80% on PADT and 79.21% on PUD.
The contextual ranker scores 94.75% and 79.17%. On 7,386 matched written
spans in the independent passage audit, it improves from 5,762 to
5,767 correct tags against the released Q8.
[Benchmark](docs/validation/nlp/arabic-context-rank/README.md)

## Arabic POS on modern and classical passages

Across 57 overlap-screened passages, the released Arabic Q8 matches
7,386 annotated written spans and 11,036 annotated component spans.
Conditional POS accuracy is 78.01% and 82.18% respectively. Morphology
reranking stays within three correct tags of the release on PADT and PUD.
[Benchmark](docs/validation/nlp/arabic-morph-rerank/README.md)

## Arabic clitic splitter selection

The chooser scores 22,343 of 23,537 tags on PADT (94.93%), repairing 87
errors and introducing 54. Raw span and POS F1 reaches 94.90%. On PUD
it adds 13 correct tags and reaches 79.25%. Both Q8 splitter variants
preserve all 79 precision panel decisions.
[Benchmark](docs/validation/nlp/arabic-split-choice/README.md)

## Hebrew POS on the 16-article Wiki audit

The independent ranker scores 84.17% on 58,198 labels and the
published general model scores 81.13%. Both contextual fits with
and without supervised entity types fall short of a development
improvement. [Benchmark](docs/validation/nlp/hebrew-government/README.md#entity-supervised-pos)

## Hebrew proper-name evidence

The gazetteer fit reaches 86.01% on 6,317 labels from seven newly
held-out Wiki articles, compared with 85.86% for the independent
neural ranker. It gains 20 correct proper nouns. On website documents
accuracy falls from 89.09% to 88.74%. [Benchmark](docs/validation/nlp/hebrew-government/README.md#proper-name-evidence)

## Hebrew POS on IAHLT Wiki

The independent neural ranker scores 85.06% on 7,370 written-word tags
across seven articles. The local and nearby-context corrections reach
85.14% and 85.10%. The published general model scores 81.34%.
[Benchmark](docs/validation/nlp/hebrew-government/README.md#focused-token-context)

## Hebrew POS on held-out web documents

On 72 reserved web documents, the independent neural ranker reaches
89.09% POS accuracy compared with 77.97% for the general checkpoint.
Viterbi and marginal decoding fail to add correct government development
tags under the transfer guards. [Benchmark](docs/validation/nlp/hebrew-government/README.md#sentence-level-pos-decoding)

## Nonlinear Hebrew POS reranking

Native Q8 scores with a nonlinear residual reach 85.45% on 6,163
Knesset website words, up from 82.95% for the matched linear ranker.
The paired 95% sentence-bootstrap interval is +1.91 to +3.10 points.
The residual reaches 88.25% on research abstracts, 92.26% on IAHLT
Knesset and 79.56% on Rashi and Maharil.
[Benchmark](docs/validation/nlp/hebrew-government/README.md#nonlinear-residual-reranking)

## Mixed-source Hebrew POS reranking

On 169 reserved research abstracts, spelling and context evidence raises
accuracy from 78.84% to 85.56%. The paired 95% sentence-bootstrap interval
is +6.34 to +7.08 points. The ranker reaches 91.94% on Knesset, 78.00% on
Rashi and Maharil and 77.34% on PostRab miscellaneous.
[Benchmark](docs/validation/nlp/hebrew-government/README.md#mixed-source-reranking)

## Hebrew contextual POS continuation

The context Q8 fit reaches 82.53% on 12,989 held-out government words,
compared with 81.55% for the matched classifier and 80.35% for the earlier
government model. The context fit reaches 90.75% on Knesset, 77.02% on
Rashi and Maharil and 76.54% on PostRab miscellaneous. Q8 changes 99 of
73,384 scored tags compared with F32.
[Benchmark](docs/validation/nlp/hebrew-government/README.md#contextual-encoder-continuation)

## Hebrew government POS reranking

On 107 reserved government documents, the spelling and context reranker
raises POS accuracy from 80.95% to 88.00%. The paired 95% sentence-bootstrap
interval is +6.73 to +7.37 points. It scores 83.12% on Knesset and 69.66% on
Rashi and Maharil. The published general model scores 91.61% and 77.84% on
those panels. [Benchmark](docs/validation/nlp/hebrew-government/README.md#reranking-the-top-three-pos-tags)

## Biblical Hebrew clitic supervision

On five held-out books, the Q8 model reaches 94.77% pointed and 92.27% bare word POS. Split F1 reaches 96.60% pointed and 94.44% bare. Joint component POS F1 reaches 93.63% and 90.34%. Q8 and F32 differ by at most 0.04 percentage points in word accuracy on the four aggregate comparisons. [Benchmarks](docs/validation/nlp/hebrew-clitics/README.md)

## Expanded Biblical Hebrew POS

The 31-book fit adds 37,829 morphology labels. Across 12,037 pointed words from five held-out books, the same expanded benchmark rises from 80.12% to 93.68%. On overlap-screened Judges and Malachi it reaches 95.90%. [Training, held-out results and native validation](docs/validation/nlp/hebrew-expanded/README.md)

## Biblical Hebrew proper names

The optional 31-book Hebrew model with a STEPBible name dictionary reaches 93.69% pointed POS agreement on five held-out books and 95.58% on overlap-screened Judges and Malachi. It keeps all POS tensors byte-identical to the Q8 release. [Benchmark and data credits](docs/validation/nlp/hebrew-names/README.md)

## Cantillation in Biblical Hebrew

The [31-book Hebrew comparison](docs/validation/nlp/hebrew-library/README.md#cantillated-text) gains 21 correct tags on Jonah and 220 on Esther by ignoring cantillation in the POS input. The native check reproduces the pointed control at all 5,028 original word spans across three books.

## Biblical Hebrew trained on 31 books

Across 9,974 labelled words from five held-out books, the 31-book Hebrew model raises coarse agreement from 67.90% to 92.61% on pointed text and from 71.77% to 91.00% without points. A second seed scores 92.49% and 90.79%. The comparison uses supplied word boundaries and eight projected stem classes. [Training and evaluation](docs/validation/nlp/hebrew-library/README.md)

## Biblical Hebrew on Jonah and Esther

The [broader-book comparison](docs/validation/nlp/hebrew-broader-books/README.md) raises coarse pointed agreement on Jonah from 64.38% to 75.59% in both seeds. On Esther it rises from 62.85% to 70.62% and 69.50%. Both Modern Hebrew controls retain similar scores to the published Biblical checkpoint.

## Arabic POS candidate constraints

On supplied words, [the X-constrained rule](docs/validation/nlp/arabic-morph-pos/README.md) raises PUD accuracy from 79.19% to 82.62% and lowers PADT accuracy from 94.79% to 92.05%. The unconstrained release retains stronger cross-panel behavior.

## Qurʾanic Arabic contextual encoder

On 8,560 pointed targets in 22 reserved surahs, [contextual adaptation](docs/validation/nlp/tafsir-encoder/README.md) scored 87.79% and 88.04% coarse agreement across two seeds. The published classifier adaptation scored 77.10%. The first-seed encoder scored 94.63% on PADT and 78.90% on PUD with supplied tokens.

## Explicit Qurʾanic Arabic grammar labels

On 10,264 targets in 22 reserved surahs, expanded supervision reaches 89.78% and 89.59% pointed agreement across two seeds, gaining 12.15 and 12.33 points over the matched continuations. Gains with vowels removed are 0.57 and 0.94 points. The grammar fits lose about two points on pointed nominal and finite-verb labels against the matched controls. Both mixed exports match all 880 development decisions per seed. [Training and native benchmarks](docs/validation/nlp/tafsir-grammar/README.md)

## Qurʾanic POS retention across spellings

Teacher supervision across both spelling views raises pointed agreement to 91.59% and 91.95% on 10,264 targets. The fits repair a net 186 and 242 previous grammar decisions. Relative to the new equal-update continuations, the gains are 56 and 101 decisions. [Benchmarks and tensor precision](docs/validation/nlp/tafsir-retention/README.md)

## Rare unpointed Qurʾanic POS targets

Targeted replay reaches 92.76% and 93.01% agreement after vowel marks are removed, gaining 42 and 60 decisions over uniform replay. Among 2,334 words with unlabelled normalized spellings in the training fold, the gains are 33 and 25 decisions. [Native benchmarks and annotation candidates](docs/validation/nlp/tafsir-rare-forms/README.md)

## Classical Arabic replay and spelling transfer

Replay from two CrispFolio works reaches 91.79% and 93.04% pointed agreement on 10,264 projected labels. It gains 67 and 28 pointed decisions over matched Tafsir runs, while losing 104 and 64 decisions with vowels removed. The stronger Tafsir control reaches 93.25% without vowels. [Corpus receipt and benchmarks](docs/validation/nlp/tafsir-classical-replay/README.md)

## Exact UPOS in the Cheikho pilot

The published contextual baseline matches 56 of 86 model-assisted consensus tags with vowels removed. Both experimental continuations match 54. All four models recover all 86 raw target offsets. [Coverage, written-word convention and paired reviews](docs/validation/nlp/cheikho-pos-review/README.md)

Lexical-base projection lifts the contextual pilot to 66 of 86, or 76.74%. On PADT it lowers the general release from 94.79% to 92.77%. The same release rises from 79.19% to 79.25% on PUD. Both independently annotated Al-Ansari splits have zero net gain on either release. [Paired clitic projection results](docs/validation/nlp/cheikho-clitic-projection/README.md)

## Arabic POS selection on native alternatives

The logit and component selectors both reach 94.82% on PADT. The component arm gains seven PUD tags, while a perfect selection from the same proposals would reach 86.34%. On the reserved Hindawi works the two arms lose three and five tags. [Full transfer comparison](docs/validation/nlp/arabic-pos-evidence/README.md)

## Arabic proper-name proposals

Name evidence raises the PUD candidate ceiling to 90.94%. Promoting all accepted name proposals yields 83.60% on PUD and 89.70% on PADT. On the screened manually reviewed IAHLT panel the override gains 23 correct tags, with a five-document interval spanning zero. [Candidate coverage and override scores](docs/validation/nlp/arabic-name-candidates/README.md)

## Joint Arabic PADT and PUD POS comparison

The two-stage selector reaches 94.94% on PADT and 79.26% on PUD, gaining 36 and 15 correct tags over the released Q8. It adds three and two tags over the archived splitter chooser. [Paired scores and raw spans](docs/validation/nlp/arabic-dual-pos/README.md)

Permissive decimal and closed-class spelling evidence adds two more PADT tags and six tags on the independent modern Al-Ansari passages. PUD stays at 16,445 of 20,747. The subsequent neighboring-word and strict splitter gates abstain after calibration. [Lexical results](docs/validation/nlp/arabic-lexical-pos/README.md) · [Neighboring-word results](docs/validation/nlp/arabic-context-prior/README.md)

Restricting the name model to common nouns and adjectives still breaks tags on the modern calibration replay. The QCRI dialect word prior makes no correct repairs on calibration. Both gates abstain. [Guarded names](docs/validation/nlp/arabic-name-repair/README.md) · [QCRI prior](docs/validation/nlp/arabic-dialect-prior/README.md)

The MAQAM selector gains up to 85 tags in Qurʾanic development. At its strictest tested logit cutoff it gains 63 there and loses 53 on the modern replay, with losses on both Hindawi folds. Its joint gate abstains. [MAQAM fit and transfer results](docs/validation/nlp/arabic-maqam-pos/README.md)

The ChainBank gate adds three PUD tags, two after overlap screening, and ties supplied-token PADT. The same sealed selector now gains two PADT and three PUD tags over the earlier two-stage selector. On the authored held-out forms, contrastive head training adds 31 and 33 tags against matched replay. The contrastive gate abstains on real-text calibration. [Contrastive training, precision and held-out results](docs/validation/nlp/arabic-contrast-pos/README.md)

Composing the archived F16 and F32 chooser outputs with the lexical control does not improve the pair. Fixed agreement loses one PADT tag and ties PUD. The calibrated arm abstains. [Precision composition comparison](docs/validation/nlp/arabic-precision-compose/README.md)

## Tafsir Arabic POS and browser precision — 28 December 2026

On 8,560 pointed targets from 22 reserved surahs, [coarse agreement](docs/validation/nlp/arabic-tafsir/README.md) rises from 20.30% to 77.10% with the mixed export. PADT and PUD fall by 0.22 and 0.20 points. F16 POS linear weights reduce the maximum observed precision-panel logit error from 0.4345 to 0.0272 and match all five native and WASM text fixtures. The word and character tables retain their original quantized storage.

## Optional Biblical Hebrew POS — 28 December 2026

The [biblical continuation](docs/validation/nlp/hebrew-biblical/README.md) raises pointed Jonah stem-tag agreement from 32.01% to 64.38% and reaches 64.20% on a second seed. HTB improves by 0.71 and 0.66 points. The existing Hebrew Q8 stays the default after an inconclusive Knesset comparison.

## Persian proper-noun supervision — 28 December 2026

The [Persian name comparison](docs/validation/nlp/persian-names/README.md) raises proper-noun F1 from 46.53% to 51.54% on PerDT. Overall POS rises from 93.10% to 93.22% there and falls from 84.94% to 83.98% on Seraji. Keep the existing default.

## Arabic POS across clitic splits — 28 December 2026

The [matched continuations](docs/validation/nlp/arabic-split-distillation/README.md) measured POS distillation between supplied and predicted splits. The distilled model scored 94.78% on PADT and 77.64% on PUD. The release scored 94.79% and 79.19%.

## Weighted Ancient Greek POS — 28 December 2026

The [weighted Greek POS GGUF](docs/validation/nlp/greek-loss/README.md) scores 88.66% on Perseus and 81.86% on overlap-screened PROIEL. Its Q8 export matches the 143-token native precision panel. A second seed regressed by 0.52 points on Perseus against its matched control.

## Eynollah models for old print — 28 December 2026

F16 on a four-core x86 machine: the text line model takes 0.93 s per tile with four threads and 2.4 s with one, against 0.95 s and 3.2 s for the original in ONNX Runtime. Line OCR takes 0.23 s and 0.54 s per line. See the [measurements](tests/results/htr/eynollah/README.md).

## Arabic name recognition — 27 December 2026

On [178,877 IAHLT tokens](docs/validation/nlp/arabic-registers/README.md), micro entity F1 rose from 80.03% to 81.61%, recall from 74.15% to 79.66% and precision fell from 86.91% to 83.66%. Excluding shared text and document IDs left 6,799 tokens with F1 rising from 74.67% to 76.58%. These are typed token scores. Supplied-token POS stayed at 94.79% on PADT.

## Latin across five collections — 27 December 2026

The [Latin editions Q8](docs/validation/nlp/latin-editions/README.md) gained 33 correct tags on ITTB, 192 on LLCT, 63 on UDante, 29 on Perseus and 51 on PROIEL. ITTB joint span and POS F1 rose from 95.50% to 95.63%. The proper noun class lost two true positives on ITTB and gained 192 on LLCT. The 6,107,584-byte GGUF matched 136 of 136 reference decisions on the precision panel.

## Cross-corpus POS — 27 December 2026

At 7,336 optimizer updates, the expanded Greek corpus gained 510 correct tags on Perseus and 16 on screened PROIEL. Arabic PUD joint span and tag F1 rose from 62.23% to 74.27% with literal clitic spans, while PADT fell from 94.75% to 79.80%. Use the [cross-corpus report](docs/validation/nlp/transfer/README.md) to choose the appropriate boundary convention.

## Arabic segmentation and Hebrew training data — 27 December 2026

With POS weights fixed, replacing the Arabic splitter corrected 100 PADT tags and lost 84, moving from 94.79% to 94.85%. The paired 95% interval for the gain includes zero. See the [split analysis and matched Hebrew trials](docs/validation/nlp/replay/README.md) for the effects of adding 568,897 automatically labelled Hebrew surface tokens across two separate samples.

## Full dependency trees and Hebrew entity detection — 27 December 2026

The [five-language v3 audit](docs/validation/nlp/trees/README.md) found 11,695 additional correct dependency heads on 99,980 scored positions. Hebrew token entity F1 rose from 46.55% to 54.05%, with precision falling from 84.38% to 62.50%. Set `CRISPEMBED_NLP_LEGACY_DECODE=1` for the previous decisions. The GGUF files and POS scores are unchanged.

## Arabic vowels and five-language POS evaluation — 27 December 2026

The [Arabic Q8 pilot](docs/validation/nlp/vowels/README.md) matched 82,382 of 146,206 whole marked words in the two held-out volumes. The Prose font matched 78,172. Ichkil led on a smaller sample. [Seven POS continuations](docs/validation/nlp/context/README.md) lost accuracy on the external benchmarks. The defaults remain unchanged.

## Arabic and Persian continuation — 27 December 2026

Arabic Q8 improved from 93.97% to **94.79%** on supplied PADT tokens. Raw span and POS F1 reached **94.75%**. The increase persisted after excluding five-word training matches. Persian rose by 0.09 points with an interval spanning zero. See [measurements and limitations](docs/validation/nlp/followup/README.md).

## Distilled compact POS

On the original supplied-token comparisons, Arabic improved from 85.58% to **93.97%**, Persian from 92.46% to **93.10%**, Hebrew from 91.27% to **91.81%** and Latin from 95.72% to **96.07%**. The mixed Latin file reached 96.08%. The Hebrew interval includes zero compared with the earlier component model. Greek fell from 87.50% to 87.07%, so the expanded model remains preferred. See [raw F1 and confidence intervals](docs/validation/nlp/distilled/README.md).

## Compact v3 POS experiments

Expanded Greek Q8 scored **87.50%** on Perseus, up from 85.25% on the same 20,924 scored tokens. Raw span and POS F1 rose from 85.20% to 87.44%. Preserving the character matrices in F16 restored one quantized panel decision and cost five correct predictions on the full comparison. Hebrew Q8 rose from 90.62% to 91.27% on Knesset. Its paired interval includes zero. See the [experiment report](docs/validation/nlp/refinement/README.md) for all five languages and the training conditions.

## Compact v3 sentence taggers

The [held-out comparison](docs/validation/nlp/v3/README.md) scores 99,914 tokens in five treebanks using supplied token boundaries and a 16-tag inventory including punctuation. The raw comparison requires both the correct span and POS tag.

| Language | Q8 POS | Q8 raw F1 | Median CLI time |
| --- | ---: | ---: | ---: |
| Arabic | 85.58% | 85.55% | 33.3 ms |
| Ancient Greek | 85.25% | 85.20% | 30.1 ms |
| Hebrew | 90.62% | 89.74% | 26.1 ms |
| Persian | 92.46% | 92.38% | 35.3 ms |
| Latin | 95.72% | 95.18% | 37.4 ms |

The [timings](docs/validation/nlp/v3/cli-times.json) cover ten standalone Release CLI invocations after one warm-up per model on a shared Colab Linux x86_64 Xeon CPU at 2.20 GHz. Each process loaded its GGUF, analyzed [two short sentences](tools/nlp/check_models.py) and returned JSON. These samples include startup and scheduling noise. Latin with F16 character matrices took 30.2 ms and scored 95.70% POS. The samples are too small to rank speeds or estimate continuous throughput.

## Multilingual document models

[All 60 results](docs/validation/nlp/README.md) include POS accuracy, attachment scores, available entity scores, file sizes and mixed-precision choices. Across 5,673 treebank sentences at three widths, Q8_0 changed 0.896% of native F32 token predictions and Q4_0 changed 8.262%. The [test protocol](docs/nlp-tasklist.md) separates conversion fidelity, teacher agreement and human annotations.

## CrispArabic v2

The three v2 widths trained on 1,436,233 surface tokens. Development used 272,184 tokens and the held-out splits contained 256,256 tokens before the separate PADT evaluation. These datasets supply different labels. The counts below include punctuation and tokens with some missing labels.

| Training source | Tokens |
|---|---:|
| abudawud | 51,867 |
| bukhari | 47,814 |
| iahlt | 768,373 |
| ibnmajah | 60,953 |
| logic | 7,261 |
| malik | 47,587 |
| muslim | 56,134 |
| nasai | 58,737 |
| philosophy | 4,667 |
| quran | 64,628 |
| tatoeba | 220,082 |
| theology | 6,101 |
| tirmidhi | 42,029 |

### Held-out scores (%)

The native decoder receives pretokenized sentences. MASAQ measures supported stem categories. IAHLT measures token micro-F1 over PER, LOC and ORG. PADT measures surface POS, unlabeled attachment and coarse labeled attachment. All 680 test sentences are used with ambiguous projections masked. Results on hadith and book passages measure agreement with the teacher, with no independent gold syntax for those domains.

| GGUF | MASAQ POS | IAHLT F1 | PADT POS | PADT UAS | PADT LAS |
|---|---:|---:|---:|---:|---:|
| ar_core_sm-f32 | 31.65 | 8.30 | 37.18 | 6.81 | 3.07 |
| ar_core_md-f32 | 31.79 | 8.37 | 36.12 | 7.66 | 3.51 |
| ar_core_lg-f32 | 33.48 | 8.13 | 36.67 | 7.63 | 3.85 |
| ar_v2_sm-f32 | 68.16 | 79.54 | 62.47 | 40.04 | 26.27 |
| ar_v2_sm-f16 | 68.16 | 79.54 | 62.48 | 40.03 | 26.27 |
| ar_v2_sm-q8_0 | 68.16 | 79.53 | 62.51 | 39.90 | 26.17 |
| ar_v2_sm-q4_0 | 68.38 | 79.32 | 61.64 | 39.81 | 25.91 |
| ar_v2_md-f32 | 71.24 | 80.38 | 67.43 | 39.42 | 27.70 |
| ar_v2_md-f16 | 71.26 | 80.38 | 67.43 | 39.44 | 27.71 |
| ar_v2_md-q8_0 | 71.21 | 80.34 | 67.47 | 39.46 | 27.70 |
| ar_v2_md-q4_0 | 70.66 | 80.27 | 67.06 | 39.02 | 27.43 |
| ar_v2_lg-f32 | 65.03 | 80.59 | 64.09 | 37.59 | 25.33 |
| ar_v2_lg-f16 | 65.02 | 80.60 | 64.09 | 37.58 | 25.33 |
| ar_v2_lg-q8_0 | 65.15 | 80.61 | 64.12 | 37.57 | 25.32 |
| ar_v2_lg-q4_0 | 64.62 | 80.54 | 63.66 | 36.78 | 24.83 |

For `سافر أحمد إلى القاهرة.` the medium Q8_0 runtime finds the person and place, but assigns X to أحمد and NOUN to القاهرة. Dependency accuracy remains limited even on newswire. The hadith and historical book scores should not be used as evidence of scholarly reliability.

### Conversion fidelity

Minimum output cosine across POS, relations, entities and arcs on a separate 36-sentence panel. Exact tokens require all four decoded decisions to match. Biases stay F32. Only the listed matrices receive explicit F16 overrides in the quantized variants.

| GGUF | Bytes | Minimum cosine | Exact tokens | F16 overrides |
|---|---:|---:|---:|---|
| ar_v2_sm-f32 | 4,215,744 | 1.000000 | 171/171 | none |
| ar_v2_sm-f16 | 2,108,416 | 1.000000 | 171/171 | none |
| ar_v2_sm-q8_0 | 1,120,576 | 0.999796 | 171/171 | none |
| ar_v2_sm-q4_0 | 599,616 | 0.974921 | 167/171 | mixer, arc |
| ar_v2_md-f32 | 12,743,872 | 1.000000 | 171/171 | none |
| ar_v2_md-f16 | 6,372,608 | 1.000000 | 171/171 | none |
| ar_v2_md-q8_0 | 3,394,688 | 0.999824 | 171/171 | arc |
| ar_v2_md-q4_0 | 1,837,376 | 0.991883 | 165/171 | mixer, labels |
| ar_v2_lg-f32 | 25,781,824 | 1.000000 | 171/171 | none |
| ar_v2_lg-f16 | 12,891,776 | 1.000000 | 171/171 | none |
| ar_v2_lg-q8_0 | 6,849,536 | 0.999910 | 171/171 | none |
| ar_v2_lg-q4_0 | 3,635,840 | 0.984755 | 169/171 | labels |

[Data and protocol](docs/arabic-training.md) · [Native results](docs/validation/crisparabic/v2/metrics.json) · [Precision sweep](docs/validation/crisparabic/v2/precision.json)

## CrispArabic precision

26 December 2026. Portable Linux x86-64 CPU, one thread, ggml
`1954f130d2ba20a40cd026b321edb61603b67906`, PyTorch 2.14.1 CPU and gguf 0.17.1.
The standalone build has GGML_NATIVE disabled and no host-specific CrispEmbed flags.
The reference is the F32 model in PyTorch. The frozen inputs are the 20 training
examples followed by 16 [probes](tools/arabic_nlp/panel.txt). Agreement measures
the implementation. It cannot establish Arabic accuracy.

The final column of scores takes the lowest row cosine across the POS, relation,
entity and attachment heads. Hidden is the intermediate minimum. The diagnostic
requires every stage to have cosine at least 0.99999 and absolute error at most
0.002. The [full report](docs/validation/crisparabic/precision.json) includes
all recipes, worst cases, vector norms, tensor types and SHA-256 values.

| Model | Hidden | Final | Largest absolute error | Strict | Exact tokens | Exact sentences |
|---|---:|---:|---:|---|---:|---:|
| ar_core_sm-f32 | 1.00000000 | 1.00000000 | 7.62939e-06 | pass | 171/171 | 36/36 |
| ar_core_sm-f16 | 0.99999994 | 1.00000000 | 0.0037365 | fail | 171/171 | 36/36 |
| ar_core_sm-q8_0 | 0.99998170 | 0.99998033 | 0.0934906 | fail | 171/171 | 36/36 |
| ar_core_sm-q4_k | 0.99659926 | 0.99409515 | 0.953056 | fail | 170/171 | 35/36 |
| ar_core_md-f32 | 1.00000000 | 1.00000000 | 3.05176e-05 | pass | 171/171 | 36/36 |
| ar_core_md-f16 | 1.00000000 | 0.99999994 | 0.0055542 | fail | 171/171 | 36/36 |
| ar_core_md-q8_0 | 0.99997979 | 0.99998218 | 0.208557 | fail | 171/171 | 36/36 |
| ar_core_md-q4_k | 0.99679929 | 0.99834889 | 1.1857 | fail | 171/171 | 36/36 |
| ar_core_lg-f32 | 1.00000000 | 1.00000000 | 4.57764e-05 | pass | 171/171 | 36/36 |
| ar_core_lg-f16 | 1.00000000 | 1.00000000 | 0.00646973 | fail | 171/171 | 36/36 |
| ar_core_lg-q8_0 | 0.99997288 | 0.99999189 | 0.189041 | fail | 171/171 | 36/36 |
| ar_core_lg-q4_k | 0.99627149 | 0.99741954 | 2.21057 | fail | 171/171 | 36/36 |

Plain medium Q4_K changed decisions on cases 5 and 22. Keeping labels.weight in
F16 and arc.weight in Q8_0 restored both, with encoder.weight in Q4_K. This costs
72,032 bytes. For small Q4_K, أمه in case 22 changes from ADV to NOUN. Keeping
the encoder in F16 eliminated that change but left no Q4_K tensor. The
recommended small Q8_0 matches every reference decision. Bias stays F32.
The narrow heads otherwise fall back to Q4_0. All files meet the
[precision policy](docs/precision-acceptance.md).

A separate timing check measured a warm Python call including JSON decoding
on a shared Linux CPU during a concurrent build. The median for small Q8_0
was 0.865 ms over 100 calls after five warmups on سافر أحمد إلى القاهرة.
It excludes model loading, morphology, diacritization and external encoders.
The timing build used native CPU flags and is unsuitable for precision comparisons.

## Quantized encoders on x86-64 CPUs — 24 December 2026

Encoder matrices are loaded in the layout of ggml's multi-row kernels
(`CRISPEMBED_ENCODER_REPACK`), those kernels are faster and use VNNI in portable builds
where the CPU has it, the exact GELU is vectorized, and attention no longer pads short
texts to 64 tokens. Shared 4-core Linux x86-64 cloud machine with AVX-512 and AMX, 4
threads, both arms interleaved, medians of 3 runs. "Before" is the former ggml with the
former layout. Milliseconds per sentence pair (aligners) or text (e5):

| Model | Portable, before → now | Native (AMX), before → now |
|---|---|---|
| PhilBerta-WordAlignment Q8_0 | 38 → 14 | 31 → 13 |
| UGARIT/grc-alignment Q8_0 | 61 → 21 | 52 → 19 |
| awesome-align Q8_0 | 51 → 18 | 43 → 17 |
| multilingual-e5-small Q8_0 | 28 → 10 | 28 → 9 |
| multilingual-e5-small Q4_K | 33 → 10 | 28 → 10 |
| multilingual-e5-small F32 | 29 → 22 | not measured |

With one thread, portable: PhilBerta Q8_0 133 → 42, e5-small Q8_0 98 → 29.

Portable means `CRISPEMBED_BUILD_MODE=portable`. The gain there depends on the CPU. The
same machine held to lower levels with `GGML_REPACK_X86_LEVEL`, so these are not timings
of such CPUs ("compact" is Q4_K including the vocabulary table):

| Kernels | PhilBerta Q8_0 | PhilBerta compact | e5-small Q8_0 | e5-small Q4_K |
|---|---|---|---|---|
| AVX-512 VNNI | 38 → 14 | 39 → 14 | 28 → 10 | 33 → 10 |
| AVX-VNNI | 38 → 18 | 39 → 15 | 29 → 14 | 33 → 14 |
| AVX2 only | 37 → 22 | 38 → 16 | 28 → 16 | 33 → 16 |

Matrix products alone, one thread, GMAC/s before → now (IQ4_NL as Q4_0):

| Kernels | Q8_0 | Q4_K | Q4_0 |
|---|---|---|---|
| AVX-512 VNNI | 50 → 130 | 53 → 131 | 40 → 132 |
| AVX-VNNI | 50 → 82 | 53 → 107 | 40 → 80 |
| AVX2 only | 50 → 59 | 53 → 90 | 40 → 58 |

AMX reaches 148 to 249 at Q8_0 and stays the choice where a build has it.

SentencePiece (Unigram) tokenizers no longer look up every length at every position: 0.024
ms per text instead of 0.75 for e5-small, with the same ids on 1,048 texts. The e5
rows above have the new tokenizer in both arms.

More rows for the aligners are in the [guide](docs/word-alignment.md). Loading
UGARIT/grc-alignment takes 0.22 s instead of 0.17 s; its peak memory falls from 614 to
518 MB, because the file is read matrix by matrix.

Tried and dropped: a persistent thread pool changed nothing at 4 threads with any of
four polling levels. Splitting the products into cache-sized blocks saved 7 to 15 % with
one thread and nothing with four, measured before the present kernels.

Output is not bit-identical; the kernels round activations differently. Against F32,
with the layout off and on:

| Model | Measure | Portable, off / on | Native, off / on |
|---|---|---|---|
| multilingual-e5-small Q8_0 | smallest cosine | 0.99976 / 0.99978 | 0.99978 / 0.99978 |
| multilingual-e5-small Q4_K | smallest cosine | 0.98582 / 0.98563 | 0.98569 / 0.98567 |
| granite-embedding-small-english-r2 Q8_0 | smallest cosine | 0.99976 / 0.99973 | 0.99975 / 0.99973 |
| granite-embedding-small-english-r2 Q4_K | smallest cosine | 0.98207 / 0.98207 | 0.98217 / 0.98211 |
| ms-marco-MiniLM-L6-v2 Q8_0 | largest score difference | 0.079 / 0.077 | 0.080 / 0.080 |
| ms-marco-MiniLM-L6-v2 Q4_K | largest score difference | 0.542 / 0.565 | 0.521 / 0.552 |

Alignment error rates move by at most 0.1 points (all three aligners, Q8_0 and compact).
Batches agree with single texts, packed and rectangular. On by default on x86-64; Arm
and WASM were not measured and need `CRISPEMBED_ENCODER_REPACK=1`. F32 files gain from
GELU and attention only. GPU backends are unaffected.

## Word alignment on CPU — 24 December 2026

Shared Linux x86-64 cloud VM (2.1 GHz Xeon), Release build, four threads, 60
French-English pairs of 30 words, both sides, best of three rounds each:

| awesome-align model | Size | Time per pair |
|---|---|---|
| F32 | 597 MB | 31 ms |
| F16 | 300 MB | 30 ms |
| Q8_0 | 160 MB | 33 ms |
| Q4_K | 132 MB | 25 ms |
| PyTorch F32, encoder only, 8 layers | | 44 ms |

Stopping a 12-layer mBERT at layer 8 took 30 ms per pair instead of 46 ms.

## Diacritizer on CPU — 24 December 2026

Shared 4-core Linux VM with AVX2, F32 weights, against ONNX Runtime 1.32 on the
same input (`tools/diacritics/parity.py`). Timings vary with the load of the
machine; read the ratios.

| | Nakdimon 2.0.0 | Ichkil 0.3.0 |
|---|---:|---:|
| Characters compared | 72,354 | 45,553 |
| Characters with another label | 0 | 0 |
| Largest difference of a score | 2.1e-5 | 2.0e-5 |
| Seconds, one thread, engine and ONNX Runtime | 4.6 and 3.8 (10,025 characters) | 7.6 and 2.9 (17,026 characters) |
| Seconds, whole text with windows, engine and the original program | 21.0 and 9.1 (40,000 characters) | 22.5 (36,324 characters) |

The engine was slower than ONNX Runtime by 1.2 to 2.6 times. Four threads help
Ichkil (4.3 s) but not single short texts with Nakdimon (6.7 s).

Changes after that, one thread, the same machine while it did other work, best
of four runs in turn:

| | Before | After |
|---|---:|---:|
| Ichkil `f32`, 12 passages, 2,714 characters | 1.25 s | 0.94 s |
| Ichkil `q8_0`, the same | 1.38 s | 1.00 s |
| Nakdimon, one text in windows, 3,000 characters | 1.64 s | 1.38 s |
| Nakdimon, 30 verses, 2,135 characters | 1.03 s | 0.96 s |

- The eight experts of Ichkil are one wide layer in the file. The scores stay
  within 2.4e-5 of ONNX Runtime and the accuracy on all four panels is the same.
- An exponential function without calls or branches, which compilers compute
  eight values at a time, for the gates and the GELU.

**One thread is the default of the command line, Python and Dart;** Rust asks for a number. 25 short passages took 0.8 s with one
thread, 5.6 s with two, 27 s with three and 40 s with four while other programs
used the four cores, because the threads of ggml wait busily for each other. On an
idle machine four threads had saved less than half of the time.

ONNX Runtime is still 1.1 times (Nakdimon) and 1.7 to 2.3 times (Ichkil) as fast.
Tried and not kept, since the difference was within the noise of about 10 %: tiles
of the recurrent weights, the wide layer in pieces that fit the cache, ggml built
for AVX-512. Nakdimon reads 2.5 MB of recurrent weights for each character, layer
and direction, more than the second cache holds, so memory probably limits it; longer texts run in batches and are twice as fast
for each character that is computed.

Smaller weights, words that differ from F32: Nakdimon `f16` 0 of 2,465; Ichkil
`f16` 0 and `q8_0` 1 of 3,179. The [model card](hf_readmes/ichkil-GGUF.md) counts on
other texts: 3 of 2,641. This is not an accuracy measurement; that is
lane DIA-01.

## PageCleave document splitting on CPU — 23 December 2026

Shared Linux x86-64 cloud VM, Release build, one thread. The CLI took 0.22 to
0.42 s for 12 pages at 150 dpi with known text, including model load and PNG
decoding. The parity run needed 4.9 s for 1,140 generated pages with two models.

## WASM matrix products (`CRISPEMBED_WASM_MATMUL`, default off) — 23 December 2026

One thread, emsdk 6.0.2, shared 4-core Linux machine, so read the ratios. Time per
1000 products in ns with `tests/wasm-matmul` in Node:

| weights | rows × columns × length | ggml | kernel |
|---|---|---:|---:|
| Q8_0 | 1536 × 64 × 384 | 241 | 113 |
| Q8_0 | 384 × 32 × 1536 | 160 | 74 |
| Q8_0 | 512 × 3 × 512 | 163 | 93 |
| Q8_0 | 2048 × 2 × 512 | 161 | 130 |
| Q8_0 | 512 × 1 × 512 | 160 | 137 |
| F32 | 512 × 512 × 32 | 369 | 141 |
| F32 | 256 × 256 × 256 | 180 | 94 |

multilingual-e5-small Q8_0, 36 German passages in Chromium, median of 6 runs:
5.9 s before, 3.5 s with the gate (1.7×). With the gate unset or `0` all
vectors are bit-identical to the previous build. With the gate they are not:
smallest cosine to the previous build 0.99995. Mean cosine to the original F32
model is 0.99626 before and 0.99628 with it; the nearest neighbour agrees with
F32 for 35 and 34 of 36 passages. One model and 36 texts do not settle a new
default, so the gate stays off.

## PP-OCRv6 tilted pages and Vulkan GPU defaults — 15 December 2026

Windows laptop, RTX A1000 (4 GB) via Vulkan beside an integrated GPU, 13
benchmark pages (7 synthetic, 6 real scans), cleanup on, 4 threads. Tiny, CER:

| arm | photo | skewed_scan | synthetic EN | synthetic DE | real DE | real EN | median s/page Vulkan / CPU |
|---|---|---|---|---|---|---|---|
| before (v0.17.21) | 0.691 | 0.651 | 0.348 | 0.271 | 0.082 | 0.049 | 2.98 / 5.47 |
| rotated boxes only | 0.460 | 0.529 | 0.230 | 0.247 | 0.084 | 0.048 | 3.22 / 4.99 |
| deskew only | 0.001 | 0.000 | 0.003 | 0.141 | 0.084 | 0.049 | 3.92 / 5.51 |
| both (default) | 0.000 | 0.000 | 0.000 | 0.141 | 0.077 | 0.048 | 4.65 / 6.31 |

Real-scan CER is the Vulkan run. Vulkan and CPU match on every synthetic page
and differ by at most 0.004 on a real scan. The remaining synthetic DE error is
the two-column page (0.693, reading order). Small, before and after: photo
0.931 -> 0.000, skewed_scan 0.856 -> 0.000, synthetic EN 0.465 -> 0.000, 12.1
-> 14.6 s/page. Medium (4 pages): photo 0.938 -> 0.000, skewed_scan 0.942 ->
0.000, about 100 s/page. Deskew costs about 1 s/page.

Detector on GPU vs CPU on Vulkan: PP-OCRv6 tiny and small give identical
per-page CER, tiny 4.65 vs 4.80 s/page, small 14.6 vs 13.2. DBNet + Tesseract
3.17 vs 2.69 s/page, mean CER 0.197 both, at most 0.002 apart per page. CPU
stays the default for both. LightOnOCR 1B q4_k, 5 pages: GPU 19.0 vs CPU 211.6
s/page, same per-page CER, 4 of 5 pages byte-identical; GPU is now the default
on discrete Vulkan. DBNet + Tesseract with the rotated boxes: mean synthetic DE
CER 0.205 -> 0.197, the two-column page 0.681 -> 0.642, other pages unchanged.

## PaddleOCR-VL-1.8 CPU (hosted, 4 threads) — 3 December 2026

Warm median per request, native vs original PyTorch F32 on the same runner,
run 47174665297 (`original` arm; the published profile default adds 2–6 %
for EXACT_OPS). Output identical to the original on all cases.

| case | native F32 s | original F32 s | native F16 s |
| --- | ---: | ---: | ---: |
| fox | 5.84 | 4.85 | 16.86 |
| german-line | 4.59 | 3.78 | 12.91 |
| japanese-print | 7.13 | 6.59 | 17.59 |
| fraktur-strip | 11.85 | 13.05 | 19.01 |
| formula | 5.24 | 4.38 | 14.23 |

F16 is 2.5–3.2× slower than F32 on this CPU backend (no fast F16 matmul);
quantized variants are not yet qualified. TODO: GPU/Metal timings and
Q8_0/Q4_K quality against the frozen F32 reference.

## PP-OCR CTC probability measurements — 3 December 2026

Frozen tiny CPU scalar/accepted-graph line and scalar/fused3-region authored and
42-region receipt cases preserve all original/OFF/ON text, logits and decisions.
Against unchanged original CTC on the same native logits, maximum mean-score
error is2.9760049435889613e-7 and selected-emission error3.5776681517329934e-7
(fixed1e-6 maxima). Authored CER/WER remain0/0; receipt remains
0.022113022113022112/0.17142857142857143. The fused42-region receipt uses only
the existing diagnostic cap64 alternate, not the production default8 boundary.
These are numerical observations, not calibration or latency improvements.
[Capture47040850801](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47040850801)
remains failed at a later harness image-load control. The authenticated singleton
retained-native continuation47045893823 subsequently passed its mandatory gate
and the three remaining controls. This does not relabel the first run. Preserve
that distinction and the
[source-bound limits](docs/validation/ppocrv6-confidence-20261203/README.md).

## MoGe-3 supported-profile Apple execution — 3 December 2026

Pinned ViT-L FP32/1,200 tokens/256×192 on actual MPS completes0/1/3 refinement
steps. Observed sequential forward-plus-camera times are6.478/28.120/29.216s; shared warmup
and kernel caches prevent interpreting them as a speed comparison. MPS driver
allocations after each are2,323,693,568/3,372,105,728/3,437,461,504B; process
peak RSS3,264,217,088B. All49,152 pixels have supported positive finite depth.
Camera least-squares is CPU. The
[source-bound report](tests/results/moge3/apple-supported-profile-20261203.json)
retains weights/source/input/camera identities and limits. These are bounded
third-party complete-model measurements, not native ggml/Metal performance,
original-source parity, broader quality or improved reconstruction. The earlier
64-token profile is smoke-only, below the checkpoint range.

## PP-OCRv6 Vulkan recognition (24 November 2026)

Five generated German and English line crops were checked against their
transcriptions with the packaged head-only Q8 tiny, small and medium weights. The
Windows probe compiled the recognizer from source and linked the same GGML
libraries as the v0.17.20 runtime. Single-crop tests used native line widths.
Batch tests used production width bucketing and ran each crop twice through
the same call, in fused groups of two and four.

| Backend | Tiny single | Small single | Medium single | Tiny batch | Small batch | Medium batch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU scalar | 5/5 | 5/5 | 5/5 | — | — | — |
| CPU GGML | 5/5 | 5/5 | 5/5 | — | — | — |
| Vulkan, RTX A1000 Laptop | 5/5 | 5/5 | 5/5 | 10/10 | 10/10 | 10/10 |
| Vulkan, Iris Xe | 5/5 | 5/5 | 5/5 | 10/10 | 10/10 | 10/10 |

The RTX A1000 also passed 25/25 outputs each for tiny and small with five
repetitions and a fused group of eight at the default batch limit.

Median single-crop GPU graph execution was 18.0 ms tiny and 52.3 ms small on
the RTX A1000 and 33.8 ms tiny and 82.3 ms small on the Iris Xe. These
measurements cover graph execution and exclude graph construction, readback,
CPU decoding and page detection.

The first four values of the first line's stage 3 tensor were within 0.002
of GGML CPU on the original scheduled Vulkan path. Stage 4 values diverged
by 12 to 21. Disabling Vulkan graph reordering restored all five tiny
transcriptions. Disabling FP16, cooperative matrices or kernel fusion
individually did not restore them. The recognizer uses ordered allocation
on Vulkan without changing process-wide GPU settings. Batched depthwise
convolution uses the direct Vulkan kernel because Vulkan rejects the
fourth-dimension broadcast in the generic depthwise matrix product.
[Pinned GGML Vulkan backend](https://github.com/CrispStrobe/ggml/blob/3a27b6c665b191cb230be367db5c52d81dd3e2ac/src/ggml-vulkan/ggml-vulkan.cpp).

## Native spaCy transformer pipeline (fr_dep_news_trf, 18 November 2026)

Hosted runners, exact against original spaCy in all 48 configurations; best
native vs best PyTorch tokens/s (native includes model load): Linux x86-64
sentences 430 vs 235, documents 420 vs 476; Linux arm64 sentences 314 vs 267,
documents 284 vs 568; macOS arm64 sentences 204 vs 206, documents 257 vs 376.
Fused graph is the default; avoid BLAS with several ggml threads.
[Details](docs/validation/native-spacy-trf-20261118/README.md).

## Native spaCy ggml engine and precisions (18 November 2026, macOS arm64 dev build)

Long document of 835 tokens (60 development texts joined), warm, through the
Python ctypes harness; decoded agreement against original spaCy 3.8.18.
Details and receipts: [audit](docs/validation/native-spacy-ggml-20261118/README.md).

| Configuration | GGUF | Decoded vs oracle | tok/s |
| --- | ---: | --- | ---: |
| scalar F32 (default, unchanged) | 7.38 MB | 60/60 exact | 1,375 |
| ggml F32, 1 thread | 7.38 MB | 60/60 exact | 3,968 |
| ggml F32 + SGEMM build, 1 thread | 7.38 MB | 60/60 exact | 8,900 |
| ggml F16, 1 thread | 3.72 MB | 60/60 exact | 4,116 |
| ggml Q8_0 | 2.01 MB | 53/60 (rejected) | 8,381 |

Scalar time was ~95% in the strict-order scalar affine. With SGEMM, extra
threads slow this small model on macOS (t4 6,293 tok/s).

Larger corpus (1,776 UD German GSD sentences, 28,139 tokens; long document
≤1,800 tokens), exact decoded agreement with original spaCy:

| Configuration | macOS arm64 tok/s | Linux AVX2 tok/s | Exact |
| --- | ---: | ---: | --- |
| scalar F32 (`CRISPEMBED_SPACY_GGML=0`) | 2,270 | 1,530 | 1,776/1,776 |
| ggml F32 + SGEMM (default since 18 Nov) | 14,343 | 10,689 | 1,776/1,776 |
| ggml F32 + SGEMM, 4 threads | — | 12,560 | 1,776/1,776 |
| ggml F16 + `CRISPEMBED_SPACY_GGML_UPCAST` | 14,294 | 10,746 | 1,773/1,776 |
| ggml F16 dot products | 8,819 | 7,384 | 1,773/1,776 |

Opt-in NER adds 31% to analysis time with the default engine (macOS). Linux
host: AMD EPYC 9V74, GCC 15.2, hosted runner; single-run diagnostics.

## Native spaCy W7 ARM64 component sample (18 November 2026)

[Real Mac44262399612](https://github.com/CrispStrobe/CrispEmbed/actions/runs/44262399612),
source`1d4f433a`, records an Apple M1 ARM64 guest, Apple clang17/Xcode16.4 and
the exact accepted F32 model. After three warmups,25 context/open/analyze/copy/
free pairs on one authored operational input have a151.122 ms median. Maximum
sampled post-warmup RSS growth is11,304,960 bytes under the unchanged32MiB bound;
descriptor counts start/end at11. This short component sample is neither a
general leak proof nor a cross-host Linux/app speed comparison.

The [quantization assessment](docs/validation/native-spacy-w7-20261118/owner-execution/results.json)
records F16=3,699,456 bytes, Q8_0=1,980,480 and mixed protected Q4_0=1,676,608,
against accepted F32=7,383,104. All three candidates fail unchanged numerical
gates; Q8/Q4 also change discrete outputs. Their private alternate loader expands
compressed storage into F32 and retains compressed buffers. It is not an
accelerated quantized compute path, and these sizes establish no accepted speed,
resident-memory or grammar improvement. Accepted F32 remains unchanged.

## Native spaCy W7 retained resource observations (18 November 2026)

The source-bound [Python audit](docs/validation/native-spacy-w7-20261118/completion-20261118/python-package-audit.json)
verifies three enabled processes, each with eight panel calls, one warmup and
25 measured ownership cycles. All 102 context/document pairs are freed. Each
process records maximum sampled post-warmup RSS growth of 102,400 bytes against
the unchanged 33,554,432-byte budget; final open descriptors stay at three.
These finite post-free samples do not prove general absence of leaks.

The [paired Dart result](https://github.com/CrispStrobe/quds_office_suite/blob/ef22a83b6aef4aa4383f14415c42c7aba67f4873/docs/validation/native-spacy-w7-20261118/completion-20261118/dart-audit.json)
retains 380.894 ms startup and 5.279 ms shutdown in its corrected-source run.
Its external process duration is 2.4864 seconds. These historical observations
are diagnostic, not a speed comparison, UI measurement or physical-cancellation
latency claim. The current closure audits retained bytes and performs no new
benchmark. Scope is the preserved Linux x86-64/AVX2, de-DE, CPU/F32 binary and
six pinned external dependencies; other hosts and devices are unqualified.

## Worksheet cleanup and binary PDF (15 November 2026)

The subsequent ruled-photo mode 2 corrects position-dependent line tilt with a
single projective warp. Independent camera/shear-grid controls measure output
horizontal/vertical 90th-percentile angles of 0/0, 0/0 and 0.147/0 degrees;
three negative/no-op controls retain their original frame. The synthetic detector
is OpenCV; production uses only native C++ and analysis bounded to 1200 pixels.
This is a ruled-photo geometry screen, not OCR or arbitrary curved-page
qualification. Ordinary consensus mode 1 and the previous parameter ABI remain.

Focused candidate components at `6ffeaa41d`, linked to unchanged released 0.17.19
components, replay six private photographic worksheets. Legacy opt-outs reproduce
every released prepared pixel. Matched Otsu cleanup reduces the PDF from 688,307
released bytes to 175,650 bytes with intact thin answer rules; the worksheet
Sauvola recipe produces 186,108 bytes. Every PDF raster independently decodes to
the prepared pixels, with six 1-bit candidate images versus six 8-bit RGB legacy
images. Input content remains private and is not a public accuracy corpus.

Under changing heavy host load, the worksheet recipe's decode/cleanup/PNG/PDF
stages sum to 1.361 seconds for six pages; cleanup sums to 0.585 seconds using
per-page medians of three repeats. Sequential legacy/fixed Otsu stage sums are
12.397/5.331 seconds, but cold-start and load differences prevent a controlled
speedup claim. This component replay does not qualify a full app/release or OCR
CER/WER. Hosted full builds and independent platform qualification remain open.

## Reviewed PDF export qualification (9 November 2026)

The final immutable [writer source `9c44a69`](tests/results/ocr-render/writer-9c44a69.json)
passes its bounded-writer, scalar-copy/BMP-search and archival component job.
The same 11-page, 2048 by 2048 random-RGB fixture produces 138,448,604 bytes
under the 256 MiB ceiling in 10.48 seconds (10.08 user, 0.35 system), using
59,128 KiB maximum RSS and no swaps. All pages retain physical sizes and text;
first/last pixels and four-reader text are independently checked. Thirteen
PDF/A-2b positives pass veraPDF; both damaged controls fail. Ten production
Rust writer contracts and the separate large case pass. The complete
65,542-scalar two-page font-subset case also passes. This is hosted component
evidence, without a mobile peak-memory, 5,000-page or full-application claim.

The separate strict reader-limit diagnostic keeps the original supplementary
search and dense single-page assertions. General bidi remains disabled.
At [reflection source `9cc9e10`](tests/results/ocr-render/strategies-9cc9e10.json),
all 84 variants preserve pixels/text bounds and pass PDF/A-2b, but no strategy
passes all twelve logical extraction/search fixtures. Document reading
direction improves selected PDFium runs while reflected advances worsen
other readers. These differences are not production performance gains.

Source-specific [f06ea90](tests/results/ocr-render/readers-f06ea90.json) and
[ef8ab9a](tests/results/ocr-render/readers-ef8ab9a.json) each pass 59 native
checks, 16 independent PDF/A-2b positives and two negative controls. Both keep
eleven exact logical ActualText sequences. Their reader matches remain
unequal: MuPDF 9/11 then 10/11, pypdf 11/11, Poppler CLI 2/11, PDFium 1/11.
Poppler raw word coordinates are retained separately and do not replace the
failed CLI output. Neither source qualifies general bidi export.

The writer source `2111db64` bounds output slices at 64 KiB and allows an
explicit 4 KiB..2 GiB file limit while retaining page/input/image ceilings.
Object bodies leave memory as they are emitted; the whole PDF is not retained.
The [hosted writer receipt](tests/results/ocr-render/writer-2111db6.json) records
an 11-page, 138,448,604-byte PDF under a 256 MiB ceiling, using 2048 by 2048
seeded random RGB source pages. Export takes 7.84 seconds (6.81 user, 0.25
system), with 59,312 KiB maximum resident memory and no swaps. All page sizes
and text survive independent parsing; first/last decoded and rendered pixels
match exactly. All thirteen positive PDFs pass veraPDF PDF/A-2b and both
damaged controls fail. This is one hosted fixture, not a mobile timing,
5,000-page throughput or universal peak-memory guarantee. Overall qualification
still fails the separately retained reader-limit assertions.

At the same source, bidi exact logical extraction improves to MuPDF 11/11 and
pypdf 11/11; Poppler CLI 2/11 and PDFium 1/11 remain inadequate for enabling
the option. Ordinary supplementary text copies correctly in four readers,
but PDFium's complete emoji search fails in five streamed fixtures. The dense
single-page CID test places all 65,542 scalars in the PDF; Poppler returns the
exact first 50,000 before its font transition. The original failure and
source-based tiny-character guard diagnosis remain preserved. A separate
two-page CID test keeps the entire ground truth and crosses the font boundary
within page 2; it isolates subset correctness without changing PDF text.

At the [initial baseline](tests/results/ocr-render/baseline-87357610.json), five
two-page archival cases (RGB, grayscale, alpha, JPEG, text-only) retain zero pixel
difference against standard export, and all 51 native checks pass. The first two
RTL cases fail all three independent extractors; the third crashes an in-process
reader. No conformance result exists for that source because its missing-case
precondition stopped before veraPDF. Corrected logical mapping, isolated-reader
and independent conformance gates remain pending.

Whole-document ceilings of 5,000 pages, 128 MiB output and 16 MiB input
text/geometry bound accumulation. They are not measured native throughput or
peak-memory results; a source image's separate decode/compression buffers still
contribute to peak memory. Workspace history scaling does not qualify PDF
export scaling. Selection geometry remains estimated within OCR regions rather
than recovered typography. See [the protocol](docs/ocr-reviewed-pdf.md).

## OCR engines on GPU: DeepSeek-OCR2 and Unlimited-OCR-2 (20 November 2026, Kaggle T4 + CPU)

Kaggle `ocr-gpu-readiness` at 7f2d17de, three reviewed realistic documents (inventory-table,
two-column-page, historical-receipt; same PNGs as the OvisOCR2 receipts), cap 1024, 4 threads
([deepseek-uocr2-20261120.json](tests/results/ocr-gpu-readiness/deepseek-uocr2-20261120.json)).
Unlimited-OCR-2 (`uocr2`, F16, FAST decoder, tiles) also ran the four trial pages whose original model
IDs and text are frozen in `tests/results/unlimited-ocr2/trial.json`. A P100 was requested and Kaggle
served a Tesla T4 (sm_75) again. The `cpu` arm on the GPU host is the same CUDA binary with the CPU
backend. LightOn2/3-1B and MiniCPM-OCR are from the 12 November run
([readiness.json](tests/results/ocr-gpu-readiness/readiness.json)).

| engine | device | s/page (3 docs) | vision s | prefill s | decode s | decode tok/s | IDs/text vs Kaggle CPU | max confidence drift |
|---|---|---|---|---|---|---|---|---|
| DeepSeek-OCR2 Q4_K | T4 CUDA | **5.5** | 1.93 | 0.11 | 2.70 | 146 | 1/3 exact (diverges at IDs 551, 25) | 0.18 (common prefix) |
| DeepSeek-OCR2 Q4_K | T4 host CPU | 53.3 | 23.5 | 3.85 | 25.0 | 17.2 | 1/3 exact (229, 78) | 0.15 |
| DeepSeek-OCR2 Q4_K | Kaggle CPU | 55.2 | 26.1 | 4.18 | 23.8 | 18.2 | reference | |
| Unlimited-OCR-2 F16 | T4 CUDA | **12.1** | 1.57 | 0.23 | 9.80 | 53 | 3/3 exact | 3.0e-3 |
| Unlimited-OCR-2 F16, `FUSED_STEP=1` | T4 CUDA | **10.1** | 1.60 | 0.24 | 7.81 | 68 | 3/3 exact | 3.0e-3 (bit-identical to unfused) |
| Unlimited-OCR-2 F16 | T4 host CPU | 83.1 | 17.6 | 8.17 | 54.0 | 10.2 | 3/3 exact | 1.4e-3 |
| Unlimited-OCR-2 F16 | Kaggle CPU | 91.9 | 21.2 | 9.27 | 57.4 | 9.7 | reference | |

Unlimited-OCR-2 trial pages (tiled, 754 tokens over four pages): 12.6 s/page on T4 (12.2 fused) versus
154-187 s/page on CPU. All 24 trial runs (CPU, T4 host CPU and T4 CUDA; fused and unfused) match the
original IDs, text and EOS. The largest CUDA confidence drift is 9.5e-3 on the receipt page. For tiled
pages the stage columns miss the tile vision, so use s/page.

Ops left on the CPU on CUDA (`GGML_SCHED_DEBUG=2`, inventory-table, 8 tokens):

| engine | CPU nodes / CUDA nodes | CPU splits | CPU ops |
|---|---|---|---|
| DeepSeek-OCR2 | 55 / 4,533 | 30 | RMS_NORM 24, CONT 9, NORM 6, IM2COL 5, MUL_MAT 5, ADD 4, MUL 2 (`patch_out`) |
| Unlimited-OCR-2 | 40 / 7,891 | 123 (35 fused) | CONT 9, RMS_NORM 8, NORM 7, IM2COL 5, MUL_MAT 5, ADD 4, MUL 2 |
| LightOn2/3-1B (12 Nov) | 1 / 6,306 | 1 | RMS_NORM 1 |
| MiniCPM-OCR (12 Nov) | no ggml graphs | | the whole engine runs on the CPU; CUDA is not faster |

DeepSeek-OCR2 Q4_K is not device-exact: the two longer pages diverge between CUDA and the host CPU at
the same token positions as on 12 November, and also between two Kaggle CPU hosts. Its confidence
differs by up to 0.18 at identical IDs. Unlimited-OCR-2 F16 is exact on every device. Builds:
CUDA 111 s (288/333 ccache hits), CPU 95 s (146/191).

## OvisOCR2 on GPU — `CRISPEMBED_QWEN35_OCR_GPU` (11 November 2026, Kaggle T4)

Kaggle `ovisocr2-gpu-bench` at f30a567f, Tesla T4 (sm_75), F16 GGUF, the three reviewed realistic
documents (1,753 frozen tokens), cap 1024
([ovisocr2-gpu-bench.json](tests/results/qwen35-ocr/ovisocr2-gpu-bench.json)). Ground truth is the
frozen CPU first-F16 receipt. With `CRISPEMBED_QWEN35_OCR_GPU_LOG=1` the scheduler places every node
on CUDA0, with one split per graph: vision 732/732, prefill 1,324/1,324, decode 1,324/1,324. There
are zero CPU fallbacks; 238 matrices are device-resident.

| arm | inventory s (174 tok) | two-column s (697) | receipt s (882) | end-to-end tok/s | IDs/text/stop vs CPU | max confidence drift |
|---|---|---|---|---|---|---|
| GPU (T4) | **2.68** | **10.0** | **12.6** | 65-70 | exact 3/3 | 1.49e-3 |
| GPU, second process (warm) | 2.78 | 10.2 | 12.9 | 62-68 | exact 3/3 | 1.49e-3 |
| ggml-op graphs on CPU (same host, 4 threads) | 29.4 | 80.3 | 97.3 | 5.9-9.1 | exact 3/3 | 6.8e-5 |
| CPU default (graph decoder, `native`) | 32.3 | | | 5.4 | exact | 6.6e-7 |
| CPU before 11 November (`decoder_cpu`, first bench run) | 675 | | | 0.26 | exact | 5.7e-6 |

The recognition call excludes the 2.3 s model init. Stage profile on T4 (`test-qwen35-profile`, cap 512):

- vision 0.18-0.25 s and prefill 0.20-0.21 s per page;
- decode **11.2 ms/token (89 tok/s)**;
- host selection 2.5 ms/token, the softmax/argmax over 248,320 logits after their download.

Hosted eleven-case check of the same graphs on the CPU backend (ubuntu-24.04, 2 threads, run
43119710108): 11/11 cases and 1,841 tokens have exact IDs/text/EOS, with maximum drift 9.09e-5. The
historical receipt takes 77.6 s, versus 125.7 s for the graph-decoder default
([ovisocr2-ggml-ops-quality.json](tests/results/qwen35-ocr/ovisocr2-ggml-ops-quality.json)).

Per page the GPU is 12x the new CPU default on the same host and about 250x the old one. The GPU
confidence drift (1.49e-3) is larger than on any CPU path, while IDs and text stay exact; see PLAN.
The CUDA build had a cold ccache (0/193 hits, 1,473-1,563 s).

## OvisOCR2 / Qwen3.5-OCR CPU defaults after the 11 November flip

The default is now the graph decoder with `native` matmul plus threaded vision attention
(`=0` on either gate restores the old path). The measured speed is the `native` row of the table
below: 34 s / 88-92 s / 101-108 s per page on Kaggle 4 vCPU, versus 730 s / >2,600 s / >3,600 s before.

| check (hosted ubuntu-24.04, 2 threads) | cases | tokens | IDs/text/EOS | max confidence drift vs frozen `decoder_cpu` |
|---|---|---|---|---|
| graph `native` (default) | 11/11 | 1,841 | exact | 8.434e-6 |
| graph `f32` | 11/11 | 1,841 | exact | 7.271e-6 |

On hosted runners the eleven-case lane takes 125.7 s for the historical receipt (graph `native`).
The frozen first-F16 run took 1,376 s.

LightOnOCR-3-0.8B (Qwen3.5-OCR, same engine), Kaggle CPU, 4 threads, cap 512
([lighton08-graph-ab.json](tests/results/qwen35-ocr/lighton08-graph-ab.json)):

| arm | inventory s (248 tok) | two-column s (512, cap) | receipt s (473) | decode ms/token | vs old default |
|---|---|---|---|---|---|
| old default (`=0` both) | 955 | 2,179 | 1,804 | 3,665-4,111 | ground truth |
| threaded vision only | 936 | | | 3,700 | bit-identical |
| graph `f32` | 69 | 125 | 116 | 195-197 | IDs/text/stop exact; drift ≤ 7.5e-6 |
| graph `native` (default) | **47** | **88** | **84** | **112-116** | IDs/text/stop exact; drift ≤ 5.6e-6 |

## OvisOCR2 CPU speed gates — 11 November 2026 (Kaggle CPU, Xeon 2.2 GHz x4, F16 GGUF)

Kaggle `crispembed-ovisocr2-speed-ab` (version 4, receipt
[ovisocr2-graph-speed-ab.json](tests/results/qwen35-ocr/ovisocr2-graph-speed-ab.json)) on the
three reviewed realistic documents (1,753 frozen tokens), 4 threads, portable build.
Ground truth: the frozen first-F16 receipt.

Profile of the default path (inventory-table, 174 tokens): vision 25.5 s, prefill 13.4 s,
decode 691 s (**3,994 ms/token, 0.25 tok/s**). Decode was 95% weight materialization:
`decoder_cpu` converts every F16 matrix to F32 on every token (the 25 October profile:
11.1 of 11.7 s per 8 tokens in `project_materialize`). Vision was dominated by the
single-threaded scalar attention loop. The same decoder in MiniCPM-OCR already ran on
`graph_kv_decoder` (149-177 ms/token on this host class).

| arm | inventory s (174 tok) | two-column s (697) | receipt s (882) | vision s | prefill s | decode ms/token (tok/s) | peak RSS | IDs/text vs frozen |
|---|---|---|---|---|---|---|---|---|
| default | 730 | (>2,600 est.) | (>3,600, frozen-guard replay) | 25.5 | 13.4 | 3,994 (0.25) | 3.47 GB | exact |
| `VISION_THREADED_ATTN` | 716 | | | 8.3 | 13.4 | 4,012 | 3.47 GB | exact; confidences **bit-identical** to default (2 and 4 threads) |
| + `QWEN35_OCR_GRAPH_DECODER`, matmul `f32` | **38** | 122-131 | 146-163 | 8.5 | 4.4 | 143 (7.0) | 5.0 GB | exact 3/3; max confidence diff 2.49e-4 |
| + graph decoder, matmul `native` | **34** | 88-92 | 101-108 | 8.4 | 10.9 | 84 (11.9) | 3.42 GB | exact 3/3; max confidence diff 2.49e-4 |

- Per page the graph decoder is 19-21x faster on this host; the historical receipt drops
  from more than 3,600 s to 101-163 s. The hosted reference (frozen receipt, EPYC, 2 threads)
  was 1,376 s for that page.
- On Kaggle the default path is not bit-exact to the hosted frozen confidences either
  (max 1.13e-6 at 2 and 4 threads, IDs exact), so cross-host confidence equality is not a
  property of the default path. The graph decoder changes summation order (ggml matmul and
  softmax), so its confidences differ by up to 2.49e-4 while all 1,753 IDs and texts match.
- Comparison with other engines on the same Kaggle 4 vCPU class (existing receipts):
  MiniCPM-OCR recommended config 149-177 ms/token, 28-222 s/page
  ([bench-graph-v2](tests/results/minicpm-ocr/bench-graph-v2.json)); Unlimited-OCR-2 table
  page 174 s ([vision-speed](tests/results/unlimited-ocr2/vision-speed.json)). OvisOCR2 with
  the graph decoder (84-143 ms/token, 34-163 s/page) is now in the same range or faster.
- GPU: see the next section (`CRISPEMBED_QWEN35_OCR_GPU`, standard-ggml-op graphs).

## Explicit phone-photo API (9 November 2026, hosted synthetic CPU panel)

[Run 42590335637](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42590335637)
tests the `fde19180` tree with independent Tesseract 5.3.4. The full
[source-hashed report](tests/results/ocr-phone-photo/quality-fde19180.json)
retains every arm and decoded text. Public API CER changes from 0 to 0 on aligned
text, 0.026971 to 0 at 4.2 degrees clockwise, 0.020747 to 0 at 6.7 degrees
counterclockwise with shadow, and 0.124481 to 0 at 10 degrees with shadow.
The shadow recipe includes existing background whitening: public deskew-only
CER is 0.663900 and 0.775934 respectively, so rotation alone is not qualified.

On perspective plus shadow, raw CER 0.145228 becomes 0.012448 through the public
API. The internal projective and legacy arms measure 0.004149 and 0.008299;
the public API is slightly worse on this fixture and passes the unchanged
declared tolerance. Its inclusive pixel geometry produces 1315 by 1777 pixels,
versus 1314 by 1776 internally. Do not substitute the internal result for the
public API or tune the geometry to this synthetic document. No representative
camera corpus, physical device or native recognition model is qualified.

## Phone-photo geometry (9 November 2026, bounded synthetic CPU panel)

The source-hashed [five-case receipt](tests/results/ocr-phone-photo/quality-v1.json)
records real native geometry and independent Tesseract CER/WER. Corrected skew
cases are exact after shadow normalization; perspective CER is 0.00415 versus
0.00830 for legacy quad sampling and 0.14523 on raw input. Geometry-ramp MAE is
0.283081/255 versus 11.1119/255. Native preparation timing in the receipt includes
test-driver decoding and duplicate angle observation; it is diagnostic and must
not be described as an isolated detector benchmark. The bounded detector analyzes
at most 1200 pixels on the long side and retains full-resolution output.
Initial shadowed deskew-only harm remains in the [negative receipt](tests/results/ocr-phone-photo/initial-deskew-only.json).
No physical device, representative camera corpus or native recognition model is
qualified; gates stay disabled by default. [Protocol](docs/ocr-phone-photo.md).

## MinerU full native document route at the shipped default (7 November 2026, hosted x86 CPU, portable, 4 threads)

Run 42370991098, F16 GGUF, gate unset: 8/8 cases identical to `two_step_extract`; per-case
wall time Python helper vs native route (s): formula 257.8/258.5, table 279.4/278.8,
receipt 345.3/345.8, german 682.1/684.4, japanese 286.8/283.7, arabic 257.8/257.5,
layout-page 385.5/386.7, layout-rot90 520.7/518.7 — equal within noise (inference dominates).
Quantized GGUFs keep the basic route unless `=1` (Q8/Q4: 6/8 vs original).

## Issue 71 stream: grain no longer blocks propagation (5 November 2026, Apple M1 Metal, `fix/inpaint-stream-grain`)

Author-reported [PR162](https://github.com/CrispStrobe/CrispEmbed/pull/162)
measurements at `23f4ad05ad7f689122edd8e586ee3a343de53f57`, baseline
`17c96639a5507c4cee51898b9eeb05ad58d2ebdc`. These model-backed measurements
were not independently replayed during integration; the PR supplies screenshots
but no archived machine-readable A/B report. Model-free hosted contracts are
separate evidence. The allowance below is applied to each cell's average absolute
RGB residual; it is not a per-pixel error bound.

Same harness and settings as "Issue 71 video stream with temporal consistency" (MI-GAN512 F16, `--gpu-backend auto`,
`--inpaint-temporal 15`, `CRISPEMBED_INPAINT_GRAPH=1 CRISPEMBED_INPAINT_FAST=1`). v0.17.14's pixel-residual guard
counted half of all per-pixel change, so normal grain (~3 levels per pixel between clean frames of the static clip)
exceeded propagation's 1.5 limit on every frame. The guard now counts only the excess over 6 levels.

| Clip | Build | PSNR in mask | Full frame | Flicker | Propagated / reused / engine frames |
| --- | --- | ---: | ---: | ---: | --- |
| Static shot (100) | v0.17.14 (`17c96639`) | 27.15 dB | 41.70 dB | 3.27 | 0.0% / 98.4% / 1 |
| Static shot (100) | this fix | 34.57 dB | 43.84 dB | 3.19 | 49.2% / 50.8% / 0 |
| Moving shot (180) | v0.17.14 | 29.29 dB | 45.38 dB | 3.30 | 22.9% / 23.8% / 56 |
| Moving shot (180) | this fix | 29.28 dB | 45.38 dB | 3.32 | 22.9% / 24.8% / 55 |

On par on the moving shot; the static shot is back to the pre-v0.17.14 result. Real film clip (241 frames, no ground
truth): 171 engine frames, 0% propagated (the subtitle never leaves the shot), unchanged in practice.

## LightOn4B BF16 CPU original capture — 5 November 2026

On one admitted Kaggle CPU worker, the original BF16 model generated 177 tokens
including EOS in 567.890 seconds for the frozen form request. Parameter bytes were
9,078,531,072. Measured process high-water RSS was 9,908,559,872 bytes (9.228
GiB); worker cgroup peak was 19,794,493,440 bytes (18.435 GiB), including page
cache and other worker memory. This is one observed request, not an upper bound,
benchmark or native/quantized speed result. [The review](tests/results/qwen35-ocr/lightonocr3-4b-bf16-cpu-capture-review.json)
records the exact source, scope and remaining checks.

## LightOn4B conversion measurements — 4–5 November 2026

The reviewed Kaggle CPU run produced a 9,757,493,600-byte F32-vision/F16
baseline, a 5,815,503,232-byte Q8_0 candidate and a 4,030,957,952-byte Q4_K
candidate. Recorded command durations were 284.095 seconds for conversion,
60.472 seconds for Q8_0 and 530.588 seconds for Q4_K; these exclude other
preparation, verification and upload work and are not inference benchmarks.
See the [conversion review](tests/results/qwen35-ocr/lightonocr3-4b-kaggle-conversion-review.json)
for exact hashes, source, environment warning and readback scope. No native
latency, memory, decoded output or OCR-quality measurements were made.

## LightOn3 complete CPU cache+epsilon panel —4 November2026

[All6 cases×2 precisions](tests/results/lightonocr3-1b/cache-ab-v1/full-review-41905258340.json)
pass original full-position and independent decoded parity. Corrected F32/F16
minimum final cosines0.9999999997710214/0.9999999998239979; largest max errors
0.0004940032958984375/0.0004277229309082031. All1134 full151936-wide corrected rows
are finite/complete, all12 free outputs exact. Cache0 old-path and cache1 prefill
bytes replay exactly. The complete protocol uses72 native calls (12 imported,
60 new), zero new original forwards, unchanged model bytes/cap128 and unchanged
strict budgets. Strict432/1842 failures and8 capped outputs remain. Both gates
stay default-off; no speed, annotated benchmark, all-document/EOS or publication
claim follows. Earlier epsilon-only decoded failure remains preserved.

## LightOn3 cache precision, complete first case —4 November2026

[Reused10 +new2 native calls](tests/results/lightonocr3-1b/cache-ab-v1/completed-first-review-41901879295.json)
prove the same binary/source and retain every original receipt. F32 cache restores
both F32/F16 form-transcription free outputs, including the prior language change.
Minimum cosines0.999999999939971/0.9999999999249204; step6 max errors
0.0129647255→0.0001430511 and0.0133957267→0.0001006126. Original2918-minus3377
margin0.0024375916 had reversed to-0.0006361008 at old-cache F16; the corrected
path gives0.0024681091. No weight bytes changed. Strict28/38 failures and the
original128-token cap remain. The other5 cases run separately; no full-panel,
default, annotated-quality or speed claim follows from this first result.

## Complete MinerU and LightOn epsilon verdicts —4 November2026

MinerU's [8-case panel](tests/results/mineru2605/aligned-panel-20261104/eight-case-review.json)
passes all32 numerical arms/6192 full-vocabulary positions. Per-format worst
cosines F32/F16/Q8/Q4-mix are0.9999999999678552/0.9999999999673693/
0.9985343305283868/0.9902117584412018. F32/F16 free outputs match8/8; Q8/Q4 match6/8.
All requests reach EOS without cap; strict errors and quantized layout-label/
geometry changes remain. These are bounded original comparisons, not annotated
benchmark or cross-host speed claims.

The [complete epsilon A/B](tests/results/lightonocr3-1b/epsilon-ab-v1/full-review-41889499814.json)
is negative despite12 numerical-bar passes and6/6 F32 output matches. F16
form-transcription first changes at token6, ID2918→3377, switching description
language. At that forced prefix maximum error is0.0129647 F32/0.0133957 F16,
with F16 cosine0.9999998276; other11 corrected free outputs match. First-norm
improvements do not override this decoded result. Persistent F16 K/V is a
separately gated attribution experiment, still pending; no default flip.

## MinerU rotated layout —4 November2026

[Rotated550-position panel](tests/results/mineru2605/aligned-panel-20261104/rotated-case-review.json)
passes F32/F16/Q8/Q4 final-logit bars. F32/F16 decodes are exact. Q8 minimum
cosine0.9991275124 changes two coordinates (max ordinal delta0.015). Q4 minimum
0.9934669563 changes5 labels/14 of25 ordinal regions (max delta0.172), with
65 character/25 word edits, despite all outputs reaching EOS. These are original
comparison metrics, not annotated layout scores. Preserve this negative
structured-output evidence; a new critical-tensor recipe needs separate
calibration/held-out evaluation.

## LightOn3 corrected vision epsilon, first case —4 November2026

[First retained-reference A/B41885702781](tests/results/lightonocr3-1b/epsilon-ab-v1/first-review-41885702781.json)
passes exact old-path tensor/decoded replay and restores original form-grounding
F32/F16 free outputs. First-norm max7.3313713e-5→2.9355288e-6;
vision-layer23 max4898.416/4901.8125→6.53125/5.42578125. Final minimum cosine
0.9999982037/0.9999984228;155/165 strict failures and capped128-token outputs
remain. The other five cases run separately; gate stays default-off.

[Five more MinerU cases](tests/results/mineru2605/aligned-panel-20261104/five-case-review.json)
pass all20 numerical bars;18 free outputs match. Layout-page Q8/Q4 each change
one box digit by0.001 on the normalized grid; original/native all reach EOS.
Component/final cosine does not hide these exact-output failures. Combined
with the receipt,24 numerical arms and22 decoded arms pass across six cases.

## LightOn3 actual initial panel and MinerU aligned receipt —4 November2026

LightOn3-1B run41873656972 passes12 full-vocabulary final-logit arms, worst cosine
0.999959896795152. Only10 free decodes match; form-grounding differs at both
precisions, and8 arms hit128 tokens. A vision RMSNorm epsilon mismatch is
identified; [gated A/B](docs/lighton3-pixtral-epsilon-ab-v1.md) remains pending.
High component/final cosine does not establish decoded or document-quality parity.

Aligned MinerU receipt41871894063 passes208 positions at all four precisions,
minimum cosines F32/F16/Q8/Q4-mix0.9999999999966631/0.9999999999964981/
0.9993957644539981/0.9916272908500863. All request outputs are exact and EOS-ended;
helper JSON/Markdown agree. Q4-mix size1,278,646,496 bytes,384 F32/273 Q8/24 Q4_K.
Same-run native/original warm ratios are0.5822/0.9733/0.3906/0.3910 respectively;
these are one-case measurements, not cross-host or corpus speed claims. Strict
intermediate failures remain, worst cosine0.399606049. Full eight-case review and
standard-metadata publication/readback remain open. [Receipt](tests/results/ocr-benchmark-expansion/mineru2605-aligned-review-41871894063.json).

## Xiaomi bounded F32/F16 neural comparison — 4 November 2026

[Reviewed41871383235](tests/results/ocr-benchmark-expansion/xiaomi0-inference-review-41871383235.json)
compares two owned images at16 generated tokens, four F32/F16 native arms and
all248320 vocabulary values at every generated position. Worst final-logit
cosine0.9999999999994335, maximum final absolute error0.000743865967; IDs/text/stops
match. This covers capped outputs, not EOS-completed document quality. Six of160
strict stage comparisons fail; first vision-layer11 maxima0.03125–0.0518799,
text final-norm maxima0.008469–0.013526. Raw strict budgets and negative flags
remain unchanged. No Q8/Q4, full-document, benchmark, publication or speed claim.

## OCR qualification review — 4 November 2026

The [retained MinerU2605 receipt review](tests/results/ocr-benchmark-expansion/retained-review-20261104.json)
covers one page/208 original generated positions, not a full document benchmark.
F32/F16/Q8 minimum final-logit cosine is0.9999999999961997/0.9999999999974624/
0.9993957618183006, with matching decoded requests. F32/F16 first strict failure
is `vis_layer_31`, max0.135742188/0.1875 at reference norm84826.1953; Q8 first
strict failure is `vis_layer_0`, max0.169651985, and worst stage row cosine is
0.399607867 at `vis_layer_30`. Preserve these diagnostics beside the current
owner acceptance bars. Warm native/original latency ratios are0.7481 F32,
1.3313 F16 and0.5815 Q8 on the original paired run. These are bounded same-run
measurements; no general speedup or full-panel qualification follows.

Xiaomi's [corrected metadata/frontend41870593556](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41870593556)
compares270336 original resized values and540672 patches with zero errors, plus
four exact task streams. This is weight-free frontend evidence, not neural parity.
LightOn0.8's old exact-original replay still fails with maximum selected-probability
delta1.72895655e-6 and unchanged IDs/text; no native timing or precision verdict
was produced by that failed run. Initial failures remain retained.

## Josev quantized storage timing (3 November 2026, hosted CPU AMD EPYC 9V74, portable, 2 threads)

Four frozen cases (319/…-token requests), one process each run, including model load.
Run 41615751516; receipt `tests/results/josev2b/q4k-sweep-41615751516.json`.

| Storage | MiB | Four cases (s) | Quantize (s) |
|---|---|---|---|
| F32 | 7,304 | 55.8 | — |
| Q8_0 (150 projections) | 3,462 | 44.2 | 7.9 |
| `josev_q4k_down8_v1` | 2,952 | 44.6 | 72.5 |
| all Q4_K | 2,808 | 44.2 | 90.5 |

Quantized storage is ~20% faster than F32 and the Q8_0/Q4_K arms are equal: this
path dequantizes the projections to F32 rows, so it saves memory/disk, not compute.

## OCR WASM size (3 November 2026, Build WASM, emsdk 6.0.2, Release -O3)

| Build | `crispembed_ocr.wasm` bytes | vs 4 MiB check |
|---|---:|---|
| main `922d06bd` (all engines) | 4,203,804 | fails (+9,500) |
| PR #119, large VLM/document engines excluded | 2,888,766 | passes (-1,305,538) |
| PR #119 threads / proxy-to-pthread | 2,972,596 / 2,973,004 | no check |
| PR #119 WebGPU / WebGPU compat | 4,803,802 / 6,332,726 | no check |

Before the trim, the excluded engines' named code was about 0.7 MB (qwen2vl 105 KB, Unlimited-OCR 61 KB,
Qwen3.5-OCR 79 KB, Granite-Vision 56 KB, MiniCPM 46 KB, GLM 38 KB, GOT 36 KB, OXR 35 KB, ...); the rest of the
1.3 MB saving is orchestrator/dispatcher code that inlined them and their string data (data section
479,841 -> 281,418). Numerics are unchanged: same flags, browser e2e passes.

## Issue 71 video stream with temporal consistency (3 November 2026, Apple M1 Metal, `feat/inpaint-video-stream`)

`--inpaint-stream WxH --inpaint-temporal 15`, registry MI-GAN512 F16 (`cstr/MI-GAN-512-GGUF`), Metal,
`CRISPEMBED_INPAINT_GRAPH=1 CRISPEMBED_INPAINT_FAST=1`. Synthetic 720p subtitle clips with ground truth
(subtitle text burned onto clean frames); PSNR inside the exact text mask, flicker = mean temporal-difference
error inside the mask. Wall time includes PNG decode/encode in the harness.

| Clip | Frames | Engine frames | PSNR in mask | Flicker | s/frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| Moving shot | 180 | 47 | 28.86 dB | 3.28 | 0.216 |
| Static shot | 100 | 0 | 34.57 dB | 3.19 | 0.046 |
| Real film clip (no ground truth) | 241 | 168 | - | - | 0.34 |

Moving shot pixels: 22.9% propagated, 32.4% reused, 1.9% flat fill, 42.9% engine (14.9% blended). Same clip
without `CRISPEMBED_INPAINT_FAST`: 0.275 s/frame (graph) and 0.287 s/frame (`CRISPEMBED_MIGAN_GPU=1`), quality
identical; `CRISPEMBED_MIGAN_BATCH=3` was slower (0.316 s/frame). On the real clip the flat fill skips the engine on
21 of 189 frames that previously needed it. Output is on par with the earlier per-window research prototype (moving
28.88 dB / flicker 3.31 at 0.24 s/frame).

## Unlimited-OCR-2 vision speed gates (2 November 2026, Kaggle 4 vCPU)

**Vision speed gates (2026-11-02; VISION_F32 default on since 2026-11-03).** `CRISPEMBED_UNLIMITED_OCR2_VISION_F32` (F32 SAM/CLIP block
matrices made once at init) and `CRISPEMBED_UNLIMITED_OCR2_TILE_BATCH` (`_TILE_BATCH_MAX`, default 16: tiles through SAM
layers/CLIP as one graph per layer). Trial pages (`crispembed-unlimited-ocr2-vision-speed` at `866d4dbb`, Kaggle Xeon
2.2 GHz x4, receipts `tests/results/unlimited-ocr2/vision-speed.{json,md}`): every arm gives ids and output text
byte-exact vs the original on all 4 pages; batched vision features are byte-identical to unbatched (F16 and F32).
Sum of 4 pages: default 1,162 s; VISION_F32 805 s (1.44x); TILE_BATCH 1,191 s; both 786 s; both with max 4 800 s.
Table page per stage, default -> VISION_F32: SAM 9.9 -> 4.6 s/tile, CLIP 1.7 -> 0.66 s/tile, projector 0.10 s/tile,
prefill 38 s (unchanged), decode 66 -> 70 s (noise), page 259 -> 174 s (163 s with TILE_BATCH). Peak RSS 12.82 GB in
every arm (peak is set by the decoder). Batching buys about 2% only; left off.
Real scans (`crispembed-ocr-real-scans-uocr2-vf32` at `7857ebf5`, receipt
`tests/results/ocr-real-scans/native-uocr2-vf32.json`): 20 pages, 6,889 s vs 9,847 s for the default on its 19 pages
(1.43x on paired pages), RSS unchanged. Ids vs the original 13/20 exact (default `native-uocr2.json`: 12/20). Against
the default: 17/19 pages identical; `receipt-cord-test-4` becomes exact vs the original; `de-2col-meyers-b13-103`
differs from both the default and the original (it was already inexact; CER 0.0368 vs default 0.0369 vs original
0.0371). **Default since 2026-11-03** (owner decision on that page: no page goes from exact to inexact,
original-exact 12 -> 13/20, mean CER unchanged or better). Post-flip real scans with no env (`native-uocr2-default.json` + `-form.json`): ids identical to the vf32 receipt on 20/20 pages. Read with `core_env::explicitly_off`;
`CRISPEMBED_UNLIMITED_OCR2_VISION_F32=0` restores the F16 vision products. `TILE_BATCH` stays default off.
Frozen/verification kernels that measure the F16 path pin `=0` (`unlimited-ocr2-verify` `after`/`batch` arms,
`ocr-real-scans` `native-uocr2`, `unlimited-ocr2-trial`, `unlimited-ocr2-precision`, `unlimited-ocr2-q4k` panel).
Low-memory fallback: when available physical memory is below the copies' size + 1 GiB, init skips the copies,
prints one stderr notice and runs the F16 path (the previous default; `CRISPEMBED_UNLIMITED_OCR2_LOW_MEMORY=1`
forces it, `=0` disables the check; see `src/core/low_memory.h`).
Hosted check (2026-11-03, `0d3974ab`, Kaggle CPU x4, 4 trial pages, fast decoder): default 799 s (== `vf32`, 805 s),
`CRISPEMBED_UNLIMITED_OCR2_LOW_MEMORY=1` 1,287 s (== F16 `after`, 1,162 s); ids/text original-exact 4/4 in both
(`tests/results/unlimited-ocr2/default-and-low-memory.json`).

## GOT-OCR2 original-pipeline parity (2 November 2026, `fix/got-ocr2-pipeline-parity`)

Hosted x86 CPU, 4 vCPU, `-t 4`, one-shot runs including load, 1024-token cap, run 41456179762.
Reference: original stepfun-ai/GOT-OCR2_0, CPU F32 (generation only, model loaded).

| Case | F16 s | Q4_K s | Original s | F16 IDs vs original | Q4_K vs original |
|---|---:|---:|---:|---|---|
| fox | 27.5 | 14.8 | 8.0 | 16/16 exact (was exact) | exact |
| receipt_example | 34.3 | 17.6 | 23.4 | 220/220 exact (was ratio 0.619) | ratio 0.7005 (was 0.6889) |
| simple_form | 28.4 | 15.2 | 10.7 | 52/52 exact (was 0.481) | ratio 0.8865 (was 0.0753) |

Legacy vs new defaults cost the same (F16 receipt 35.6 vs 35.3 s in run 41452383740).
M1 Metal F16 receipt: 220/220 exact, 125.6 s wall including 28.4 s Metal library load.
## Repaired quantized registry artifacts (2 November 2026, hosted CPU 4 vCPU)

Minimum / mean cosine against the original Python model over the below-bar panel
([summary](tests/results/below-bar/SUMMARY.md)). Wall time is a whole-panel CLI run, model load included.

| artifact | MB | dense min / mean | sparse min | ColBERT token min / mean | panel wall s | status |
|---|---:|---|---:|---|---:|---|
| f2llm-v2-0.6b-q4_k-mixed | 454 | 0.9644 / 0.9762 | - | - | see receipt | on par (clears Q4_K 0.94) |
| f2llm-v2-0.6b-q4_k-imatrix (superseded) | 400 | 0.7694 / 0.8220 | - | - | | worse, superseded |
| clip-text-base-q4_k-mixed | 51 | 0.9878 / 0.9953 | - | - | 1.2 | on par |
| bge-m3-heads-f16 | 1599 | 1.0000 / 1.0000 | 1.0000 | 1.0000 / 1.0000 | 37 per head | on par |
| bge-m3-heads-q8_0-mixed (superseded 3 Nov, CPU-only) | 718 | 0.9995 / 0.9996 | 0.9991 | 0.9726 / 0.9992 | ~15 per head | on par on CPU; worse on CUDA (ColBERT 0.9667) |
| bge-m3-heads-q8_0-enc0-15-f16 (3 Nov, portable build) | 763 | 0.9996 / 0.9997 | 0.9998 | 0.9911 / 0.9994 | ~30 per head (portable) | on par on CPU and CUDA T4 (ColBERT 0.9922) |
| bge-m3 Q8_0 uniform (not published) | 583 | 0.9987 | 0.9983 | 0.6124 / 0.9976 | 14 per head | worse (ColBERT) |

## 2 November 2026 — MiniCPM-OCR-1.0 speed paths (Kaggle CPU, Xeon 2.2 GHz x4, F16 GGUF)

Kaggle `crispembed-minicpm-ocr-bench-graph` at `68e003b5`, receipt
[bench-graph.json](tests/results/minicpm-ocr/bench-graph.json). All arms ran the same 5
reference cases (max 1024 new tokens) on the same host. **Every arm is token-ID and text
exact on 5/5, CER 0.** Native parity with all three gates on
([native-parity-graph.json](tests/results/minicpm-ocr/native-parity-graph.json)) is
5/5 exact under both F32 and F16. Final-layer max-abs is 1e-4 to 2e-3, and first-logit
max-abs is at most 6.4e-5. All gates stay default-off.

| arm (4 threads) | total s | vision s | prefill s (all cases) | decode ms/token |
|---|---|---|---|---|
| before: decoder_cpu, F16 vision | 3264 | 704 | 448 | 4765 |
| graph decoder, `exact` matmul | 1317 | 680 | 93 | 1175 |
| graph decoder, `native` (F16 mul_mat) | 1000 | 680 | 202 | 107 |
| graph decoder, `f32` (F32 copies at init) | 925 | 680 | 88 | 169 |
| vision F32 | 2738 | 338 | 425 | 4529 |
| vision F32 + batched slices | 2715 | 288 | 413 | 4510 |
| graph exact + vision F32 + batch | 829 | 288 | 81 | 1011 |
| + vision flash attention | **762** | 212 | 81 | 1033 |
| same as row 7, 2 threads | 921 | 342 | 92 | 1075 |
| Transformers 5.21.0 F32 | 385 | (vision+prefill 297) | | 205-218 |

- Decode: the graph's `f32` matmul (169 ms/token) and `native` matmul (107 ms/token)
  are both faster than Transformers' 0.21 s/token, a 28x and 45x speed-up over the old
  path. The default `exact` mode (row-wise dequant plus F32 dot) is only 4x faster; its
  custom op is memory/dispatch-bound.
- Prefill: 448 s down to 81-93 s; the graph uses ggml attention in place of the scalar loops.
- Vision: F32 copies give 2.1x, batching 1.17x and flash attention 1.36x, for 704 s down
  to 212 s in total.
- Combined arms, second run (`1992559e`, [receipt](tests/results/minicpm-ocr/bench-graph-v2.json),
  Transformers rerun on the same host):

  | arm | total s | line | para-en | table | tall | tiny | decode ms/token | exact |
  |---|---|---|---|---|---|---|---|---|
  | **recommended**: graph `f32` + vision F32 + batch + flash | **506** | 31.1 | 114.8 | 109.8 | 222.1 | 27.9 | 149-177 | 5/5 |
  | graph `native` + vision F32 + batch + flash | 603 | 30.1 | 132.6 | 138.5 | 270.8 | 31.3 | 88-119 | 5/5 |
  | Transformers 5.21.0 F32 | 439 | 18.9 | 92.0 | 89.1 | 220.3 | 18.5 | ~210 | 5/5 |

  The recommended configuration is 6.5x faster than the old path (3264 s) and 1.15x
  Transformers' time overall, with matching time on `tall`. Recommended env:
  `CRISPEMBED_QWEN35_GRAPH_DECODER=1 CRISPEMBED_QWEN35_GRAPH_MATMUL=f32
  CRISPEMBED_MINICPM_OCR_VISION_F32=1 CRISPEMBED_MINICPM_OCR_VISION_BATCH=1
  CRISPEMBED_MINICPM_OCR_VISION_FLASH=1`. It keeps about 4.6 GB of extra F32 weight copies.
  Since 2026-11-03 init skips the copies when available RAM is below their size + 1 GiB (F16 vision + `exact`
  decoder matmul; `CRISPEMBED_MINICPM_OCR_LOW_MEMORY=1` forces, `=0` disables the check).
  Hosted parity at the defaults (2026-11-03, `8c8c8be6`, 5 cases, sum of walls): F16 503 s / F32 484 s; with
  `LOW_MEMORY=1` F16 1,132 s / F32 470 s (F32 GGUF has no copies to skip). 5/5 token-exact in all four arms.
  **Default since 2026-11-02** (each gate `=0` opts out; `CRISPEMBED_QWEN35_GRAPH_MATMUL=exact|native`).

  Default flip A/B (2026-11-02, `crispembed-ocr-real-scans-minicpm-fast` at `dded1384`, Kaggle Xeon 2.2 GHz x4,
  receipt `tests/results/ocr-real-scans/native-minicpm-fast.json`): all 20 real-scan pages produce token IDs
  **identical to the previous default** (`native-minicpm.json`), so CER is unchanged (mean 0.0515 vs original 0.0515).
  Against the original Transformers IDs 18/20 are exact; the same two pages (`en-form-economic-journal-67`,
  `en-2col-eb1911-v04-246`) differ as they already did on the old path. Wall time 5,094 s vs 31,725 s for the old
  default (6.2x; original 5,161 s). Peak RSS 7.7-8.4 GB vs 5.0-5.1 GB (original 8.1-8.5 GB).

## Real-scan OCR quality, native vs original (2 November 2026, Kaggle 4 vCPU)

Twenty real pages: 15 public-domain book, report and table scans from Wikisource/Commons, plus 5 CORD-v2 receipts
([manifest v2](docs/ocr-real-scans-v2.json)). Metrics follow `tools/kaggle/ocr-real-scans/score.py`, with markup stripped.
CORD ground truth is partial, so word recall is the receipt metric. Receipts and per-page tables are in
[summary](tests/results/ocr-real-scans/summary.md). Each arm ran in its own session, and the sessions landed on
different CPUs (Xeon 2.2 GHz or EPYC 7B12), so **timings are indicative only**.

| engine / arm | pages | scans mean CER / WER / word recall | receipts word recall | IDs = original | median wall s / scan | peak RSS GB |
|---|---|---|---|---|---|---|
| Unlimited-OCR-2 native F16, default tiling, fast decoder ([v2](tests/results/ocr-real-scans/native-uocr2-v2.json), `c077c719`) | 14 + 5 | 0.0594 / 0.0544 / 0.961 | 0.533 | 11/19 | 517 (Xeon) | 12.8 |
| Unlimited-OCR-2 native before the trial fixes ([v1](tests/results/ocr-real-scans/native-uocr2.json)) | 14 + 5 | 0.0600 / 0.0596 / 0.955 | 0.233 | 11/19 | 465 (Xeon) | 12.8 |
| Unlimited-OCR-2 original PyTorch F32 ([ref](tests/results/ocr-real-scans/ref-uocr2.json)) | 14 + 5 | 0.0589 / 0.0542 / 0.961 | 0.533 | - | 253 (EPYC) | 18.2 |
| MiniCPM-OCR native F16 ([native](tests/results/ocr-real-scans/native-minicpm.json)) | 15 + 5 | 0.0574 / 0.0635 / 0.945 | 0.944 | 18/20 | 1793 (EPYC) | 5.1 |
| MiniCPM-OCR original Transformers F32 ([ref](tests/results/ocr-real-scans/ref-minicpm.json)) | 15 + 5 | 0.0574 / 0.0636 / 0.945 | 0.944 | - | 275 (Xeon) | 8.5 |

Unlimited-OCR-2 rows exclude the census-form page. In v2 it failed the sha256 gate because Wikimedia served a
data-centre-dependent JPEG rendering of the pinned revision. After the fixes, native Unlimited-OCR-2 text equals the
original on every page with identical IDs. The receipt failures (3 of 5) belong to the source model. Native MiniCPM is on
par with the original but much slower on CPU (TODO: profile it on one host).

## GOT-OCR2 F16 r2 (2 November 2026, `fix/got-ocr2-f16`)

Hosted x86 CPU, 4 vCPU, `-t 4`, one-shot runs including load; 256-token cap. Text compared with
the original model (stepfun-ai/GOT-OCR-2.0-hf, F32, CPU). Receipts: `tests/results/got-ocr2-f16/`.

| Case | F16-r2 s | Q4_K s | Original F32 s | F16-r2 vs original | Q4_K vs original |
|---|---:|---:|---:|---|---|
| fox | 28.7 | 14.7 | — | token-exact | token-exact |
| receipt_example | 39.6 | 19.3 | — | ratio 0.530 (adds Qty/Price) | ratio 0.592 |
| simple_form | 29.7 | 15.1 | — | ratio 0.441 | ratio 0.074 |

Stage diff vs the reference: F16-r2 min cos 1.000000 on 19 stages (llm_layer_0 max_abs 5.1e-5),
Q4_K worst 0.995157. M1 Metal F16-r2 fox: exact, 17.9 s (11.3 s Metal library load).

## CUDA GPU audit, Kaggle Tesla T4 (1-2 November 2026, `feat/cuda-audit`)

Same-binary CUDA (`--gpu-backend cuda`) vs CPU (`--gpu-backend cpu`,
`CUDA_VISIBLE_DEVICES=""`), 4 Xeon vCPUs, `-t 4`, best of two one-shot runs (load
included). Matrix: [`docs/gpu-support-matrix.md`](docs/gpu-support-matrix.md);
receipts: `tests/results/gpu-audit/cuda-kaggle/`.

| Lane | CUDA s | CPU s | Output CUDA vs CPU |
|---|---:|---:|---|
| ESRGAN x4 F32, fox (**new CUDA default**) | 1.62 | 13.95 | max \|Δ\| 1/255, PSNR 106 dB |
| InstructIR F16, scan_strip (**new CUDA default**) | 3.68 | 30.30 | max \|Δ\| 1/255, PSNR 104 dB |
| PAN x4 F16, scan_strip (**new gate, CUDA default**) | 2.07 | 31.60 | max \|Δ\| 1/255, PSNR 102 dB |
| Restormer F16, fox (**new gate, CUDA default**) | 13.40 | 234.75 | max \|Δ\| 1/255, PSNR 86.5 dB |
| LightOnOCR 1B q4_k, receipt, 256 tok (**new CUDA default**) | 3.42 | 40.23 | byte-identical |
| Surya det F16 (fixed on CUDA) | 6.98 | 18.07 | byte-identical |
| DBNet+TrOCR q8, scan_page_pd (default lane) | 114.8 | 240.8 | 295/295 boxes ≤1 px, 290/295 words |
| DBNet+TrOCR, `CRISPEMBED_DBNET_DECONV_MATMUL=1` | 113.7 | — | identical to stock CUDA — stays off |
| PP-OCRv6 small, scan_page_pd (det on CUDA) | 2.22 | 17.18 | 38/38; det on CPU arm 4.53 s |
| GOT-OCR2 q4_k, fox 128 tok | 2.17 | 24.22 | byte-identical |
| GLM-OCR q8, receipt 128 tok | 3.32 | 30.33 | byte-identical |
| H2OVL-800M q8, fox | 2.67 | 102.95 | byte-identical |
| Granite-Vision 3.3 2B q4_k, fox | 4.08 | 70.23 | byte-identical |
| SmolDocling F16, fox | 6.18 | 30.62 | byte-identical |
| PP-FormulaNet-L q8, formula | 43.79 | 49.97 | byte-identical (only 1.14x) |
| Transcoda q8, page | 2.22 | 24.20 | byte-identical |
| SAM2.1 tiny F16, fox point | 1.12 | 9.60 | mask byte-identical |
| NAFNet F16, scan_strip | 3.33 | 24.61 | byte-identical |
| BiDirLM 2.5B q8, 12 texts | 2.27 | 33.08 | cos 0.99859 |
| Qwen3-Embedding-0.6B q8, 12 texts | 1.42 | 10.85 | cos 0.99937 (vs F32 ref 0.99889) |
| mxbai-rerank-xsmall F32 | 4.23 | 70.75 | scores cos 1.0, same order |
| PARSeq q8, one line | 0.87 | 0.42 | byte-identical — CPU faster (CUDA init) |

## Metal GPU audit, Apple M1 (1 November 2026, `feat/metal-audit`)

Same-binary interleaved Metal (`--gpu-backend metal`) vs CPU (`--gpu-backend cpu`)
one-shot CLI runs, `-t 4`, second run, on a shared contended M1. Full matrix and
receipts: [`docs/gpu-support-matrix.md`](docs/gpu-support-matrix.md),
`tests/results/gpu-audit/metal-m1/`.

| Lane | Metal s | CPU s | Output Metal vs CPU |
|---|---:|---:|---|
| ESRGAN x4 F32, fox 800x200 (**new default on Metal**) | 1.92 | 8.94 | max \|Δ\| 1/255, PSNR 75.7 dB |
| ESRGAN x4 F32, scan_strip 520x260 | 2.00 | 8.39 | max \|Δ\| 1/255, PSNR 69.3 dB |
| InstructIR F16 (gated, stays off) | 14.5 | 10.4 | max \|Δ\| 1/255, PSNR 76.7 dB — slower |
| DBNet+TrOCR q8, fox (default: det CPU, TrOCR Metal) | 2.20 | 2.89 | byte-identical |
| DBNet+TrOCR q8, scan_page_pd 606x1000 (default lane) | 63.7 | 100-119 | 295 boxes identical, 290/295 words identical |
| DBNet det on Metal, stock conv_transpose_2d, fox | 10.3 | 4.3 | same text, ≤1 px box, conf ±0.002 |
| DBNet det on Metal + `CRISPEMBED_DBNET_DECONV_MATMUL=1`, fox | 2.36 | 3.11 | identical to stock-Metal det |
| DBNet det on Metal + deconv mul_mat, scan_page_pd | 65.9 | 110 | char ratio 0.9978 (TrOCR dominates) |
| PP-OCRv6 small det+rec, scan_page_pd (default: det CPU, rec Metal) | 3.21 | 5.38 | byte-identical |
| PP-OCRv6 small, det on Metal (`CRISPEMBED_PPOCRV6_DET_GPU=1`) | 7.37 | 5.17 | char ratio 0.9997 — slower |
| EasyOCR english-g2 behind DBNet, fox | 0.44 | 0.48 | byte-identical |
| PARSeq q8 / PARSeq-tiny q8, one line | 0.11 / 0.08 | 0.07 / 0.03 | byte-identical |
| Embedders, rerankers (19 artifacts) | see matrix | | float weights cos ≥ 0.9999979; quantized cos 0.977-0.99991, Metal closer to F32 refs |

The Metal DBNet slowness (issue #25) was the `conv_transpose_2d` kernel: the
gated mul_mat rewrite of the two kernel==stride head deconvs takes the Metal
detector lane from 10.3 s to 2.4 s with output identical to the stock Metal
kernel (and byte-identical on CPU, hosted run 41327259125). It is still not
faster than the CPU detector on these pages, so the Metal default stays CPU.
## 1 November 2026 — MI-GAN256 Metal vs CPU on Apple M1 (contended)

[Receipts](tests/results/migan/metal-m1/). Warm median per 256 tile over the
eight frozen fixtures, CPU at 4 threads, machine shared (load 6–27):

| Path | ms/tile | Parity |
| --- | ---: | --- |
| CPU/F32 reviewed graph (same runs) | 470–730 | reference |
| Metal F32 default | 348 | 0/1896 strict failures |
| Metal F32 `PAD_K` | 284 | 0/1896 strict failures |
| Metal F32, five-engines graph forms | 370 | 0/1896 |
| Delivery-5 `test-migan-graph` Metal strict (ordinary call) | ~815 | exact |
| Metal F16 / Q8_0 / Q4_K | 277 / 409 / 580 | owner bars: pass / pass / fail |
| Metal Q8_0 / Q4_K `FAST_MATMUL` | 255 / 251 | pass / fail |

1080p synthetic subtitle frames, Metal F32 batch 1: 14 tiles 10.7 s, 20 tiles
11.9 s; CPU/F32 in the same processes 17–60 s. Hosted x86 4 vCPU: CPU/F32
1080p 0.83 tiles/s; delivery-5 CPU kernels 630 ms/tile. Diagnostic only.
## 2 November 2026 — TeleOCR / MinerU2.5-Pro Q4_K-class policies (size and final-logit cosine)

Final cos min = minimum final-logit cosine over every generated position of every
frozen case, teacher-forced (bar 0.94). Warm s = sum over cases of the free-running run.

| Model | Recipe | MiB | CPU (hosted) | Metal (M1) | CUDA (T4) | Decoded exact | CUDA warm s |
|---|---|---|---|---|---|---|---|
| TeleOCR | `teleocr_q4k_v1` | 1,140 | 0.9677 | 0.9677 | 0.9570 | 5/6 | 25.8 |
| TeleOCR | Q8_0 (published) | 2,015 | 0.9985 | 0.9985 | 0.9939 | 6/6 | |
| TeleOCR | Q4_K_M (published) | 1,834 | 0.9047 | 0.9047 | 0.9215 | 6/6 | |
| MinerU | `mineru_q4k_v1` | 734 | 0.9673 / 0.9521 | 0.9602 | 0.9611 | 6/8 | 30.3 |
| MinerU | Q8_0 (published, vision F16) | 1,832 | 0.9988 | 0.9998 | 0.9993 | 8/8 | |

Status: on par with the bar on every device (not token-exact). Source:
`docs/qwen2vl-q4k-recipes.md`.

## 1 November 2026 — TeleOCR / MinerU2.5-Pro on Apple M1 Metal vs CPU

Warm wall time per recognition, resident context, shared M1 (other agents
active; CPU figures are upper bounds, load average up to 39). Receipts:
`tests/results/teleocr/metal-m1/`, `tests/results/mineru25/metal-m1/`.

| Model | Precision | Device | Cases | Exact | Warm s (sum) |
|---|---|---|---|---|---|
| TeleOCR | F16 | Metal | 6 | 6/6 | 112.1 |
| TeleOCR | Q8_0 | Metal | 6 | 6/6 | 97.1 |
| TeleOCR | Q4_K_M | Metal | 6 | 6/6 | 87.7 |
| TeleOCR | F16 | CPU 4 threads | 6 | 6/6 | 604.7 |
| TeleOCR | F16 | Metal, old path (CPU attention) | 3 | 3/3 | 39.9 (new path 16.9) |
| MinerU | F16 | Metal (F32-activation kernels) | 8 | 8/8 | 95.2 |
| MinerU | Q8_0 | Metal (F32-activation kernels) | 8 | 8/8 | 85.1 |
| MinerU | F32 | CPU 4 threads | 8 | 8/8 | 386.8 |

A quieter CPU measurement of TeleOCR `text` took 15.6 s warm against 4.5 s on
Metal. TODO: TeleOCR vision is still ~half of Metal time on large pages; the
3420-wide FFN-down hits the bounds-checked mul_mm (opt-in
`CRISPEMBED_QWEN2VL_METAL_SPLIT_K` is implemented but not A/B'd).
## 1 November 2026 — Issue 71 MI-GAN512 / Moebius / PixelHacker CPU measurements (feat/issue71-latent-qual)

Hosted ubuntu, 4 vCPU, 16 GB, `--threads 4`. Details:
[inpainting precision guide](docs/inpainting-precision.md).

| Engine / arm | Weights (denoiser + VAE) | One 512 inpaint (CLI) | Peak RSS (CLI) |
| --- | ---: | ---: | ---: |
| MI-GAN512 F32 eager / graph | 29.5 MB | 2.2 / 2.1 s | 307 / 375 MB |
| MI-GAN512 Q8_0 / Q4_K (dequantized) | 12.6 / 11.1 MB | 2.1 / 2.1 s | 308 MB |
| Moebius F32 eager (19 DDIM steps x CFG 2) | 905 + 335 MB | 510 s | 1.95 GB |
| Moebius F32 graph (after pin fix) | 905 + 335 MB | 384–422 s | 3.78 GB |
| Moebius F16 eager (dequantized at load) | 485 + 168 MB | 349 s | 2.00 GB |
| Moebius Q8_0 stored matmul, eager / graph | 288 + 89 MB | 558 / 181 s | 1.17 / 3.02 GB |
| Moebius Q4_K stored matmul, eager / graph | 183 + 48 MB | 557 / 192 s | 1.03 / 2.89 GB |
| PixelHacker F32 eager / graph | 3,449 + 335 MB | 857 / 714 s | 4.49 / 6.30 GB |
| PixelHacker Q8_0 stored matmul, eager / graph | 918 + 89 MB | 695 / 482 s | 1.80 / 3.69 GB |
| PixelHacker Q4_K stored matmul, eager / graph | 487 + 48 MB | 660 / 497 s | 1.29 / 3.23 GB |

MI-GAN precision does not change latency or memory (activation-bound). The
Moebius graph arm before the initializer/parameter pin produced wrong images
and is a timing datum only. F32 vs F16 eager timings come from different hosted runners (dequantized F16 runs the same F32 arithmetic), so treat ±30% as runner variance. Latent native replay of the four-case panel takes
23–35 min per arm (eager).

## 31 October 2026 — Native Marker-style CPU document conversion

These are individual conversion durations from
[the retained pipeline receipts](tests/results/marker/summary.json), with
two CPU threads and fixed 1024-token layout/recognition caps. Model loading is
outside the per-case durations. All listed text metrics collapse whitespace
only; punctuation, case and Unicode remain significant. These owned examples
and diagnostic timings are not a representative corpus or controlled speed
comparison with upstream Marker/Surya.

| Precision/build | Input and mode | Seconds | Content CER / WER | Extra evidence |
| --- | --- | ---: | --- | --- |
| F16 initial full panel | Three-line image, auto | 126.277 | 0 / 0 | Native layout and crop recognition |
| F16 initial full panel | Digital PDF, auto | 117.855 | 0 / 0 | Neural layout; embedded text reused, zero recognition tokens |
| F16 initial full panel | Rasterized table, auto | 165.626 | 0 / 0 | Correct 4×3 cells; table header semantics unmeasured |
| F16 final build | Same three-line image, auto | 129.878 | 0 / 0 | Exact initial raw layout/text/boxes retained |
| Q8_0 final build | Same three-line image, auto | 129.758 | 0 / 0 | Same declared input/caps |
| Q4_K final build | Same three-line image, auto | 124.335 | 0 / 0 | Same declared input/caps |
| F16 final build | Digital PDF, force OCR | 135.745 | 0 / 0 | Embedded text bypassed; 73 layout + 17 recognition tokens |

The F16 full panel peak process RSS is 4,986,436 KiB (approximately 4.76 GiB),
including its loaded model and allocations. Other process peaks and exact
model/library/source identities are in the receipts. Digital text mode needs
no neural model; its native/CLI/HTTP tests are separate from these timings.
The seven conversions reuse three distinct owned inputs. On the final
synthetic run, peak RSS is 5,004,784 KiB for F16, 4,198,500 KiB for Q8_0 and
3,768,260 KiB for Q4_K; these are separate process observations, not throughput
or maximum-memory guarantees.

On the short image, TeleOCR assigns three heading labels; the table title is
a caption. Text success does not establish layout-label quality or box IoU.
Confidence values are finite, but calibration is unmeasured. The inherited
strict TeleOCR numerical qualification remains false for F16/Q8_0/Q4_K despite
these exact decoded-content examples. No precision/default promotion follows.

## 31 October 2026 — TeleOCR bounded CPU validation timings and quality limits

The [complete matrix](tests/results/teleocr/summary.json) records two threads per
forward, Linux x86_64 CPU, fixed 1024-token caps and the pinned original module.
All cases reach EOS. Times below are native reported forward durations and
original-model reference durations. Some executions overlapped bounded
validation work; model loading and instrumentation differ. **These are
individual diagnostic timings, not a controlled speed comparison or benchmark.**

| Case | Original F32 seconds | Native F32 | Native F16 | Native Q8_0 | Native Q4_K |
| --- | ---: | ---: | ---: | ---: | ---: |
| text | 29.04 | 22.07 | 52.74 | 35.24 | 37.45 |
| formula | 71.97 | 50.14 | 110.96 | 80.87 | 77.90 |
| table | 71.96 | 33.40 | 132.42 | 64.45 | 63.76 |
| code | 259.06 | 186.07 | 307.98 | 245.17 | 246.91 |
| layout | 389.97 | 205.22 | 439.85 | 303.27 | 297.38 |
| synthetic | 13.79 | 14.75 | 24.21 | 19.68 | 20.90 |

F32/F16/Q8_0 have six exact raw sequences each. Q4_K has five; code adds one
trailing newline (raw CER 1/1260, normalized CER 0/1031, WER 0/134). Every strict
numerical case fails; F32's largest floating-stage error is 1.39697265625 even
though its worst first-logit error is only 0.0000495910644531. Confidence validity
is not calibration. The [validation record](docs/teleocr-validation.md) retains
all layer metrics, failure attribution, source/binary hashes and corpus limits.
No throughput, GPU, maximum-context or representative OCR-quality claim follows.

## 1 November 2026 — Inpainting device graph measurements pending

## 1 November 2026 — Measured CPU inpainting improvements

## 1 November 2026 — Further hashing measurements and completed latent pairs

The current ordinary API pairs use the same 512-square formula photograph,
eight threads, F32 and stock 20 requested/19 executed timesteps, with one first
image and three warm images per arm. These are raw observations on one shared
CPU host in fixed run order; their performance qualification flags remain false.
Loading includes digest verification and initialization after independent
pre-run file hashing, so the files may already be cached. It is not cold-storage
timing. Model loading is outside the image measurements.

| Profile | Load/validation s, one observation | First image s | Three warm samples s | Warm median s |
| --- | ---: | ---: | --- | ---: |
| PixelHacker eager | 16.536 | 314.108 | 310.958, 311.827, 306.760 | 310.958 |
| PixelHacker graph/GEMM/GLA plus SHA | 3.196 | 149.553 | 144.243, 141.174, 145.701 | 144.243 |
| Moebius existing local/GEMM | 4.973 | 166.949 | 142.796, 139.512, 266.263 | 142.796 |
| Moebius local/GEMM plus depthwise/SHA | 1.277 | 392.587 | 134.088, 181.397, 195.887 | 181.397 |

PixelHacker's observed median ratio is 2.156. Every repeat within an arm is
identical; candidate versus eager passes fixed native RGB budgets with maximum
filled-channel difference 1, mean 0.0000949436, PSNR 88.356 dB and zero known
channel errors. This does not qualify the unavailable original CUDA/FLA model.
Process peak RSS is 4,478,836/6,275,732 KiB for eager/candidate. Moebius's eight
outputs are identical, with process peaks 3,733,784/3,727,376 KiB. Its candidate
median is 27.03% slower and both series are noisy under competing work; no
complete-image benefit is qualified. Depthwise stays outside the main preset.

The separate SHA component test alternates three samples per arm over a fixed
32 MiB memory buffer: scalar median 119.284250 ms, SHA-NI 25.468902 ms,
**4.6835 times** the throughput with identical digests. The eligible Moebius
depthwise operator screen has a weighted median ratio of 7.0836, separate from
image inference. The private 128 MiB workspace screen shows mixed results,
including variation in its unchanged control, so CPU production remains 32 MiB.
No resolution, weights, precision, schedule or quality threshold was reduced.

See the [PixelHacker API record](tests/results/inpainting/pixelhacker-api-cpu-2026-11-01.json),
Moebius API record (receipt retained on the research branch feat/issue71-latent-qual, path tests/results/inpainting/moebius-api-cpu-2026-11-01.json),
SHA component record (receipt retained on the research branch feat/issue71-latent-qual, path tests/results/inpainting/sha256-cpu-2026-11-01.json) and
[complete guide](docs/inpainting-optimization-results.md). CUDA/Metal and broader
image-quality/performance qualification remain separate. Earlier samples and
failures below are preserved as historical evidence.

## 1 November 2026 — Earlier measured CPU inpainting improvements

Actual Release/native CPU measurements on an AMD EPYC9V74 worker with an
eight-CPU quota and8GiB memory limit now supersede the earlier source-only
status below. Timings are ordinary image API calls with preprocessing and
composition, without stage observers. Model loading/validation and cold calls
are recorded separately. These measurements do not establish CUDA/Metal
performance or cross-machine throughput.

| Engine / geometry / threads | Eager warm ms | Portable graph warm ms | Optimized CPU warm ms |
| --- | ---: | ---: | ---: |
| MI-GAN256 /256² /4 | 1,072.62 | 1,015.62 | 411.60 |
| MI-GAN256 /256² /8 | 895.01 | 602.97 | 273.62 |
| MI-GAN512 /512² /4 | 2,169.13 | 1,927.51 | 697.67 |
| MI-GAN512 /512² /8, quiet confirmation | 1,604.95 | 1,259.96 | 495.24 |

Each table median uses five warm calls in one context after a cold call.
MI-GAN's new kernels preserve every captured native stage byte and pass the
20-case original-model panel at both resolutions.
The initial contended MI512/eight-thread group is retained as diagnostic evidence and excluded from the
admitted table; explicit quiet confirmations supply the stated replacements.

See [the complete results](docs/inpainting-optimization-results.md),
[MI-GAN evidence](tests/results/inpainting/migan-cpu-2026-11-01.json),
operator evidence (receipt retained on the research branch feat/issue71-latent-qual, path tests/results/inpainting/cpu-components-2026-11-01.json)
for exact hashes, samples, cold/load timings, memory, gates and limits.
The complete results also distinguish latent component gains from actual
image-level speed and numerical qualification. Peak process memory is not
the same as stored model size or graph arena bytes.

## 1 November 2026 — Earlier inpainting device graph source-only status

The new `CRISPEMBED_INPAINT_GRAPH=1` path removes per-layer host activation
roundtrips from latent inference and per-call graph allocation from
MI-GAN. Latent sampling uploads a 320-float timestep embedding and four DDIM
coefficients per iteration (1,296 bytes), while the sampled/masked latent and
mask remain on the selected backend. Strict F32 and explicit mixed GPU paths
are independently gated. CPU graph plans and worker pools are cached.

These are implementation properties, not measured speedups. At this earlier source-only stage, the CPU,
CUDA and Metal paths had no observed native/model timings or peak-memory
measurements. The executed CPU results above supersede that status. Use the
[manual graph qualification](.github/workflows/inpaint-graphs.yml),
[original replay driver](tools/ci-heavy/inpaint_graph_replay.py) and
[benchmark contract](docs/inpainting-ggml-graphs.md) to collect evidence.
Keep compile/load, first-call and steady-state latency separate; retained
observer graphs are excluded from performance timing. Report actual peak
RAM/VRAM separately from ggml graph-allocation bytes. No performance default
is promoted without full-model numerical/image acceptance on the same device.

## 1 November 2026 — Inpainting source profiles, measurements pending

At this earlier stage, the MI-GAN512, Moebius and PixelHacker source
implementations had no measured native latency or peak process memory.
The latent original tensor census gives approximately 1.24 GB of F32 payload for
Moebius plus its VAE, and 3.78 GB for PixelHacker plus VAE; these are stored-weight
figures, not working-set measurements. The shared CPU implementation bounds
convolution patch workspaces and reuses mmap when available. Those mechanisms
do not establish a speed or RAM claim. See the
[engine/reuse guide](docs/inpainting-engines.md) and the manual original/native
workflows before collecting a same-host baseline. Existing MI-GAN256 synthetic
reference results do not qualify these profiles or realistic subtitle removal.

## Unlimited-OCR-2 and MiniCPM-OCR CPU timings (28 October 2026, Kaggle 4 vCPU)

| engine | page | variant | seconds | note |
| --- | --- | --- | --- | --- |
| Unlimited-OCR-2 | paragraphs/table/german | F16 untiled, fast | 77-87 | [trial](tests/results/unlimited-ocr2/trial.json) |
| Unlimited-OCR-2 | same | F16 tiled, fast | 297-317 | original PyTorch 112-118 s (tiled by default); speed fix pending |
| Unlimited-OCR-2 | same | Q8_0 untiled / tiled, fast | 46-49 / 171-175 | Q8_0 tiled not exact on 2/4 pages |
| Unlimited-OCR-2 | receipt, tiled | F16 exact vs fast decoder | 2453 vs 381 | identical IDs |
| MiniCPM-OCR | line / para-en / table / tall / tiny | F32 | 120 / 369 / 358 / 1401 / 55 | [parity](tests/results/minicpm-ocr/native-parity.json); stage benchmark pending |
| MiniCPM-OCR | same | F16 | 121 / 509 / 487 / 1707 / 64 | slower than F32 on this CPU |

Peak RSS: Unlimited-OCR-2 Q8_0 6.9-7.4 GB, F16 10.3-12.8 GB.

## 27 October 2026 (late) — MoEdern 27M/115M public, fast path, 1.5M SciFact

| Scope | Cases | Worst abs | Receipt |
| --- | --- | --- | --- |
| 27M C/C-repeat/Python/CLI | 10 | 4.474878e-7 | [public-27m](tests/results/moedern-colbert/public-consumers-27m.json) |
| 115M C/C-repeat/Python/CLI | 10 | 2.831221e-7 | [public-115m](tests/results/moedern-colbert/public-consumers-115m.json) |

Fast path `CRISPEMBED_MOEDERN_FAST` (default off), unchanged gates: 27M 4.7x at 2
threads/5.5x at 4, 115M 3.1x/3.6x. 27M author-runtime compare (2 threads, portable,
F32): CrispEmbed C default 2.0 docs/s, fast 10.3 docs/s, author wrapper default 9.1
docs/s ([compare](tests/results/moedern-colbert/vago-runtime-compare-27m.md)); the
default path rejects 4 threads. The [115M compare](tests/results/moedern-colbert/vago-runtime-compare-115m.md)
predates the fast path; rerun pending. Author arms have equal IDs on 9/10 cases vs the
original. Diagnostic only.

1.5M SciFact (300 queries/5,183 docs, published GGUF): NDCG@10 0.6973, MRR@10 0.6664,
Recall@100 0.911 ([receipt](tests/results/moedern-colbert/scifact-quality-1p5m.json)).
No original ranking; evidence only, no gate.

## 27 October 2026 (late) — Unlimited-OCR-2 native CPU/F32

| Case | Tiled | IDs exact | Text exact | Max box diff | Fast IDs = exact | Fast speedup |
| --- | --- | --- | --- | --- | --- | --- |
| small-untiled | no | yes | yes | 0 | yes | 2.737x |
| para-en | yes | no (first diff 7) | yes | 3/999 | yes | 6.819x |
| table | yes | no (first diff 4) | yes | 3/999 | yes | 6.496x |

Receipts: [untiled](tests/results/unlimited-ocr2/native-untiled.json),
[tiled](tests/results/unlimited-ocr2/native-tiled.json),
[fast](tests/results/unlimited-ocr2/fast-decoder.json). Wall times include model
load (table exact/fast 1600.247/246.339 s). Greedy, Linux x64. No quantized, GPU or
multi-page numbers; merged tiling fixes are unvalidated.

## 27 October 2026 — UltraBERT SciFact native-v3 retrieval

[Full frozen SciFact](tests/results/ultrabert/scifact-native-v3.json), run 40452077037:
300 queries/5,183 documents, 10,966 vector comparisons, zero failures. Original and
native NDCG@10 0.7667047800710401, MRR@10 0.7290066137566137, Recall@100 0.975;
degradation 0.0, top1 agreement 1.0. Not release qualification; strict stage debt
(183 F32/1,294 F16) remains.

## 27 October 2026 — MoEdern 27M/115M native and 1.5M public consumers, CPU/F32

| Scope | Cases | Worst abs | Min row cosine | Receipt |
| --- | --- | --- | --- | --- |
| 27M native, frozen IDs | 10 | 5.364418e-7 | 0.9999999999986432 | [native-27m](tests/results/moedern-colbert/native-27m-parity.json) |
| 115M native, frozen IDs | 10 | 2.980232e-7 | 0.9999999999994299 | [native-115m](tests/results/moedern-colbert/native-115m-parity.json) |
| 1.5M seven public consumers | 10 | 6.258488e-7 | 0.9999999999972198 | [40470702013](tests/results/moedern-colbert/public-consumers-1p5m.json) |

Gates 0.002/0.99999/0.002. Largest MaxSim deviation: 27M 2.84e-7, 115M 3.80e-6
(both q-markers|d-unicode). Original stage arrays 271 (27M)/663 (115M). Packed 1.5M
GGUF 7,037,952 bytes; 27M/115M conversions 108,499,776/458,794,208 bytes. Linux x64
CPU F32 only; no latency/RSS, retrieval quality, 27M/115M tokenizer or public roles,
quantization or GPU.

## 27 October 2026 — SystemOne public consumers, CPU/F32

Six consumers (C/Python/CLI/HTTP/Rust/Dart), four frozen batch1 requests, complete
typed responses exact; llamafile root profile 227 stages, no failures
([40463407332](tests/results/josev2b/public-consumers.json)). Packed GGUF
7,659,180,448 bytes. No timing, quantization or task quality.

## 27 October 2026 — Unlimited-OCR-2 original reference only

Original CPU/F32 decode (Triton CUDA-only, torch fallback): small-untiled 640x480
65 tokens, para-en 1024x768 117, table 1024x768 97; no cap hit
([reference](tests/results/unlimited-ocr2/original-reference.json)). The native
decoder is not validated (first runs crashed; ODR fix applied, re-run pending), so
there are no native numbers.

## 27 October 2026 — MoEdern1.5M full raw-text CPU/F32

[Ten raw-text cases](tests/results/moedern-colbert/text-composed.json) pass all
twenty original all/selected vector comparisons and three MaxSim pairs. Final
maximum absolute error is6.332993507e-7 (q-de), RMS9.941485920e-8, minimum cosine
0.9999999999968416 (d-unicode). q-de original absmax/L2 are0.3296401203/5.656854263.
Score errors are1.9073486e-6/3.8146973e-6/1.1444092e-5. Final files exactly match
prior native-v2 hashes. This authored panel is not representative retrieval
quality or larger-variant/quantization proof; [review scope](tests/results/moedern-colbert/text-composed-review.json).

## 27 October 2026 — Josev composed CPU/F32 scope

The [four-case raw-request panel](tests/results/josev2b/composed-text-panel.json)
passes227 original-stage comparisons and all complete typed responses. Worst
absolute error0.0006259084 occurs at mixed-de final norm; minimum cosine is
0.9999999984746153. Logit/probability maxima are0.0000168085/0.00000214577;
lexical means differ by at most0.00000000186265. Ordinal error is below0.000003517.
Actual ordinary/observed/repeat panel commands take111.64/110.28/111.79 seconds,
each running all four cases, not a per-request or warmed throughput benchmark.
No independent decision-quality, GPU backbone, packed/public or quantized
qualification follows. Exact evidence and raw-array inspection limits are in
[the review](tests/results/josev2b/composed-text-review.json).

## 27 October 2026 — MoEdern1.5M native CPU/F32

[Reviewed native-v2](tests/results/moedern-colbert/native-v2-review.json) passes
177 checks and three MaxSim pairs. Worst intermediate d-de layer1.ffn.output:
absolute0.000267028809, RMS6.24332e-6, original/native L2335.048329/335.048156,
original absolute maximum147.012085. Global minimum row cosine0.999999999956525.
Worst final-vector error6.33299351e-7; largest MaxSim error1.14440918e-5.
No per-forward latency or peak RSS is established by this receipt. Tokenizer,
public-text, representative retrieval and wider-model qualification are separate.

## 27 October 2026 — Josev backbone component and Unicode tokenizer scope

[Backbone104-stage evidence](tests/results/josev2b/backbone-f32.json) uses fixed
absolute0.002/minimum row cosine0.99999. Worst error0.000625908375 is mixed-de
final_norm; global minimum cosine0.9999999984746153 is null-and-options layer14.
At the worst stage, mean error1.00358e-5, RMS1.70337e-5 and original/native L2
2838.41061765/2838.41068105. F32 text weights occupy7.527GB decimal;
144.924s probe time includes eight prefills, with peak Linux RSS5817.828MiB.
This is neither end-to-end decision latency nor representative task quality.
[Unicode token A/B](tests/results/ultrabert/unicode-pretoken-ab-v1.json) proves
all5,483 token streams only; numerical embeddings and retrieval remain pending.

## 27 October 2026 — Josev head numerical parity, CPU and CUDA

[Original-first head results](tests/results/josev2b/head-cpu-cuda-review.json):
all123 captured stages per backend pass fixed0.002/0.99999 gates. CPU/CUDA worst
absolute errors1.14440918e-5/7.62939453e-6; minimum row cosines
0.9999999999999097/0.999999999999971. Probability maxima5.96046e-8/8.94070e-8;
all eight complete typed responses match exactly. These are component results
from frozen original backbone inputs, not composed inference or task quality.
The24.97s panel includes controls/comparators;582,276KiB is largest Linux child
RSS, not total GPU memory. No end-to-end speedup or throughput is established.

## 27 October 2026 — bounded audits, unchanged qualification limits

The [eight-grid/gate Ovis review](tests/results/qwen35-ocr/ovisocr2-four-grid-interpolation.json)
passes existing calibrated gates with exact owning IDs/text/EOS. Boundary
F32/F16 norm max0.00363088/0.00338554 remains above strict0.002; square error
increases slightly. Global interpolation stays off; neither2048 nor other
shared profiles are qualified. Current four-thread original versus two-thread
native timings are not paired speedup evidence.

[WASM layer3 attribution](tests/results/packaging/wasm-layer3-attribution-v1.json)
retains exact ordinary/observer/historical anchors. Twelve identical-input
projections match converted activation bytes/scales and have max error≤1.431e-6.
Composed FFN-up/GELU/down errors are0.000572562/0.000356972/0.003311038;
layer output0.002918929. This does not qualify the rejected whole-model panel
or identify a same-input projection-kernel defect; rounding stays off.

[Josev's original](tests/results/josev2b/original-review.json) takes39.46s for
four scoped CUDA/F32 cases, peak CUDA allocation9,082,022,400 bytes. This is
original-only session evidence, not native performance. The122-tensor head
contains30,472,708 scalar elements; actual converted GGUF size/native parity
must be measured remotely before any claim.

[SciFact tokenization](tests/results/ultrabert/scifact-tokenizer-diagnostic-v1.json)
retains24 clipped and25 full mismatches among5,483 inputs. No corrected corpus
embeddings or retrieval scores are available. [MoEdern's corrected observer](tests/results/moedern-colbert/corrected-observer-continuity-rejection.json)
rejects cross-run original SDPA drift; no native parity/performance claim follows.

## OvisOCR2 bounded decoder cache — 25 October 2026

[Reviewed actual data and preserved-vector reanalysis](tests/results/qwen35-ocr/ovisocr2-weight-cache.json)
use published F16`d3a733a5...`, one frozen448×448 owned PNG, nine IDs/EOS and
three alternating OFF/ON pairs. Each arm starts a fresh process/context, loads
weights, then recognizes twice with two native threads. AMD EPYC7763, four
logical/affinity CPUs, GNU13.3.0, portable CPU/BLAS-off build, unchanged ggml.
Profiling is off. Initialization is separate; cold means the **first recognition
after loading**, not cold disk/download. OS file-cache state is uncontrolled.

| Measurement | OFF median | ON median | Median paired ON/OFF |
| --- | ---: | ---: | ---: |
| Initialization seconds | 0.482765 | 0.482325 | — |
| First recognition seconds | 53.793086 | 52.248141 | 0.972657 |
| Repeated recognition seconds | 52.633524 | 52.486827 | 0.992029 |
| Fresh-process peak RSS KiB | 3,478,364 | 3,734,556 | — |

Ratios are the median of individual pair ratios, not the ratio of the two
median times. Cold pair ratios are0.970379/0.996396/0.972657; warm ratios are
0.950154/1.006048/0.992029. The warm median reduction is only0.797%, and one
pair is slower. Median paired RSS increase is256,232KiB (about250.2MiB).
A separate OFF/ON process pair initializes two contexts, runs first/repeat/
independent/survivor calls and reaches5,192,404→5,724,032KiB peak RSS
(about4.952→5.459GiB; increase531,628KiB). Process RSS includes load and all
calls, not a per-layer allocation. The256MiB retained-buffer budget excludes
weights, graph/conversion scratch and small cache metadata.

All20 benchmark outputs/IDs/EOS/confidences/means are exact across arms.
All14 numerical/API arms per setting and1,662 raw on/off pairs are positive
under unchanged original calibration; each decoder-ON arm has54 entries and
540 hits, exactly256MiB retained. The separate [eleven-case quality run](tests/results/qwen35-ocr/ovisocr2-weight-cache-quality.json)
preserves all1,841 first-F16 outputs and scores. The initial workflow fails
only in its manifest adapter; a separate hosted reanalysis rehashes all3,324
preserved vectors without repeating inference. Both original failures remain
archived. Four raw strict vision flags per precision remain visible.

The experiment remains **default-off**. This small warm gain with increased RSS
is not a broad speedup or adoption result, and is not other-model/platform,
larger-input, quantized, runtime-release or app qualification. The full970MiB
head cannot fit the default budget and still follows the original path.

## OvisOCR3 bounded fidelity and interface diagnostics — 25 October 2026

[Native14](tests/results/qwen35-ocr/ovisocr3-native-model.json) passes F32/F16
against943 original stages; [native F16 eleven-case capture](tests/results/qwen35-ocr/ovisocr3-f16-quality.json)
matches all1,679 source IDs/raw text/stops/caps. Ten cases reach EOS; original
and native two-column both cap1024 without EOS (raw CER0.52365/WER0.83993).
Eight authored cases have zero raw CER/WER. Model qualification remains false.
Selected probabilities are finite/aligned, with max native-versus-original F32
absolute difference0.00024628627 and max mean difference0.00003014292; they
are not bit-exact. Driver RSS excludes native child memory, so it is not a
native inference memory measurement. No paired Ovis3 speedup is established.

[All29 public diagnostic checks](tests/results/qwen35-ocr/ovisocr3-public-diagnostic.json)
pass across six interfaces. C/Python mean confidence is0.9994447827339172 with
nine values; Rust/Dart use the unchanged1e-5 budget. Existing CLI/HTTP rounding
budgets remain0.0006/0.00006 (max public mean error0.00044478273). These are
bounded text/confidence/ABI/cache/gate/profile checks on the owned readable
image, not OCR benchmark or model-quality qualification. F16 GGUF size is
1,717,223,072 bytes. Publication and a model alias remain blocked by the original
completion failure; raw vectors/models stay hosted.

## OvisOCR2 bounded larger-input audit — 25 October 2026

[Four-case evidence](tests/results/qwen35-ocr/ovisocr2-larger-inputs.json) preserves
all raw/calibrated numerical flags. Frozen control and1024/1200 patches pass14/14
arms. The2048 boundary passes8/14: six composed decoder arms first fail final
prefill normalization, max0.00394558907 F32/0.00438690186 F16 versus replay with original
prepared embeddings0.000289916992/0.000239372253. Norms round3187.82251 on both sides and
cosine rounds1.0; calibrated ratios1.073/1.193 still reject. All nine IDs/raw text/
EOS match at every size. The source adds a blank line: raw CER1/15, WER0;
whitespace-normalized CER/WER0. No2048 numerical qualification follows.

The recorded AMD EPYC7763 host exposes four logical CPUs. Native owning calls
use two threads; initialization and recognition are separate below. Fresh-process
RSS includes model load and recognition, without large reference arrays.

| Input / patches | Native F16 recognition s | Initialization s | Process peak RSS GiB |
| --- | ---: | ---: | ---: |
| 512x512 /1024 | 80.660 | 0.475 | 3.36 |
| 640x480 /1200 | 104.080 | 0.473 | 3.40 |
| 1024x512 /2048 | 311.293 | 2.246 | 3.58 |

Original HF capture uses **four** threads, includes framework/array-dump work and
has different timing boundaries, so its71.23/79.79/121.13 process seconds are
not a paired speed comparison. Native intermediate-audit processes use much more
memory than owning calls; the failed F32 native-vision arm reaches9,762,208 KiB.
Its GNU-time resource file includes a nonzero-exit prefix; the independent review
retains that fact and recovers the measurements. Large raw arrays remain hosted.
These are single owned text samples at each geometry, not dense-page throughput,
full upstream resolution, OCRBench/OmniDocBench or GPU qualification.

## OvisOCR2 attention-F16 / FFN-Q4 — 25 October 2026

The independently reviewed [selective attempt](tests/results/qwen35-ocr/ovisocr2-q4-attention-f16-quality.json)
keeps401 tensors byte-identical and quantizes72 FFN matrices. It saves22.1% file
size (1.337GB versus1.717GB), but is rejected under unchanged numerical and
independent-document screens. All11 reach EOS. First source-fed QKV has cosine1
and max error0.0000133514404 in both F16 and candidate; the first full decoder
layer has global cosine0.999563217 but max error0.0328894854 and local minimum
cosine0.997915924. Component parity does not establish decoded quality.

| Document metric | Frozen F16 | FFN Q4 / attention F16 |
| --- | ---: | ---: |
| Receipt content CER / WER | 0.0533854 / 0.222222 | 0.0703125 / 0.319444 |
| Two-column raw CER / WER | 0.1351895 / 0.1870504 | 0.1395505 / 0.2086331 |
| Receipt output IDs | 882 | 473 |
| Two-column output IDs | 697 | 701 |

Receipt/table presentation also changes; do not compare per-call times as an
equal-output speedup. [Selection v2](tests/results/qwen35-ocr/ovisocr2-quant-attempts-v2.json)
retains F16. Earlier Q8, plain Q4 and calibrated Q4 failures remain archived.

The separately frozen Ovis presentation view preserves all raw scores and
strict-v1 failures while parsing integer table borders. Original GPU content
CER/WER is0.0533854/0.2222222 for the receipt,0.1110366/0.1870504 for two-column,
and0/0 with all15 inventory cells exact. Receipt/two-column tables lack complete
cell annotations, so those are content scores rather than table correctness.
[Original-only presentation evidence](tests/results/qwen35-ocr/ovisocr2-vllm-quality-presentation.json).

## 2026-10-23 — Ovis controlled original GPU quality, bounded timing only

The eleven-case original T4/FP16 quality reference completes every EOS within
256-token authored/1024-token document caps. Per-case forward wall times include
31.292s for the first short case with compilation/warmup; subsequent authored
cases take0.163–0.265s. The receipt/two-column/inventory calls take9.121/7.190/1.805s.
These are one unpaired session with different output lengths, not a speedup or
throughput benchmark. Initialization/package installation is separate.

Reported maximum RSS3,049,472KiB is for the calling process; it excludes the
separate vLLM engine child. Its Torch CUDA allocator figure likewise excludes
that child. Device snapshots11971MiB include the engine's reserved arena and
are neither model-weight size nor measured peak memory. Preserve those scopes.
All eight authored cases have WER0 with paragraph-break CER; document quality
and the initial strict table-attribute parse failures are in the
[full original reference](tests/results/qwen35-ocr/ovisocr2-vllm-quality-reference.json).
No native or quantized quality/performance is established by this measurement.

## Original/native Ovis frontend parity — 23 October2026

Hosted40017014043 atccb6059a compares784/840/864 original packed-image patches
against the native frontend. All packed values match exactly (max absolute0);
L2 norms are634.810075,646.223554 and641.359650 on both sides. Grids, IDs,
attention masks, modalities and625-byte template match exactly. Twelve original
Unicode token-ID/decoded probes and profile/stop/gate controls pass. This is
frontend correctness, not model decoded quality, latency, maximum-resolution or
quantization qualification. [Producer and independent review](tests/results/qwen35-ocr/ovisocr2-frontend.json).

## Paired LFM2.5 Encoder F16 dense API performance — 23 October2026

Pinned recipe7a17864f/v2 completes CPU/CUDA/CUDA/CPU blocks on a Kaggle Tesla
T4/CUDA12.8 session using the unchanged898af2c2 runtime, official F16 checkpoint
and original15-case references. Each block uses two threads, two warmups and
seven timed ordinary dense API calls per case. Times include Python FFI/output
copy and completed native computation; initialization and reference checks are
excluded. Medians below pool14 measurements per backend/case.

| Tokens / case | CPU median ms | CUDA median ms | CPU/CUDA |
| --- | ---: | ---: | ---: |
| 1 / case6 | 21.723 | 6.240 | 3.48× |
| 9 / case0 | 136.542 | 4.889 | 27.93× |
| 20 / case13 | 304.819 | 11.026 | 27.64× |
| 649 / case14 | 9667.336 | 80.488 | 120.11× |

All15 cases have lower CUDA medians in this session, ranging3.48–120.11×.
This is a paired host-specific comparison; CPU model/clock, VRAM, concurrency
and throughput were not captured. Process peak RSS is at most1,136,992KiB CPU
and788,272KiB CUDA, including initialization and quality probes. RSS is not GPU
memory. Actual scheduler probes show zero/180 CUDA matmul assignments for the
CPU/CUDA arms. No full GPU-residency claim follows.

Independent review checks the exact pinned recipe/worker hashes, all18 frozen
file declarations against the prior full audit, four raw block hashes/content,
selected log hashes and all60 timing rows/420 samples. Within each backend,
output vector hashes repeat across both blocks. Reported raw CLS minimum cosine
is0.999999241 CPU/0.999996043 CUDA; worst relative error is0.126959%/0.290247%,
within unchanged gates. Raw CLS arrays were not retained by this timing recipe,
so those numerical metrics were not independently recomputed; the separate
594-check full-stage audit remains the numerical evidence. Dense repeat and
normalization assertions pass in the pinned worker. This is not retrieval/task
quality and does not change GPU defaults.
[Full producer and independent review](tests/results/lfm2-encoder/cuda-f16-performance.json).
Initial v1 build timeout before inference remains preserved in
[the initial receipt](tests/results/lfm2-encoder/initial-cuda-performance-timeout.json).

## UltraBERT actual Rust/Dart wrappers — 23 October2026

Both wrappers pass all seven original text rows/21 pooled checks each in
39979622930 at391df2ca: raw CLS max6.723403930664062e-5, dense-normalized
max5.941838026046753e-7, normalized-token CLS max6.07222318649292e-7; minimum
cosine0.999999999994188. All original0.99999/0.002 gates, IDs, error/recovery
and value-parsed gates remain unchanged. Source/library/expected-vector/artifact
bytes and every metric are independently reviewed. [Evidence](tests/results/ultrabert/public-bindings.json).
This qualifies the512-token CPU/F32 binding path; full183/1294 intermediate
failures, public pairs, broad task quality/GPU/quantization/release gates remain.

## UltraBERT owned retrieval smoke — 23 October2026

Original-first39950831201 at812e56e5 uses pinned SentenceTransformer6.0.1 CPU/F32,
then actual native source4be9f864 with a fresh portable two-thread CPU library.
On eight frozen owned queries/24 documents, both achieve Recall@1=MRR@10=
NDCG@10=1.0 with all eight top1 choices equal. Minimum original top-two margin
is0.01906667162. All32 input IDs match;64 vector comparisons pass0.99999/0.002.
Raw CLS max7.343292236328125e-5, normalized max5.513429641723633e-7; respective
minimum cosines0.9999999999990196/0.999999999999019. Every score/vector record,
source fingerprint and artifact byte is independently checked. [Evidence](tests/results/ultrabert/retrieval-smoke.json).
This is an authored smoke, not representative MTEB/BEIR or latency/RSS evidence.
The183/1294 intermediate failures remain; no F16/quantized/GPU/32K promotion.

## UltraBERT actual F32 public-text pooled parity — 23 October2026

Hosted39943940607 at4be9f864 uses normal model loading and actual text APIs on
six original cases/seven rows, including explicit query/Unicode/empty/window and
sequential padded-batch inputs. All twelve raw/normalized CLS comparisons pass
unchanged0.99999/0.002: raw max6.72340393e-5, normalized5.94183803e-7, minimum
reported cosine1.0 (rounded, not bitwise equality). Repeat/batch/context/prefix,
rejection/recovery and actual Python/CLI/HTTP checks pass. [Raw report and limits](tests/results/ultrabert/public-f32-api.json).
This is a bounded CPU/F32 profile with512 tokens; no pair/reserved-token/F16/
quantized/GPU/Matryoshka or broad retrieval quality claim follows. Existing strict
183 F32/1294 F16 failures remain. The independent owned retrieval39950831201 passes its separately frozen
vector/ranking/gold gates above; broad benchmark qualification remains open.

## PosFormer released-default parity — 23 October2026

Source790f9a6b, now merged via75e87ea6, passes actual Linux unset/default versus
the frozen published0.17.12 binary oracle on all50 IDs/text/EOS/confidence values
in39933245147. Earlier actual-binary comparison retains maximum confidence
absolute drift2.0265579223632812e-6; no general bitwise claim or fitted tolerance.
Recognition remains7/50. Both bounded five-case/five-step exported-F32 reference
paths pass their unchanged per-arm budgets; original training-checkpoint/full-
sequence parity and general handwriting quality remain unresolved.
[Raw evidence and source/log limits](tests/results/posformer/released-default-validation.json).
All source790f9a6b Build/Flutter/WASM/style/security checks pass. This qualifies
the source default; actual successor assets/consumer checks remain separate and
published/app0.17.12 is unchanged.

## UltraBERT M1 original replay and pooled-output limits — 23 October2026

M1 CPU/Accelerate, Torch2.14.0/Transformers5.16.1: four arms ×seven cases in63.45s,
peak RSS1.90GiB, no new system swapouts. All arms identical; MKLDNN unavailable.
Final-hidden error reaches0.005791664 versus frozen Python (Linux0.007454872),
while raw CLS max is6.5207481e-5 and normalized6.4133201e-7. These are original
Python reproducibility measurements, not new native or task measurements.
Full [producer](tests/results/ultrabert/reproducibility-m1.json) and
[review](tests/results/ultrabert/m1-independent-review.json) preserve all stages.
No cosine was measured by the M1 diagnostic.

Existing native F32 seven-case pooled vectors have reported minimum cosine1.0,
raw max6.72340393e-5 and normalized max5.94183803e-7; both pass original budgets.
F32 final-hidden reaches0.0083770752 and183 intermediate failures remain.
F16 raw CLS max0.0185089111 fails seven cases, normalized max0.000181317329
passes; cosine alone conceals that distinction. Its1294 intermediate failures
remain. Small pooled F32 errors justify a separately scoped public-API/retrieval
qualification, not silent relaxation of the full-model audit or F16 promotion.

## 23 October2026 — CUDA F16 and actual released-runtime compatibility

LFM2 Encoder's frozen15-case F16 audit passes297 direct checks each on CPU and
CUDA T4, exact vocabulary/IDs and15/15 mask predictions. CUDA hidden minimum
row cosine0.99957070, maximum relative error0.329331%; logits0.99999889/0.170478%.
The unchanged suite gates pass; CPU metrics reproduce prior F16 records. CUDA
scheduler participation is verified, not full GPU residency or speed.
[Report](tests/results/lfm2-encoder/cuda-f16.json), [scope/table](docs/lfm2-encoder.md#cuda-f16-reference-audit--23-october2026).

Actual published Linux0.17.12 and current opt-in PosFormer agree on all50 frozen
case token IDs, text and EOS stops.100 existing step logs independently verify.
Confidence arrays have equal shape;44 cases differ in float bits, worst absolute
2.0265579223632812e-6 and mean-confidence2.384185791015625e-7. No bitwise claim or
new fitted confidence tolerance. Direct calls also match the earlier hosted
consumer text outputs. Local memory stayed below100MiB/process under explicit
resource caps; shared-host durations are not a performance comparison.
[Complete released-binary evidence](tests/results/posformer/released-compatibility.json).
Default/package/consumer release qualification is separate from this measurement.

## 23 October2026 — Local operators and original replay remain distinct

Corrected native audit39009703362 completes14 arms/700 exact controls and retains
all183 F32/1,294 F16 ordinary numerical failures. Additional original-input
SiLU/product/down probes pass21/21 F32 and15/21 F16; all six F16 failures are down
projections against original F32 targets (worst1.12353516). This does not select
a quantization recipe, establish independent retrieval quality or waive the
strict0.99999/0.002 gates. [Full local report](tests/results/ultrabert/local-operator-audit.json).

Original-backend39915714794 completes four thread/MKLDNN alternatives and checks
loaded selected-parameter bits against the checkpoint. Each of seven cases first
differs at layer0 Q;287 captured stages differ in every arm. Largest first-Q
absolute difference is 2.86102294922e-06; final-hidden differences reach
0.00745487213135 on the long cases. MKLDNN switches are identical at fixed
threads; thread changes alter document outputs but recover no frozen reference.
F64 diagnostics also do not restore all frozen values. The earlier report has
no separate final CLS measurements; those are explicitly required in the
[updated M1 handover](docs/handover-m1-validation.md). These controls establish
neither a hardware/reduction cause nor a native runtime correction.
[All backend records](tests/results/ultrabert/reproducibility.json).

PosFormer draftPR72's initial Linux/macOS public-API runs retain7/50 original
exact matches and38 changed opt-in transcriptions. Unset/zero preserve every
baseline output. Corrected Linux39918191021 passes the bounded five-case/five-step exported-F32
reference in default/scalar arms: each45 encoder/275 decoder records and25
argmax comparisons. Worst encoder abs0.00198864937 default and3.81469727e-6
scalar, within original per-arm budgets. Full original-checkpoint/sequence
quality remains unproved; the initial trace-anchor failure is retained.
No speed, general recognition improvement, default adoption or release claim.

## Completed build and tokenizer qualification — 17 October 2026

The repaired wheel workflow passes all4 platform legs/23 actual installed native
loads/C-ABI checks and aggregation. [Evidence](tests/results/packaging/wheel-matrix.json)
records exact sources/producer hashes and remote-artifact limits; it is no model
latency/quality result or new runtime release.

UltraBERT native BPE/test-only templates reproduce8/8 original ID/mask rows;
both wrong terminal-SEP/ID-zero-mask alternatives fail8/8.
[Report](tests/results/ultrabert/tokenizer-audit.json). Tokenizer parity does not
waive the ordinary intermediate failures below or establish production loading,
retrieval quality, long-context behavior, latency or memory. Same-input local
operator run39008070299 remains queued; strict isolated/full replay failures are
retained separately, with cause unproved.

## UltraBERT first native prepared-ID panel — 17 October 2026

[Native audit38997900303](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38997900303)
atc32ea78915074f27648e578f3c50684459230228 completes all14 arms over seven
frozen original cases. Original run identity, complete archive/tensor payloads
and both whole GGUF files reproduce exactly. All700 input/mask/position controls
pass. All14 raw logs independently reparse; the complete initial report and
all1,477 failed numerical stages remain in
[initial-native-parity.json](tests/results/ultrabert/initial-native-parity.json).
The workflow fails the unchanged0.99999/0.002 gates after collecting all arms.

| Storage | Failed numerical stages | Minimum stage cosine | Worst stage abs | Minimum raw CLS cosine | Worst raw CLS abs | Worst normalized CLS abs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F32 | 183 | 0.999999762 | 0.0183315277 | 1.0 | 6.72340393e-05 | 5.94183803e-07 |
| F16 | 1294 | 0.999478936 | 1.43066406 | 0.999999642 | 0.0185089111 | 0.000181317329 |

F32 final CLS cosine rounds to1.0 in every case, but only empty/query have zero
intermediate failures. Document, Unicode and pair retain29 each; boundary/padded
retain48 each. First captured nonzero errors occur at layer0 Q projections or
attention norm (roughly3.6e-7–1.9e-6), before the first budget exceedance at
layer14 FFN output. Unicode's FFN-output error is0.00439453125 against reference
maximum magnitude5754.38525390625 and norms5860.17676/5860.17236. On the boundary
case, layer14 input-norm/gate/up errors are0.000340461731/0.0002617836/0.000640869141;
its FFN-output error becomes0.00816345215. Later layer17 norm reaches0.0183315277,
with native/reference norms both657.698669 at printed precision. These are
attribution observations, not a demonstrated defective operator or FP diagnosis.

F16 retains116/147/191/216/184/219/221 failures for empty/document/query/Unicode/
pair/boundary/padded. Its worst1.43066406 error is Unicode layer14 FFN output;
the worst cosine0.999478936 is layer15 FFN output on boundary/padded. All raw CLS
absolute-error gates fail, despite close cosines and normalized-vector errors.
No weight profile/default/artifact is promoted using this panel.

The completed [original-input operator audit38998432137](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38998432137) at a8b129f4
reproduces every ordinary metric from the first panel and passes all700 exact
controls. Probe-on/off metrics and exits match on all14 arms. All28 raw logs
and84 operator records independently verify; the
[complete report](tests/results/ultrabert/operator-audit.json) retains25 local
operator failures, separately from unchanged1,477 ordinary failures.

| Original-input probe | Worst F32 abs | F32 failures /7 | Worst F16 abs | F16 failures /7 |
| --- | ---: | ---: | ---: | ---: |
| Embedding → layer0 attention norm | 0.00000190734863 | 0 | 0.00000190734863 | 0 |
| Residual → layer14 FFN norm | 0.0000152587891 | 0 | 0.0000152587891 | 0 |
| FFN norm → layer14 gate | 0.0000419616699 | 0 | 0.0167541504 | 6 |
| FFN norm → layer14 up | 0.0000457763672 | 0 | 0.00855636597 | 6 |
| FFN norm → layer14 whole MLP | 0.0048828125 | 1 | 0.592590332 | 6 |
| Gate/up → layer14 SiLU/product/down | 0.00146484375 | 0 | 1.12451172 | 6 |

F32 Unicode's whole-MLP error0.0048828125 becomes0.000671386719 with original
gate/up, narrowing local projection-error amplification. Boundary's MLP error
from original norm is0.000122070312, versus composed0.00816345215; upstream
accumulation remains relevant. Passing local norms does not prove every norm
operation exact. The gate/up replay remains compound: it includes native SiLU,
multiplication and down projection, not a captured original down input. F16 also
uses converted down weights there. Next inspect those original inputs and linear
rounding without changing the frozen anchors or strict gates. No recipe is
selected from these seven cases. Task retrieval, SentenceTransformer wrapper,
native tokenization, public APIs, long context, quantized profiles, latency and
RSS remain unverified.

## UltraBERT-Embed-150M conversion and reference storage — 17 October 2026

[Hosted original reference38997562520](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38997562520)
uses the pinned151,032,576-parameter checkpoint at367d5343b5a0164d57b810cedf5de4b8983d5984.
Every one of218 tensors round-trips exactly at declared storage precision, with
all49 RMSNorm vectors retained at F32; complete records match the earlier capture-
failure run. Storage is measured, not estimated runtime RAM or speed:

| Storage | Exact bytes | SHA256 |
| --- | ---: | --- |
| Original safetensors F32 | 604,153,320 | `da8be29564b69e4f90fc8f2683e1f369c3d3575e75f7fe798643e28de02e2b9c` |
| GGUF F32 | 609,437,696 | `89478b9cbbad2fd1121be4031d760f1529c989fedf23b6b19251ba2c87422566` |
| GGUF F16 matrices / F32 norms | 307,447,808 | `93816a0fde522785bb5d6176e850ca8f991afd03f8eb8c301ef7b7373b9b0645` |

F32 cast error is zero. Maximum F16 weight cast error is0.0002409815788269043
in the token embedding; this is a weight-storage measurement, not output parity.
The original Python panel covers empty(1 token), document(9), query(24),
Unicode(21), pair(8), window boundary(262) and padded batch(2×262). All seven
hook-neutrality/mask controls pass and retain390 original stages each. Raw CLS
is preserved separately from optional L2; default SentenceTransformer wrapper
behavior and independent retrieval quality have not yet been exercised.

The [reviewed report](tests/results/ultrabert/reference-audit.json) freezes all
2,730 original stage hashes/shapes/magnitudes and seven remote archives. Native
292-numerical/50-exact comparisons per case are pending. No cosine, quantized
quality, latency, RSS,32K, GPU, or benchmark-reproduction claim is made here.

# CrispEmbed Performance

## Qwen3.5 final independent Q4 receipt/book and panel (2026-10-16)

[Receipt38951920308](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38951920308)
and [book38951924206](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38951924206)
at `8bf55424` reproduce all original/F16/weight controls and reparse all five logs
each through the tested public auditor. The same964,430,848-byte Q4 file/hash and
473 tensor schemas/286 protected payloads reproduce:186 Q4_K, one Q8 tied head and
286 F32 tensors. [Receipt report](tests/results/qwen35-ocr/quality-quant-q4-historical-receipt.json),
[book report](tests/results/qwen35-ocr/quality-quant-q4-two-column-page.json).

| Case / arm | Free tokens / stop | Raw CER / WER | Content CER / WER | Prefill / teacher-score failures | Native recognition, single observation |
| --- | --- | --- | --- | --- | ---: |
| Receipt F16 | 473 / EOS | 0.140625 / 0.13194444 | 0.03385417 / 0.13194444 | 1 / 0 | 418.251331 s |
| Receipt Q4 | 1024 / cap | 1.56380208 / 1.03472222 | Unscored: incomplete/unclosed HTML | 75 / 473 | 1014.105810 s |
| Book F16 | 683 / EOS | 0.13887957 / 0.17985612 | 0.11472660 / 0.17625899 | 5 / 13 | 630.183003 s |
| Book Q4 | 693 / EOS | 0.13854411 / 0.18165468 | 0.11472660 / 0.17805755 | 75 / 683 | 669.913446 s |

Receipt first diverges in free IDs/teacher argmax at25, changes to HTML and never
reaches EOS under the frozen1024 cap. Output has1771 characters/116 lines versus
F16's854/43, with an unclosed table and missing footer. Raw errors include markup
and incomplete transcription; ordered content/cells stay unscored. No cap or
normalization is changed after seeing the output. Book first diverges at26, with
2943 characters/19 lines versus2937/19. Full English/French text changes while
content CER happens to match; worse WER and changed text remain visible. Equal
aggregate CER is not exact recognition. Both F16 arms match original IDs/text/EOS.

First changed captured metric remains decoder inputs_embeds, with the same Q8
embedding and unchanged merger metrics. Receipt Q4 max_abs0.000375747681,
RMS0.000025963016, min-row cosine0.999983013, norms73.9296799/73.9296646; book
max_abs0.000789284706, RMS0.0000264551709, min-row cosine0.999983013, norms97.2482376/
97.2480927. Later projections also quantize; no sole causal operator is established.

| Q4 teacher-score extreme | Step | Minimum cosine at that step | Max abs | Mean abs | RMS | Native / reference norms |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Receipt minimum cosine | 232 | 0.928607225 | 4.02688026 | 0.900625527 | 1.06435061 | 1393.75195 / 1176.6001 |
| Receipt worst absolute | 131 | 0.967754185 | 6.59857178 | 0.925320268 | 1.16755712 | 2235.98877 / 2018.04211 |
| Book minimum cosine | 589 | 0.955010712 | 4.29759216 | 0.760582387 | 0.947097123 | 1345.47681 / 1536.96973 |
| Book worst absolute | 120 | 0.960525572 | 7.40867901 | 1.02114499 | 1.28705871 | 2285.07812 / 2109.75562 |

Teacher scores remain on the original473/683-token prefixes, separate from actual
1024/693-token owning-API free generation. All75/473 and75/683 Q4 failures stay
under unchanged0.99999/0.002 gates without generated-score allowance. Original F16
worst score errors remain0.00138044357/0.0060377121. Confidence compares only25/26
identical-prefix tokens: Q4 max errors0.33934384026/0.21491558413, means0.03732783375/
0.01281903691. F16 aligns473/683, maxima0.00008153169089/0.0004596538337. Complete
arrays remain retained; confidence is not OCR calibration. Timings above are one
owning-API observation per arm after load; different output lengths preclude a
paired precision speed claim. Peak RSS/incremental memory are unmeasured.

| Completed recipe panel | Storage bytes | EOS cases | Exact original ID/text cases | Prefill / teacher-score failures | Minimum score cosine | Worst score abs |
| --- | ---: | --- | --- | --- | ---: | ---: |
| F16 text / F32 vision | 1,918,139,328 | 3/3 | 3/3 | 6 / 13 | 1.000000000 (rounded) | 0.0060377121 |
| Q8 / F32 vision | 1,213,238,272 | 3/3 | 1/3 | 225 / 1,404 | 0.999256611 | 0.546159744 |
| Mixed Q8/Q6 / F16 A/B / F32 vision | 1,149,795,328 | 3/3 | 1/3 | 225 / 1,404 | 0.997738481 | 1.22282577 |
| Q4 / Q8 tied head / F32 vision | 964,430,848 | 2/3 | 1/3 | 225 / 1,404 | 0.928607225 | 7.40867901 |

All nine quantized paired audits reproduce original/F16/weight controls on three
unique frozen inputs. Inventory cells are exact for all recipes; other outputs
change, with Q4 receipt incomplete. Small CER/WER changes are recipe/input-specific;
no general accuracy, optimal critical profile, calibration, speed or memory gain
is established. The numerical debt and decoded-quality limits prevent promotion
from this panel. All earlier924/56 debt and failed alternatives remain. No new
runtime/default/weight publication/registry/release/app-pin change occurs.

## Qwen3.5 independent Q4 inventory (2026-10-16)

[Hosted ARM64 audit38951917054](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38951917054)
at `8bf55424` uses the frozen784-patch inventory and1024 cap. Original434 CPU
records, entire F16 baseline,473 tensor schemas,286 protected payloads and prior
964,430,848-byte Q4 file/hash reproduce. Both the existing reviewer and public
model-free auditor independently reparse all five logs; recorded failures remain.
[Complete evidence](tests/results/qwen35-ocr/quality-quant-q4-inventory-table.json).

| Arm | Tokens / stop | Content CER / WER | Cells | Prefill / score failures | Native recognition, single observation |
| --- | --- | --- | --- | --- | ---: |
| F16 text / F32 vision | 248 / EOS | 0 / 0 | 15/15 | 0 / 0 | 223.632008 s |
| Q4 / Q8 tied head / F32 vision | 248 / EOS | 0 / 0 | 15/15 | 75 / 248 | 238.821982 s |

Both arms preserve all original IDs/text/EOS and248 teacher argmaxes. Output stays
459 characters/34 lines with Markdown/HTML raw CER/WER1.781818/1.03125. Q4's effective
types are186 Q4_K, one Q8_0 tied embedding/head and286 F32; all187 quantized/286
kept records verify. This one controlled inventory is not a corpus accuracy result.

First changed captured metric remains decoder inputs_embeds: Q4 max_abs0.000375747681,
RMS0.0000284308717, min-row cosine0.999983013, norms62.0079422/62.0079269. Merger
metrics remain unchanged. Later quantized projections also change; no sole causal
operator or critical-precision remedy is established. Minimum score cosine0.939502776
occurs at step141 (max_abs4.65136671, RMS0.931054354, norms1353.97974/1259.64172).
Worst score step139: max_abs5.93377972, mean_abs0.731245518, RMS0.931151092,
norms2034.52698/1996.56006. F16 worst abs remains0.00061583519. All75/248 Q4 failures
remain under unchanged0.99999/0.002 gates without generated-score allowance.

| Inventory recipe | Actual bytes | Minimum teacher-score cosine | Maximum score abs | Exact original IDs/text/EOS and cells |
| --- | ---: | ---: | ---: | --- |
| Q8 | 1,213,238,272 | 0.999256611 | 0.440546274 | 248 tokens;15/15 cells |
| Mixed Q8/Q6 | 1,149,795,328 | 0.998120904 | 1.08967495 | 248 tokens;15/15 cells |
| Q4 | 964,430,848 | 0.939502776 | 5.93377972 | 248 tokens;15/15 cells |

These unchanged recipes all preserve this inventory's decoded output while their
score distributions differ. No optimal recipe is selected using this held-out input.
Q4 confidence aligns all248 tokens: max error0.15686771235, mean0.0007867390508;
F16 max0.00000730118568. Confidence is not OCR calibration. Timings are one
owning-API observation per arm after context load, not paired speed/RSS/memory
proof. Receipt/book remain running; previous924/56 and independent F16 panel6/13
debt stay retained. No runtime/default/artifact/alias/release/app-pin promotion.

## Qwen3.5 independent mixed Q8/Q6 book and panel (2026-10-16)

[Hosted ARM64 audit38942909059](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38942909059)
at `f43c4b77` uses the frozen1008-patch book and1024 cap. Original434 CPU records,
full F16 baseline, prior mixed file/hash and all473 schemas reproduce; all five
logs independently reparse.
[Complete evidence](tests/results/qwen35-ocr/quality-quant-q8-q6-two-column-page.json).

| Arm | Tokens / stop | Raw CER / WER | Ordered-content CER / WER | Prefill / score failures | Native recognition, single observation |
| --- | --- | --- | --- | --- | ---: |
| F16 text / F32 vision | 683 / EOS | 0.13887957 / 0.17985612 | 0.11472660 / 0.17625899 | 5 / 13 | 622.657834 s |
| Mixed Q8/Q6 / F16 A/B / F32 vision | 685 / EOS | 0.13921503 / 0.17805755 | 0.11506206 / 0.17446043 | 75 / 683 | 771.077074 s |

F16 matches original IDs/text/stops. Mixed first diverges at free-token/teacher
argmax130. Both have19 lines, with2937/2933 characters; the full English/French
text/diff remains retained. Content CER worsens slightly while WER improves slightly;
shared recognition errors persist. Candidate bytes/types/protected payloads match
the other mixed cases exactly; no held-out calibration or recipe selection occurs.

First changed captured metric remains decoder input embeddings: mixed max_abs
0.000789284706, RMS0.0000264551709, min-row cosine0.999983013 and norms97.2482376/
97.2480927. Merger metrics are unchanged; later projections also quantize, so no
sole causal operator is established. Worst mixed score step130: max_abs1.22282577,
mean_abs0.238955155, RMS0.296455652, norms2557.71753/2622.25415. Minimum score cosine
0.998528719 occurs at step523, max_abs0.609286308, RMS0.132699266 and norms
1219.15088/1218.89929. Q8 on this book had better score fidelity: min0.99960196,
worst abs0.546159744. F16 worst abs0.0060377121 reproduces. All75/683 mixed failures
remain under unchanged0.99999/0.002 gates without generated-score allowance.

Mixed confidence aligns only130 identical-prefix tokens: max error0.05525165169,
mean0.004964788749; F16 aligns683, max0.0004596538337. Full arrays remain retained;
confidence is not OCR calibration. Timings are single owning-API observations after
context load, not paired speed/RSS/memory evidence.

| Completed panel | EOS cases | Exact original IDs/text | Prefill / teacher-score failures | Gold-quality observations |
| --- | --- | --- | --- | --- |
| F16 | 3/3 | 3/3 | 6 / 13 | Shared reference recognition errors remain |
| Q8 | 3/3 | 1/3 | 225 / 1,404 | Exact inventory; receipt regresses; book lower CER/WER |
| Mixed Q8/Q6 | 3/3 | 1/3 | 225 / 1,404 | Exact inventory; receipt lower CER/same WER; book higher CER/lower WER |

These are three frozen inputs, not corpus/upstream benchmark accuracy. All original/
F16/weight replays pass; numerical and gold errors stay visible. Mixed score fidelity
is worse than Q8 on each input. Smaller storage and F16 control tensors do not prove
a better recipe. Q4 is queued independently; no runtime/default/artifact/alias/release/
app-pin promotion occurs. Earlier924/56 historical debt remains retained.

## Qwen3.5 retained recipe storage breakdown (2026-10-16)

Byte sums below come from the full tensor manifests in the verified Q8/mixed
inventory reports and the previously retained Q4 calibration report. The Q4 row
is an existing artifact budget, not a new held-out quality result. F32 includes
vision and floating-point vectors; the Q8 embedding is also the tied output head.

| Recipe | F32 payload | Q8 payload | Q6 payload | Q4 payload | F16 payload | Other file bytes | Total bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8 / F32 vision | 404,365,568 | 798,887,936 | 0 | 0 | 0 | 9,984,768 | 1,213,238,272 |
| Q8 attention / Q6 FFN / F16 A/B | 404,365,568 | 517,505,024 | 216,760,320 | 0 | 1,179,648 | 9,984,768 | 1,149,795,328 |
| Q4 / Q8 tied head / F32 vision | 404,365,568 | 270,172,160 | 0 | 279,908,352 | 0 | 9,984,768 | 964,430,848 |

Other file bytes include metadata/tokenizer and padding. These are storage sums,
not inference RAM, peak RSS, speed or decoded-quality evidence. Existing recipes,
critical precision and all failed alternatives remain unchanged.

## Qwen3.5 independent mixed Q8/Q6 historical receipt (2026-10-16)

[Hosted ARM64 audit38942903455](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38942903455)
at `f43c4b77` uses the frozen968-patch receipt and1024-token cap. All original434 CPU
records, full F16 baseline, prior mixed file/hash and473 schemas reproduce; all
five raw logs independently reparse.
[Complete evidence](tests/results/qwen35-ocr/quality-quant-q8-q6-historical-receipt.json).

| Arm | Tokens / stop | Raw CER / WER | Ordered-content CER / WER | Prefill / score failures | Native recognition, single observation |
| --- | --- | --- | --- | --- | ---: |
| F16 text / F32 vision | 473 / EOS | 0.140625 / 0.13194444 | 0.03385417 / 0.13194444 | 1 / 0 | 432.943055 s |
| Mixed Q8/Q6 / F16 A/B / F32 vision | 471 / EOS | 0.13932292 / 0.13194444 | 0.03255208 / 0.13194444 | 75 / 473 | 518.158986 s |

F16 matches original IDs/text/stops. Mixed first diverges in free generation and
teacher argmax at303: `LGE BRUN 8PK .65` becomes `LGE BRUN SPK .65`; it also drops
the bullet in `CHEER 962PP499 • 4.29`. Both have43 lines, with854/852 characters.
These changes lower aggregate CER slightly while WER stays unchanged. They do not
establish improved item recognition or general OCR quality; the full text/diff,
damage/clipped footer and shared reference errors remain, with no table gold.
Candidate size/types/protected bytes are unchanged from mixed inventory:1,149,795,328
bytes,79 Q8/72 Q6/36 F16/286 F32 and286 protected payloads.

First changed captured metric remains `prefill.decoder.inputs_embeds`: mixed
max_abs0.000375747681, RMS0.000025963016, min-row cosine0.999983013 and norms
73.9296799/73.9296646. Merger metrics are unchanged; later projections also change,
so sole-cause attribution remains unproved. Mixed minimum score cosine0.997738481
is at step155 (max_abs0.728783011, RMS0.172221273, norms1165.31262/1127.60498).
Worst score step408: max_abs1.08097315, mean_abs0.108517371, RMS0.138752982,
norms2465.87891/2458.35229. Q8 on this receipt had better score fidelity:
minimum cosine0.999563456 and worst abs0.454777241. F16 worst abs0.00138044357
and its1/0 prefill/score failures reproduce. All75/473 mixed failures remain under
unchanged0.99999/0.002 gates without generated-score allowance.

Mixed confidence aligns only303 identical-prefix tokens: max error0.08357455966,
mean0.004358474849; F16 aligns473, max0.00008153169089. Full probability arrays
remain retained; confidence is not OCR calibration. Timings are one owning-API
observation each after context load; no paired speed/RSS/memory claim. Mixed book
and Q4 remain pending; all earlier debt and failed alternatives remain. No held-out
calibration, runtime/default/artifact/alias/release/app-pin change.

Across the independently verified inventory/receipt reports, Q8 and mixed have
identical pixel, merger and decoder-input embedding metrics. Their first changed
captured metric is `prefill.decoder.layer.0`: inventory Q8/mixed max_abs
0.00663521886/0.0131106973, RMS0.000349882612/0.00071629521 and native norms
60.4262314/60.4380379 versus reference60.4202538. Receipt max_abs is
0.00663521886/0.0147602558, RMS0.000356727251/0.000806418248 and native norms
61.954155/62.002655 versus reference61.9408646. These are metric comparisons,
not independently dumped equality of all input vectors. They place the additional
captured drift after the shared input boundary, while Q6 FFNs and F16 A/B controls
both differ; this does not identify a sole causal operator or justify a new recipe.

## Qwen3.5 independent mixed Q8/Q6 inventory (2026-10-16)

[Hosted ARM64 audit38942897105](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38942897105)
at `f43c4b77` uses the frozen784-patch inventory and1024 cap. Original434 CPU
records and the entire F16 baseline reproduce; all five logs independently reparse.
[Complete evidence](tests/results/qwen35-ocr/quality-quant-q8-q6-inventory-table.json).

| Arm | Storage bytes | Tokens / stop | Ordered CER / WER | Cells | Prefill / score failures | Native recognition, single observation |
| --- | ---: | --- | --- | --- | --- | ---: |
| F16 text / F32 vision | 1,918,139,328 | 248 / EOS | 0 / 0 | 15/15 | 0 / 0 | 230.267689 s |
| Q8 attention / Q6 FFN / F16 A/B / F32 vision | 1,149,795,328 | 248 / EOS | 0 / 0 | 15/15 | 75 / 248 | 276.938750 s |

Both arms preserve all original IDs/text/EOS and248 teacher argmaxes. Output has
459 characters/34 lines, with unchanged Markdown/HTML raw CER/WER1.781818/1.03125.
The mixed candidate matches its earlier full file/hash, all473 schemas and286
protected payloads. Effective types:79 Q8_0,72 Q6_K,36 F16 controls and286 F32;
all151 quantized/322 kept log records verify. The63,442,944-byte saving against
Q8 is storage only. This controlled table is not corpus/real-document quality.

First changed captured metric remains `prefill.decoder.inputs_embeds`: mixed
max_abs0.000375747681, RMS0.0000284308717, min-row cosine0.999983013 and norms
62.0079422/62.0079269. Merger metrics remain unchanged; later projection weights
also quantize, so this is not sole-cause attribution. Mixed minimum score cosine
0.998120904 occurs at step0 (max_abs0.684677601, RMS0.147659734, norms1183.87781/
1193.97131). Worst score step23: max_abs1.08967495, mean_abs0.119765319,
RMS0.15199247, norms1721.01172/1726.85754. Q8's minimum cosine0.999256611 and
worst max_abs0.440546274 on this same inventory are better. This mixed recipe
does not improve score fidelity overall. Gates0.99999/0.002 stay unchanged,
without generated-score allowance; all75/248 mixed numerical failures remain.

Mixed confidence aligns all248 tokens: max error0.03093031010, mean0.0001664523423;
F16 max remains0.00000730118568. Confidence is not OCR calibration. One owning-API
timing per arm excludes context load; no paired speed/RSS/memory conclusion.
Mixed receipt/book and Q4 remain pending; no production/default/publication promotion
or calibration on this held-out inventory occurs. Earlier924/56 and F16 panel6/13
debt remain retained.

## Qwen3.5 independent Q8 two-column book (2026-10-16)

[Hosted ARM64 audit38931861995](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38931861995)
at `a42a28b7` uses the frozen1008-patch book and1024-token cap. All original434 CPU
records and full F16 baseline replay exactly; all five logs independently reparse.
[Complete evidence](tests/results/qwen35-ocr/quality-quant-q8-two-column-page.json).

| Arm | Tokens / stop | Raw CER / WER | Ordered-content CER / WER | Prefill / score failures | Native recognition, single observation |
| --- | --- | --- | --- | --- | ---: |
| F16 text / F32 vision | 683 / EOS | 0.13887957 / 0.17985612 | 0.11472660 / 0.17625899 | 5 / 13 | 598.047962 s |
| Q8 / F32 vision | 684 / EOS | 0.13619591 / 0.17805755 | 0.11204294 / 0.17446043 | 75 / 683 | 622.676267 s |

F16 matches original IDs/text/stops. Q8's first free-token and teacher-argmax
divergence is130. For example, `right back close by her` becomes `rise close by her`;
the retained full text/diff records further English/French changes. Both have19
lines, with2937/2931 characters. Q8's small aggregate CER/WER decrease on this
page does not establish general quality improvement; original recognition errors
and altered text remain visible. Existing candidate file/hash and all286 protected
payloads reproduce; no precision profile is selected using the book.

First changed captured metric `prefill.decoder.inputs_embeds`: F16/Q8 max_abs is
0.000789284706 for both; RMS increases0.00000789773094→0.0000264551709;
Q8 min-row cosine0.999983013, norms97.2482376/97.2480927. Vision merger metrics
remain identical; later projections also quantize, so sole-cause attribution is
unproved. Q8 worst score step511: max_abs0.546159744, mean_abs0.094045043,
RMS0.119036518, norms2569.29272/2587.71362. Minimum score cosine0.99960196 occurs
at step679, max_abs0.274565101, RMS0.0633724034, norms1118.2395/1116.39856.
F16 worst score remains0.0060377121 at step240. Original0.99999/0.002 gates stay
unchanged without generated-score calibration allowance.

Q8 confidence aligns only130 identical-prefix tokens: max error0.03664499031,
mean0.002938584291. F16 aligns683, max0.0004596538337. Both entire probability
arrays remain retained; confidence is not OCR calibration. Timings are single
owning-API observations after context load, not paired speed or memory evidence.
The complete Q8 panel reaches EOS on3/3 but matches original text on1/3: inventory
exact, receipt regresses, book differs with slightly lower aggregate gold errors.
Across the three cases Q8 retains225 prefill/1,404 score failures versus F16's6/13.
This small panel does not reproduce upstream benchmarks or waive earlier924/56
debt. Mixed/Q4 evaluation and publication/default decisions remain open.

## Qwen3.5 independent Q8 historical receipt (2026-10-16)

[Hosted ARM64 audit38928823914](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38928823914)
at `fdf83339` uses the frozen968-patch receipt and1024-token cap. Original434 CPU
records and the full F16 baseline replay exactly; all five logs independently
reparse. [Complete evidence](tests/results/qwen35-ocr/quality-quant-q8-historical-receipt.json).

| Arm | Tokens / stop | Raw CER / WER | Ordered-content CER / WER | Prefill / score failures | Native recognition, single observation |
| --- | --- | --- | --- | --- | ---: |
| F16 text / F32 vision | 473 / EOS | 0.140625 / 0.13194444 | 0.03385417 / 0.13194444 | 1 / 0 | 423.602334 s |
| Q8 / F32 vision | 472 / EOS | 0.14192708 / 0.13888889 | 0.03515625 / 0.13888889 | 75 / 473 | 427.204226 s |

F16 matches original IDs/text/stops. Q8 changes `LGE BRUN 8PK .65` to
`LGE BRUN SPK .65`; first free-token and teacher-argmax divergence is index303.
Both outputs have854 characters/43 lines. This is a measured decoded-quality
regression on one historical receipt; original recognition errors persist and no
table gold is available. The existing1,213,238,272-byte candidate file/hash and286
protected payload records reproduce; no new calibration/critical profile is selected.

First changed captured metric `prefill.decoder.inputs_embeds`: F16/Q8 max_abs
0.000231742859/0.000375747681, RMS0.00000341670125/0.000025963016;
Q8 min-row cosine0.999983013, norms73.9296799/73.9296646. Vision merger metrics
remain identical. Later projections also quantize, so this is not sole-cause proof.
Q8 minimum score cosine0.999563456 is at step112 (max_abs0.344619036,
RMS0.0708027706, norms1190.18738/1186.78308). Worst score step408 has max_abs
0.454777241, mean_abs0.0503481328, RMS0.064306885, norms2459.40649/2458.35229.
F16 worst score max_abs0.00138044357 remains below0.002. All0.99999/0.002 gates
and the lack of generated-score calibration allowance remain unchanged.

Q8 confidence compares only303 identical-prefix tokens: max error0.03277706234,
mean0.002153143574. F16 aligns473, max0.00008153169089. Both complete probability
arrays remain retained; later Q8 tokens are not incorrectly aligned. Confidence
is not OCR calibration. Timings are one owning-API observation each after context
load, not a paired speed or memory benchmark. No precision/default/publication
promotion follows. Book and mixed/Q4 cases remain pending; earlier924/56 debt stays.

## Qwen3.5 independent Q8 inventory audit (2026-10-16)

[Hosted ARM64 audit38924337127](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38924337127)
at `cbd3852f` compares the frozen784-patch controlled inventory with cap1024.
Original output/confidence/434 CPU records and the entire previous F16 prefill/
score/decoded/quality record reproduce; all five native/quantizer logs independently
reparse. [Complete report](tests/results/qwen35-ocr/quality-quant-q8-inventory-table.json).

| Arm | Storage bytes | Tokens / stop | Ordered CER / WER | Cells | Prefill / score failures | Native recognition, single observation |
| --- | ---: | --- | --- | --- | --- | ---: |
| F16 text / F32 vision | 1,918,139,328 | 248 / EOS | 0 / 0 | 15/15 | 0 / 0 | 225.403216 s |
| Q8 / F32 vision | 1,213,238,272 | 248 / EOS | 0 / 0 | 15/15 | 75 / 248 | 226.304482 s |

Both arms match all original IDs/text/EOS and248 teacher argmaxes. Output remains
459 characters/34 lines with Markdown/HTML, so raw CER/WER are1.781818/1.03125;
serialization is measured separately from ordered content/cells. This is a single
owned controlled table, not natural-document or upstream benchmark accuracy.
Q8's full file hash and all286 protected tensor records reproduce exactly.

First changed captured metrics: `prefill.decoder.inputs_embeds`, F16/Q8 max_abs
0.000092625618/0.000375747681 and RMS0.000000901090459/0.0000284308717.
Q8 min-row cosine0.999983013 fails0.99999 even though max_abs is below0.002;
native/reference norms62.0079422/62.0079269. All vision merger metrics remain
identical between arms. Later projection weights also quantize; this does not
isolate a single defective operator or justify selecting a new critical profile.

Q8 minimum score cosine0.999256611 occurs at step0 (max_abs0.412062347,
RMS0.0936171636, norms1185.48865/1193.97131). Worst absolute error occurs at step19:
max_abs0.440546274, mean_abs0.0514188819, RMS0.0652295873, norms1479.1814/
1486.8927. F16 worst score error remains0.00061583519 (step216). Generated scores
receive no calibrated allowance; all75/248 Q8 failures remain and leave the
completed diagnostic red. Exact decoded text does not waive numerical debt.

Actual generated mean confidence is0.998262167 F16/0.998296022 Q8. Q8's248-token
aligned prefix has maximum probability error0.00970283112 and mean0.0000590805352
against original; F16 max is0.00000730118568. Confidence is not OCR calibration.
Recognition timing covers image decode/preprocessing/vision/prefill/free greedy
after context load, with one observation per arm. No speed/RSS/memory conclusion
or precision/default/publication promotion follows. Receipt/book and mixed/Q4
runs remain pending, and all earlier924/56 numerical debt is retained.

## Qwen3.5 frozen book vision trace (2026-10-16)

[Hosted ARM64 audit38917305082](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38917305082)
at `accd903c` uses the frozen1008-patch book and unchanged F16-text/F32-vision
weights. All24 native equality controls,434 earlier original CPU-control records
and77 baseline prefill records replay exactly; all12 logs independently reparse.
[Complete report](tests/results/qwen35-ocr/book-vision.json).

| Existing arithmetic setting | Merger max_abs | Merger RMS | Last decoder hidden max_abs | Qualified prefill failures |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.000789284706 | 0.00000811414702 | 0.00401428342 | 5 |
| Precise norm + attention | 0.000419139862 | 0.00000615787485 | 0.00355175138 | 6 |
| Cascade norm | 0.000440597534 | 0.00000520067715 | 0.003398031 | 5 |
| Cascade + precise attention | 0.000420331955 | 0.000006308705 | 0.0042052269 | 8 |

Smaller merger errors do not clear the decoder gates. All712 operator and372
attention vectors pass existing qualified budgets, with raw exceedances retained:
404 same-input operator vectors include four block11 down projections at
max_abs0.00268554688, mean_abs0.00000250112953, RMS0.000016772663 and
norms53287.9883/53287.9922. Original composed backend variation is0.850952148.
All280 conditional attention vectors pass raw0.002. Baseline original-rotated
QK scores and original-probability pooling are exact; probability differences
reach0.00000202655792. First captured composed raw vision exceedance is block7 norm1,
max_abs0.00275558233 against original-backend0.00267150998; this does not prove
a local norm defect. Existing qualified budgets and0.99999/0.002 gates are unchanged.

This is cap1 diagnosis; earlier683-token baseline IDs/text/EOS/confidence and
recognition quality remain retained, not rerun. Alternative full book generation,
paired latency/RSS and corpus accuracy are unmeasured. All24 prefill failures
remain and correctly leave the run red. No production/default/weight promotion.

## Qwen3.5 frozen book continuation isolation (2026-10-16)

[ARM64 run38892508965](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38892508965),
source `4323dc67`, same frozen1.918GB F16-text/F32-vision weights/runtime and
448×576/1008-patch book, cap1024. Ordinary composed native output/confidence
reproduces the frozen683-token EOS result and all quality metrics. Isolated
continuation consumes original prefill embeddings and prefix IDs for diagnosis;
it is not a new native free-generation or recognition-quality result.

| Measurement | Composed native | Original prefill embeddings, test-only |
|---|---:|---:|
| Qualified prefill failures |5/77|0/77|
| Strict teacher-score failures |13/683|0/683|
| Selected layer/cache probe failures |21/150|0/150|
| Worst score max_abs |0.0060377121 (step240)|0.00012421608 (step529)|
| Step94 norm / logits max_abs |0.00415802002 /0.00223350525|0.000106811523 /0.0000541210175|
| Step240 norm / logits max_abs |0.00612354279 /0.0060377121|0.0000483989716 /0.0000381469727|

All683 teacher argmaxes match in both arms. Selected generated-token embeddings
are exact even in the composed arm; upstream prefill/cache differences persist.
Original observer-off generation reproduces every ID and score exactly. No gate
is relaxed and the workflow retains its baseline failures. This narrows the
upstream boundary, without identifying a specific vision operator. No new paired
speed/RSS trial, quantized evaluation or default promotion.
[All magnitudes, norms and controls](tests/results/qwen35-ocr/book-isolation.json).


## Qwen3.5 independent F16 document panel (2026-10-16)

[Run38882488689](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38882488689),
source `4c4b3ee4`, ARM64 Release CPU/four threads, GGML native/BLAS/Metal off.
Frozen F16-text/F32-vision export1,918,139,328 bytes,473 tensors; parallel-F16=1,
profiling/other precision/imatrix gates off. All3 outputs reach EOS; all1,404 IDs,
text/stops and teacher argmaxes match Python. Full values/provenance and retained
failures: [quality.json](tests/results/qwen35-ocr/quality.json).

| Frozen case | Size / patches | Tokens / stop | Raw CER / WER | Ordered-content CER / WER | Table cells | Native API seconds | Python generation seconds |
|---|---|---|---|---|---|---:|---:|
| Historical receipt |352×704 /968|473 / EOS|0.140625 /0.131944|0.033854 /0.131944|Unmeasured|429.426|39.213|
| Two-column page |448×576 /1008|683 / EOS|0.138880 /0.179856|0.114727 /0.176259|Unmeasured|609.753|55.978|
| Owned inventory |448×448 /784|248 / EOS|1.781818 /1.031250|0 /0|15/15 exact, one5×3 table|226.693|20.594|

Single observations, **not a paired speed/memory benchmark**. Native owning-API
recognition after load includes image decoding/preprocessing, vision, prefill and
free generation; separate teacher diagnostics are excluded. Python generation is
after processor/load and includes original score collection. These spans differ;
do not infer backend speed ratios. No peak-RSS comparison was performed here.
The frozen v1 scorer preserves raw Unicode/whitespace-token errors while secondary
scores parse supported Markdown/HTML and collapse whitespace only. Inventory raw
CER remains above1 even though ordered content/cells are exact. Real documents
have no table-cell gold; that quality stays unmeasured. Receipt/book substitutions,
omissions and reading errors occur identically in Python/native; token agreement
is not transcription accuracy. This tiny resized panel is not OCRBench,
OmniDocBench, olmOCRBench or upstream/corpus score reproduction.

Actual generated confidence maximum/mean absolute differences, aligned over all
identical IDs including EOS: receipt8.15317e-5/1.36934e-6;
book4.59654e-4/6.87986e-6; inventory7.30119e-6/4.40048e-8.
These probabilities do not establish calibrated OCR accuracy.

The run fails for **6/231 new prefill comparisons and13/1,404 teacher-score vectors**;
zero incomplete/output/quality-parser failures. Receipt/book/inventory prefill
failures1/5/0, score failures0/13/0. Book failing score steps are94,123–127,186,
196–197,240–241,321–322. First step94 max_abs0.00223350525,
mean_abs0.000374286261, RMS0.00047422928, native/reference norms2607.20874/2607.17261.
Worst step240 max_abs0.0060377121, mean_abs0.000730483502, RMS0.000933170551,
norms2173.17676/2173.32373; cosine rounds to1. Gates remain min-row-cosine0.99999 /
absolute0.002 with no generated-logit calibration allowance. Receipt worst score
0.00138044357 and inventory0.00061583519 pass. All prefill failures/magnitudes are
retained in the report; their localization is next before quantized promotion.
Archived924/56 prefill debt was not rerun or waived. No precision/prompt/default,
release or publication promotion follows.


## Qwen3.5 completed receipt and literal prompt (2026-10-16)

[Hosted 38870347237](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38870347237)
at `a07e83fb`, Release ARM64 CPU/four native threads, GGML native/BLAS/Metal off.
Unchanged 1,918,139,328-byte F16-text/F32-vision checkpoint and explicit 448×576
receipt derivative/1008 patches; cap 1024. Parallel-F16 is explicitly enabled;
profiling and other precision gates are off in both full-generation arms.
[All raw outputs, probabilities, metrics, hashes and source provenance](tests/results/qwen35-ocr/receipt.json).

| Prompt | Tokens / stop | Native vs Python IDs/text/stop | Raw CER | Raw WER | Native recognition seconds | Python generation seconds |
|---|---|---|---:|---:|---:|---:|
| Upstream image-only | 455 / EOS|Exact|1.289926|0.771429|409.301|35.868|
| Explicit literal transcription | 434 / EOS|Exact|1.029484|0.700000|382.574|35.658|

These are single observations, not paired timing or memory benchmarks. Native
API timing includes image-file preprocessing, vision, prefill and free generation
after load; Python timing covers generation after processor/load and includes
score collection. Their spans differ; do not infer a backend speed ratio.

All 889 original-prefix teacher argmaxes and score vectors pass the unchanged
absolute0.002 / minimum-row-cosine0.99999 gates. Worst generated-score absolute
errors are 0.00046941638 (upstream) and0.000396966934 (literal); corresponding native/
reference vector norms are 2401.64795/2401.65723 and 1230.82153/1230.82349. Actual
per-token probability maximum/mean absolute errors are 1.06506e-5/1.33751e-7 and
1.68508e-5/1.70649e-7, aligned over all 455/434 identical generated IDs including EOS.
These probabilities are not calibrated OCR accuracy estimates.

Both outputs contain HTML tables, including the arm explicitly requesting plain
text. Lower raw CER/WER reflects changed serialization and does not prove improved
recognition. Raw Unicode-character CER and whitespace-word WER use the unchanged
plain-text annotation, with no markup stripping or normalization; CER may exceed 1.
Original/native parity is distinct from annotation accuracy. Specify independent
format-aware evaluation before judging quantized recognition quality.

The old 384-token prefix / 434 CPU controls and all 308 earlier receipt prefill records
reproduce exactly. Those records retain 27 failures; 77 new literal baseline records
add seven, so this workflow correctly fails with 34 prefill failures and zero
incomplete/output/teacher-score failures. Other 616 historical prefill records were
not rerun; the archived full-panel total remains 924 records/56 failures. Neither
the prompt nor the gated conversion path is promoted by this audit.

## Qwen3.5 bounded parallel F16 materialization (2026-10-16)

[Hosted 38860469683](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38860469683)
at `1e75f698`, Release ARM64 CPU, four native threads, GGML native/BLAS/Metal
disabled, unchanged 1,918,139,328-byte F16-text/F32-vision checkpoint. The opt-in
`CRISPEMBED_QWEN35_PARALLEL_F16=1` partitions large F16 conversion into bounded
chunks using the existing GGML conversion routine. Gate-off remains serial.
[All per-tensor metrics, outputs, timing, RSS, source hashes and limits](tests/results/qwen35-ocr/f16-materialization.json).

Three alternating serial/parallel pairs per input use fresh processes/contexts
and a warmed model file cache. **Profiling is disabled in both arms.** API timing
includes image decode/preprocessing/vision/prefill/free generation after model load;
printing is excluded. Speedup is the median of paired off/on ratios, not the ratio
of the two independently computed medians.

| Input | Tokens/stop | Serial median seconds (range) | Parallel median seconds (range) | Paired speedup | Paired time reduction |
|---|---|---:|---:|---:|---:|
| Form | 148, EOS | 225.89 (224.95–226.88) | 135.21 (134.62–135.65) | 1.66525× | 39.95% |
| German header | 17, EOS | 39.16 (39.02–39.49) | 28.50 (28.25–28.55) | 1.37415× | 27.23% |
| Receipt prefix | 32, cap | 68.01 (67.95–68.30) | 48.09 (47.98–48.63) | 1.41301× | 29.23% |

Peak isolated-child RSS ranges 3,725.32–3,725.36 MiB across all 18 runs. Maximum RSS
rounds to 3,725.36 MiB in both arms; no peak increase is observed. This includes
model initialization, which can dominate the peak, and does not isolate incremental
inference memory or include the original-Python parent. Worker stacks/scheduling
still add overhead; the runtime adds no persistent cache or extra full-sized copy.
These are bounded runner/input measurements, not other-platform speed or mobile
memory guarantees. Full receipt completion and transcription accuracy remain open.

Every one of 473 checkpoint tensors (852,985,920 elements, 3,411,943,680 F32 bytes)
is bitwise identical between native serial/parallel conversion and independent
NumPy conversion from GGUF storage. Both maximum absolute errors are zero;
per-tensor magnitudes, norms and SHA-256 hashes are retained. 151 tensors schedule
four workers; 322 stay serial. Scratch arrays remain test-only and are removed.
This verifies storage conversion, not equality between stored F16 and original
higher-precision weights. All 65,536 half bit patterns, nonfinite rejection, odd
tails, literal 0, worker limits, small/single-thread/F32 behavior pass controls.

The candidate reproduces all 924 prior prefill and 1,302 original CPU-control
records, all four full frozen-cap baseline decoded/teacher-score controls and all
554 teacher argmaxes. All 18 timing runs match Python IDs/text/stops and preserve
native per-token/mean confidence exactly, including the earlier profiling run's
outputs. Existing 56 prefill failures remain 20/11/11/14 and correctly fail the
model workflow. The 384-token receipt correctness control is still truncated;
its 355.44s native API observation is separate from the paired 32-token benchmark.
Original form/receipt gold errors remain unchanged. Numerical tolerances,
precision defaults, weights and release/publication selection are unchanged;
parallel conversion remains default-off. All 37 Python controls and native
controls on Linux/macOS/Windows pass [38860447197](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38860447197).

Next: complete receipt decoding and evaluate literal transcription prompts against
fresh originals. Further materialization/cache work needs new attribution on the
accelerated path and measured memory limits; a full F32 head alone requires
1,017,118,720 bytes. The scheduling policy's serial fallback on thread-creation
failure is retained; deterministic OS-failure injection is not claimed.

## Qwen3.5 native attribution and paired overhead (2026-10-16)

[Hosted 38850631263](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38850631263)
at `6895c69a`, Release ARM64 CPU, four native threads, native/BLAS/Metal builds
disabled, frozen LightOnOCR-3-0.8B F16-text/F32-vision weights. Three alternating
profile-off/on pairs per input use fresh processes and contexts after correctness
validation warms the model file cache. [Full records, outputs, counters and hashes](tests/results/qwen35-ocr/profiling.json).

| Input | Generated tokens/stop | Off median seconds (range) | On median seconds (range) | Median paired on/off |
|---|---|---:|---:|---:|
| Form | 148, EOS | 225.81 (225.61–226.65) | 247.83 (247.58–247.92) | 1.09788 |
| German header | 17, EOS | 38.65 (38.62–38.73) | 40.43 (40.34–40.46) | 1.04460 |
| Receipt prefix | 32, cap | 67.33 (67.15–67.86) | 71.88 (71.71–72.95) | 1.06787 |

All 18 runs match original Python IDs, UTF-8 text and stop; all native per-token
probabilities and mean confidence match the first native run exactly. Profiling
costs 4.46–9.79% in these paired medians; this is diagnostic overhead, not a speedup.
Isolated-child peak RSS spans 3,723.38–3,725.35 MiB across all runs, including model
load and recognition. Load can dominate the peak; this does not isolate incremental
inference memory. API timing excludes model load and counter printing.

Pooled percentages below divide summed counter wall time over three profiled runs
by summed request wall time. Rows are nested and must not be added together.

| Counter | Form | German | Receipt prefix |
|---|---:|---:|---:|
| Cached decode | 96.03% | 63.47% | 69.55% |
| Vision | 2.37% | 25.22% | 22.97% |
| F32 projection materialization | 88.39% | 62.46% | 65.78% |
| Source conversion/copy | 59.72% | 42.37% | 44.41% |
| Source finite checks + raw-buffer release | 16.32% | 11.37% | 12.16% |
| Vocabulary-head materialization alone | 40.18% | 28.10% | 29.83% |
| Backend graph-compute call | 3.93% | 9.11% | 7.33% |
| Projection teardown | 4.02% | 2.91% | 3.06% |

Projection setup and graph construction are each below 0.05% on this runner.
Graph-compute includes deferred backend workspace/thread-pool setup, not only
kernel execution. Source counters also include small norm/bias reads outside
projection. Materialization counts are identical across repeats: form requests
222.956 GB logical source copies and 445.516 GB F32 expansion, German 25.959/51.524 GB,
receipt 48.516/96.637 GB. These count requested bytes, not physical disk or bus traffic.
The head has 254,279,680 elements and a full F32 copy requires 1,017,118,720 bytes.

The evidence selects gated, bounded F16 materialization work before graph reuse:
try parallel row/chunk conversion with unchanged values and finite validation;
measure actual memory and unprofiled paired speed. A persistent head cache is a
separate memory tradeoff, not selected by these timings alone. No optimization,
arithmetic, threshold, precision default or publication changes are made here.

All four full baseline fixed-cap decode controls, 924 prior prefill records and
1,302 original CPU-control records reproduce exactly. All 56 existing prefill
failures remain (20/11/11/14); the model workflow correctly concludes failure.
The separate 384-token receipt control remains truncated. Form/receipt annotation
errors are unchanged; exact Python parity does not establish transcription quality.
[Counter contract and scope](docs/qwen35-ocr.md#gated-native-profiling).

## Qwen3.5 fixed-cap four-arm decoded panel (2026-10-16)

Pinned LightOnOCR-3-0.8B, F16 text/F32 vision, original Transformers5.5.4 F32 eager,
ARM64 CPU. The [initial sweep](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38815606213)
finishes 14 comparisons before its 120-minute limit; [bounded completion](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38830295916)
adds only the two missing cases, with exact fresh-reference/CPU/confidence controls.
[Combined raw data, full text/IDs and provenance](tests/results/qwen35-ocr/decoded-panel.json).

| Arithmetic | IDs/text/stops exact | Inputs reaching EOS | Receipt prefix | Existing prefill failures | Max mean-confidence error |
|---|---:|---:|---:|---:|---:|
| Baseline | 4/4 | 3 | 384 tokens | 20 | 2.45322e-6 |
| Combined F64 | 4/4 | 3 | 384 tokens | 11 | 3.16922e-6 |
| Cascade | 4/4 | 3 | 384 tokens | 11 | 3.28822e-6 |
| Cascade + F64 attention | 4/4 | 3 | 384 tokens | 14 | 3.10922e-6 |

All 2,216 teacher-forced argmaxes match. Python/native paired CER/WER is zero on
all 16 comparisons. All 924 earlier prefill and 1,302 original CPU-control records
remain exact; completion reruns 868 of those original CPU controls exactly. The
3,448 diagnostic prefill/teacher-forced stage records and 924 repeated
strict prefill records overlap. All 56 prefill failures remain; receipt output is
incomplete and no precision default changes.

Mean confidence includes EOS and uses original F32 generation scores normalized
in F64; it is not calibrated OCR accuracy. Existing gold annotations remain
unchanged: form CER/WER 1.67611/2.02778; receipt prefix versus full annotation
1.27518/0.842857 for both Python and all native arms. There is no independently
transcribed Arabic/German-crop gold and no upstream benchmark-score claim.

Single observations from the baseline correctness run:

| Input | Native recognize seconds | Python generate seconds |
|---|---:|---:|
| Arabic | 10.23 | 1.38 |
| Form | 225.93 | 12.34 |
| Receipt prefix | 585.82 | 31.67 |
| German header | 39.59 | 3.84 |

Native timing includes image decode/preprocessing, vision, prefill and free greedy
decode after model load. Python timing covers generate including vision/prefill,
excludes processor/model load and includes score collection. These are unrepeated
observations with different scopes, not a controlled speed ratio or peak-memory
result. They motivate the next gated profiling/materialization/graph lane. No
kernel, threshold, release, quantized-quality or publication promotion follows.

## Qwen3.5 faithful selected attention trace (2026-10-15)

[Hosted 38800963470](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38800963470)
at `f93ebcd3`, original Transformers5.5.4 F32 eager and pinned LightOnOCR-3-0.8B
on ARM64 CPU. Test-only arithmetic reproduces all 72 actual native equality
controls. Values below are maximum absolute errors across blocks 5/11 and the
three larger documents, with original inputs supplied only to diagnostics.
Scores/probabilities cover 16 query positions and every head/key; full pooled
measurements cover every token. These are reference errors, not OCR accuracy.

| Conditional comparison | F32 attention | Existing F64 attention gate |
|---|---:|---:|
| Sampled scores, original rotated Q/K | 0 | 1.90735e-5 |
| Sampled probabilities, original rotated Q/K | 1.87755e-6 | 1.96695e-6 |
| Full pooled, original rotated Q/K/V | 1.66893e-5 | 2.28882e-5 |
| Sampled pooled, original probabilities/V | 0 | 8.34465e-6 |
| Full pooled, original norm1 → native projection/original geometry | 2.43187e-5 | 2.52724e-5 |

Baseline/cascade same-input metrics are identical, as are combined-F64/cascade-
attention metrics (420 vectors). All 840 conditional vectors pass raw 0.002 and
report minimum cosine 1.000000000. F32 QK and sampled original-probability pooling
match exactly; residual softmax and projection errors remain. Geometry is not
silently substituted into the primary reference, and F64 is not uniformly closer.

All 924 prior prefill, 108 shared composed vision, 1,302 original CPU-control and
558 already-validated F64 trace records reproduce exactly. All four small-fixture
ID/text/EOS controls and 12 first argmaxes match. Ordinary prefill still fails
20/11/11/14 stages; all 56 failures remain nonzero. The initial 24 and subsequent 12
failed trace controls remain retained, while all 72 final native controls pass.
No new full-document CER/WER, speed, memory, default or publication result follows.
[All errors, magnitudes, contrasts and limits](tests/results/qwen35-ocr/attention-trace.json).

## Qwen3.5 cascade native block replay (2026-10-15)

Original Transformers5.5.4 F32 eager, pinned LightOnOCR-3-0.8B and the same three
larger document derivatives on hosted ARM64 CPU. Actual native blocks receive
original block inputs through a checked test-only identity frontend; native rotary
geometry remains. These are conditional arithmetic errors, not OCR accuracy or
latency. [Hosted38775800804](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38775800804)
at `f7143914` retains 4,116 vectors and 1,356 exact controls.

| Arithmetic | Isolated block11 form max error | Receipt | German | Ordinary prefill failures (of 231) |
|---|---:|---:|---:|---:|
| Baseline | 0.00720215 | 0.00585938 | 0.00610352 | 20 |
| Combined F64 norm/attention | 0.00671387 | 0.00561523 | 0.00469971 | 11 |
| Cascade norm | 0.00549316 | 0.00512695 | 0.00558472 | 11 |
| Cascade + precise attention | 0.00634766 | 0.00537109 | 0.00488281 | 14 |

All 72 original-input norm1 outputs in the two cascade arms are exact. All 132
independent block0–10 outputs pass raw0.002, while all 12 block11 outputs fail it;
block-input cosines report1.000000000. Cascade improves all three local block11
errors but worsens composed layer11 on form/German and merger maxima on all three.
Cascade receipt suffix4 reaches 1.0625 and German suffix0 reaches 1.285950, both
qualified failures; the attention arms avoid these two qualified suffix failures.
No uniform best recipe/default is selected.

All 924 prior composed prefill and 1,596 prior block vectors reproduce exactly;
all 12 first argmaxes and four small-fixture complete ID/text/EOS arms match.
The sweep retains 56 prefill plus four suffix failures and correctly exits nonzero.
No new large-document transcript, CER/WER, speed or peak-memory measurement follows.
[All measurements and limits](tests/results/qwen35-ocr/cascade-blocks.json).

## Qwen3.5 same-input decoder isolation (2026-10-15)

Same three larger documents; original embeddings supplied only to diagnostic
F16/all-F32 decoder arms. No production path or threshold changes.
[Hosted38702930399](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38702930399)
at `799bfefe` retains the exactly reproduced composed baseline and all failures.

| Arm | Worst key error | Worst final-norm error | Failed stages (of 231) |
|---|---:|---:|---:|
| Composed F16 text/F32 vision | 0.00622153 | 0.0147171 | 20 |
| F16 decoder, original inputs (test-only) | 0.0000406504 | 0.000167608 | 0 |
| All-F32 decoder, original inputs (test-only) | 0.0000371933 | 0.000216484 | 0 |

The isolated arms pass all raw absolute gates and match first argmaxes. These
component controls narrow the remaining work to the vision/input path; they do
not establish composed native OCR parity, full-document quality or latency.
[All metrics, magnitudes and controls](tests/results/qwen35-ocr/prefill-isolation.json).

## Qwen3.5 larger-input precision controls (2026-10-15)

Original Transformers5.5.4 F32 eager; same three document derivatives, CPU ARM64.
[Hosted38698415749](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38698415749)
at `263d6abe` records 693 native prefill stage vectors and 456 original CPU-control
vectors. This is numerical isolation, not a latency or recognition benchmark.

| Native arm | GB (decimal) | Worst key absolute error | Strict failed stages (of 231) |
|---|---:|---:|---:|
| F16 text/F32 vision | 1.918 | 0.00622153 | 20 |
| All-F32 | 3.422 | 0.00625157 | 20 |
| All-F32 + precise RMS | 3.422 | 0.00619769 | 20 |

All first-token argmaxes match, and all stage cosines exceed0.99999; the absolute
failures remain. Original backend-off key variation is 0.002125/0.003204/0.003981
on form/receipt/German. Cache tolerance remains0.002; the existing per-element
qualified norm budget still fails form/German. No recipe/default is promoted.
[All magnitudes/errors and controls](tests/results/qwen35-ocr/prefill-drift.json),
[interpretation and limits](docs/qwen35-ocr.md#larger-input-precision-and-original-backend-controls).

## EmbeddingGemma 2 typed-decision reference agreement (2026-10-13)

Linux ARM64 CPU, original fine-tune FP32, Torch 2.14.1+cpu / Transformers 5.19.0
eager attention. Source revision fcc165b7d7d97827e241e09752e83fd11165a74b;
[hosted run 38352165925](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38352165925).

| Native weights/arithmetic | Bytes | Decision-bank min cosine | Typed answers | Max probability error |
|---|---:|---:|---:|---:|
| FP32 | 1,102,182,464 | 0.999999940 | 8/8 | 4.82762e-6 |
| Q8_0 / FP32 activation operands | 307,492,928 | 0.999956489 | 8/8 | 0.00282493224 |

FP32 additionally passes 145 stage comparisons across five probes (including
549 tokens), with maximum stage relative L2 1.481e-5 and final embedding relative
L2 2.17e-6. Exact schema rendering, head-only logits/probabilities, native Python,
CLI/HTTP calls, invalid and repeated requests pass. Q8 preserves head, projection,
norm/scalar/bias tensors and fitted temperatures in FP32; reported arithmetic
requires `CRISPEMBED_GEMMA_DECISION_F32_DOT=1`.

These are numerical reference measurements, not a latency benchmark or
independent task accuracy evaluation. GPU and speed remain unmeasured. Full
[stage metrics](tests/results/gemma-decision/arm-validation.json) and
[typed answers](tests/results/gemma-decision/arm-f32-decisions.json) are retained.
Independent [macOS run 38352829721](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38352829721)
passes all 145 stages and the same eight answers, with identical minimum bank
cosines; maximum probability error is 3.87479e-6 FP32 and 0.00282531946 Q8.
[macOS reports](tests/results/gemma-decision/macos-f32-decisions.json) include
head-only errors and embedding magnitudes. Stored calibration remains unchanged.
Portable `GGML_NATIVE=OFF` Linux replay 38359818133 retains FP32 numbers; Q8
minimum cosine is 0.999956429 and maximum probability error 0.00282478324.
Updated macOS deployment-target-12 replay 38359820734 retains its recorded model
metrics and passes the 5,537-double / Unicode renderer checks. These small CPU
rounding changes do not alter any of the eight decoded labels.

## LFM2 encoder FP32 activation operands (2026-10-03)

Same official GGUFs, original FP32 Python reference, 15 cases / 15 masks:

| Runtime/profile | Token min cosine | Mask agreement |
|---|---:|---:|
| Ordinary CrispEmbed official Q8_0 | 0.946652 | 13/15 |
| Pinned llama.cpp official Q8_0 | 0.980839 | 14/15 |
| CrispEmbed official Q8_0, F32 row-dot | 0.995878 | 14/15 |
| Mixed210, F32 row-dot screen | 0.928912 | 14/15 |
| Mixed330, F32 row-dot | 0.999818 | 14/15 |
| CrispEmbed official F16 | 0.999989 | 15/15 |

Q8 row-dot versus identical dequantized GGUF weights in Python: 0.999999707
minimum token cosine; 297/297 layer checks and full API contracts pass.
Both F32 cast and row-dot controls pass identical-weight masks 15/15. Mixed330
passes numerical bounds but still changes one original decoded mask.

Peak RSS including model loading and warmed 9/649-token inputs: ordinary Q8
339 MiB, whole-matrix F32 casts 569 MiB, bounded row-dot 360 MiB. Four available
CPUs were shared (load >6); timing samples establish no general speed winner.
The modes remain opt-in, CPU-tested. Older tables below describe ordinary
arithmetic and must not be read as results for these modes. Complete provenance,
per-case norms/margins and timing samples:
[arithmetic audit](tests/results/lfm2-encoder/arithmetic_audit.json),
[usage and upstream comparison](docs/lfm2-encoder.md).

## LFM2 encoder calibration and selective precision (2026-10-03)

Screened 26 policies against the same 15 FP32 Python reference cases. Expanded
calibration uses 174 separate multilingual/code/structured records, 185 samples,
12065 tokens (max 1149), and all 82 matching backbone importance vectors. The
source is a fresh FP32 GGUF conversion; official `blk.*` importance statistics
cannot be applied to the converter's `lfm.*` tensor names.

| Profile | MB | CLS min cosine | Token min cosine | Hidden min global cosine | Raw max relative error | Mask agreement |
|---|---:|---:|---:|---:|---:|---:|
| Expanded-calibration Q4_K | 165.3 | 0.968517 | 0.756988 | 0.965374 | 29.95% | 11/15 |
| Mixed Q4_K with Q8 operators/down | 209.9 | 0.980123 | 0.881376 | 0.987888 | 15.64% | 13/15 |
| Mixed Q8_0 with F16 operators/down | 330.2 | 0.998998 | 0.987746 | 0.999588 | 2.90% | 14/15 |
| Official F16 | 461.9 | 0.999999 | 0.999989 | 0.999998 | 0.18% | 15/15 |

Upgrade all attention matrices, ShortConv projections, and FFN down matrices
(54 matrices). Leave 28 gate/up matrices at the base quantization and the tied
embedding/head Q8_0. All 49 F32 norm/kernel tensors remain unchanged. Raising
the head to F16 adds about 63 MB but is not consistently better. Raising gate/up
in layers 8/9/10/13 adds about 20 MB to the 330 MB profile without improving
minimum token cosine or decoded agreement. The remaining higher-fidelity mask
change is Japanese/Chinese: reference `京都`, native `東京`.

Both selected models pass the full 15-case API/tokenizer/vocabulary/normalization/
repeat/failure contracts. Strict diff for the 330 MB model: English 20 pass/0 fail;
Japanese/Chinese 20 pass/1 fail (decoded mask); long 12 pass/8 fail (cosine drift).

Quality measurements are CPU only; profiles were selected using these reference
probes, so this is not an independent task benchmark. Mixed precision remains
approximate and F16 stays default. Reproduction and complete measurements:
[encoder documentation](docs/lfm2-encoder.md),
[mixed-precision manifest](tests/results/lfm2-encoder/mixed_precision.json).

## LFM2.5-Encoder-230M CPU parity (2026-10-03)

CPU results (2026-10-03), against Torch 2.11.0 / Transformers 5.13.0.dev0,
FP32 eager reference. Relative error is `||native-reference||₂ / ||reference||₂`,
taking the worst case; cosine is the worst token/mask row across the suite.

| GGUF | Hidden min cosine | Hidden max relative error | Logits min cosine | Logits max relative error | Mask top-1 matches |
|---|---:|---:|---:|---:|---:|
| F16 | 0.99998947 | 0.1813% | 0.99999957 | 0.0976% | 15/15 |
| Q8_0 | 0.94665218 | 7.2592% | 0.99934877 | 3.6796% | 13/15 |
| Q4_0 | 0.73603180 | 79.9290% | 0.93175417 | 56.8220% | 9/15 |
| Q4_K (CrispEmbed) | 0.55631144 | 42.5520% | 0.97438016 | 41.5711% | 10/15 |
| Q4_K + imatrix (CrispEmbed) | 0.75290679 | 28.2212% | 0.98749220 | 15.8073% | 11/15 |

F16 is the default because it passes the port-correctness gate and preserves all
15 decoded mask predictions. Q8_0 and Q4_0 execute correctly but their quantized
weights change predictions; Q4_0 also shows substantial hidden-feature drift.
All five match the reference token IDs and decode all 65536 vocabulary slots.
The F16 per-layer replay passes all 297 checks over 15 inputs, including the
production scheduler path. Live Rust and Dart examples exercise the same C ABI as Python.

Additional cosine metrics, each taking the worst of the same 15 inputs. CLS is
the first-token vector; its cosine is unchanged by L2 normalization. Whole-tensor
cosine compares all hidden elements together, while row mean weights each token
equally. These are reference-agreement measurements, not retrieval/task accuracy.

| GGUF | Size (MB) | CLS min cosine | Hidden min global cosine | Hidden min mean-row cosine |
|---|---:|---:|---:|---:|
| F16 | 461.9 | 0.99999924 | 0.99999843 | 0.99999934 |
| Q8_0 | 246.6 | 0.99353220 | 0.99737641 | 0.99823156 |
| Q4_0 | 149.1 | 0.85402948 | 0.87691055 | 0.86674437 |
| Q4_K (CrispEmbed) | 165.3 | 0.93585145 | 0.92115994 | 0.93970592 |
| Q4_K + imatrix (CrispEmbed) | 165.3 | 0.97074061 | 0.96062564 | 0.96542450 |

Q4_K is a footprint tradeoff, not a parity-preserving default. Importance-matrix
calibration improves CLS/global cosine and mask agreement versus plain Q4_K and
official Q4_0, but substantial per-token and norm errors remain. Keep F16 when
raw features or Python-reference parity matter. Q8_0 is a closer approximation
at a larger size. The mask suite includes stress inputs such as adjacent masks
and reserved tokens; its top-1 counts are agreement, not a labeled quality score.

`test-lfm2-diff` uses `crispembed_diff::Ref`. F16 passes all 297 checks over the
15 inputs at the 0.999 worst-row threshold; its lowest intermediate-layer cosine
is 0.999985 (layer 13, long input). Quantized probes on English, Japanese/Chinese
and the long input fail that strict port threshold. Their exact shapes/token IDs
still match, and the reference comparison shows drift accumulating through layers.
The 649-token probe is particularly informative:

| GGUF | Layer 0 min cosine | Layer 13 min cosine | Final norm min cosine | Final norm global cosine |
|---|---:|---:|---:|---:|
| F16 | 1.000000 | 0.999985 | 0.999989 | 0.99999946 |
| Q8_0 | 0.999947 | 0.946592 | 0.946652 | 0.99850363 |
| Q4_0 | 0.996677 | 0.666887 | 0.736032 | 0.90467989 |
| Q4_K (CrispEmbed) | 0.997529 | 0.432208 | 0.556311 | 0.93648052 |
| Q4_K + imatrix (CrispEmbed) | 0.998555 | 0.537307 | 0.752907 | 0.96062565 |

CrispEmbed's Q4_K artifacts use 82 Q4_K backbone matrices, one Q8_0 tied
embedding/LM matrix, and 49 unchanged F32 norm/ShortConv tensors. Official Q4_0
instead uses 82 Q4_0 matrices and a Q6_K tied embedding matrix. Both local Q4_K
files are 165331968 bytes. Calibration uses 134 separate EN/DE/code/structured
corpus sentences plus 17 eight-sentence groups (6711 tokens); none of the held-out
texts occurs in that corpus. All 82 backbone matrices receive importance vectors.
This small corpus does not establish a best possible multilingual quantization.

Full metrics and artifact hashes: [result manifest](tests/results/lfm2-encoder/quantization.json).

Reproduction and API details: [docs/lfm2-encoder.md](docs/lfm2-encoder.md).

## Parity vs transformers — Qwen3-VL, Uni-MuMER, Nomic vision, jina-ocr-v1, most-embed-de (2026-09-29/30)

All on GitHub runners (CPU) via `tools/ci-heavy/`; C++ = crispembed on the GGUF named.

| model | GGUF | metric | result |
|---|---|---|---|
| Qwen3-VL-2B | F16 | OCR text, fox + ALPHA/OMEGA 1000x420 | identical to transformers (was scrambled letters) |
| Qwen3-VL-2B | F16 | fox, every stage (vision 24 + LLM 28 + deepstack) | median row cosine >= 0.9999, 1 fragile row of 600 in vision blocks 17-22 |
| Uni-MuMER-Qwen3-VL-2B | F16 (republished) | LaTeX, 2 formula fixtures | identical |
| nomic-embed-vision-v1.5 | F32 / F16 | embedding cosine, 4 images, raw pixels and file path | 1.000000 |
| jina-ocr-v1 | F16 / q8_0 / q4_k | OCR text, fox + book page (1024 global view) | identical (word ratio 1.0) |
| most-embed-de | q8_0 | embedding cosine, 8 German texts | 0.9996-0.9998, retrieval top-1 identical |
| most-embed-de | q4_k-attn-q8 (default) | embedding cosine | 0.9893-0.9939, retrieval top-1 identical |

## punctuate-all: can we have both? (2026-08-25)

The shipped `punctuate-all` artifact has base-XLM-R embeddings but greedy
tokenization; a faithful re-conversion has correct Viterbi tokenization but
kredor's 9531 zeroed embedding rows. A hybrid with both is buildable —
CrispASR's `convert-fullstop-punc-to-gguf.py --restore-zeroed-embeddings-from`.

Scored on `tests/regression/punct_gold/` — 120 sentences, 350 marks, real
editors' punctuation from public-domain EN/DE/FR prose:

| artifact | markF1 | bndF1 | per-word exact | `fox` |
|---|--:|--:|--:|---|
| shipped | 0.767 | 0.926 | 0.941 | ✗ |
| kredor-faithful | 0.713 | 0.884 | 0.931 | ✓ |
| **hybrid** | **0.767** | 0.919 | **0.943** | ✓ |

Paired bootstrap, 2000 resamples of the sentences, 95% CI on the markF1 gap:

```
shipped - hybrid           -0.0006  [-0.0269, +0.0237]  not distinguishable
shipped - kredor-faithful  +0.0536  [+0.0192, +0.0886]  SIGNIFICANT
kredor  - hybrid           -0.0542  [-0.0838, -0.0245]  SIGNIFICANT
```

**Restoring the zeroed embeddings is a significant gain; fixing the tokenization
costs nothing measurable.** The hybrid is best-of-both.

⚠ **Sample size decided this, twice.** An earlier run on 102 marks reported
shipped 0.516 vs hybrid 0.429 — the reverse — and was flagged then as ~1–2 SE.
At 350 marks the interval straddles zero. Under a few hundred marks a
punctuation comparison is undecided regardless of how far apart the numbers look.


## Punctuation engines vs their blueprints (2026-08-25)

Three engines, three references, all checked in under `tests/regression/` at
~8 KB each so the comparison runs with no torch and no checkpoint. Run nightly
by the `punct-parity` job.

### fireredpunc (BERT) — the [SEP] fix, CPU and CUDA

| GGUF | arm | cos_min | max_abs | preds |
|---|---|--:|--:|--:|
| f16 | CPU | 1.000000 | 0.0021 | 119/119 |
| f16 | CUDA (P100) | 1.000000 | 0.0026 | 119/119 |
| f16, `CRISPEMBED_FIREREDPUNC_SEP=1` (old shape) | CPU | 0.931090 | 1.8431 | 118/119 |
| q8_0 | CPU | 0.999234 | 0.2147 | 119/119 |
| q4_k | CPU | 0.957795 | 1.2649 | 118/119 |
| q4_k-imatrix | CUDA | 0.996146 | 0.8288 | 119/119 |

⚠ q4_k's cos_min is **hardware-dependent** — 0.957795 on Kaggle, 0.935078 on the
VPS, byte-identical file, different CPU quant kernels. Quote f16; it is exact.

### PCS — all four heads, and where quantisation actually costs

| artifact | post | pre | seg | cap | decoded |
|---|--:|--:|--:|--:|--:|
| base | 67/67 | 67/67 | 67/67 | 67/67 | 6/6 exact |
| q8_0 (registry) | 67/67 | — | — | — | 6/6 exact |
| **q4_k-imatrix (registry default)** | 67/67 | 67/67 | 67/67 | **67/67** | **6/6 exact** |
| q4_k, no imatrix | 67/67 | 67/67 | 67/67 | **66/67** | 5/6 |

The single q4_k failure is token 37 (`▁ok`), cap bits `ref=111 ours=000`. Every
punctuation decision survives q4_k; **the entire cost falls on the truecase
head**, and imatrix recovers it. That is the first decoded-output evidence for
the registry's imatrix default — previously a KL number only.

### fullstop-punc (XLM-R large) — how to read a scary cosine

| artifact | cos_min | max_abs | preds |
|---|--:|--:|--:|
| q8_0 | 0.998680 | 0.4013 | 67/67 |
| q4_k | 0.922908 | 5.0325 | 67/67 |

q4_k's 0.923 looks like a bug in isolation. It is not: the higher-precision arm
of the **same graph** returns 0.9987, so the graph is right and q4_k is simply
lossy on 24 layers — with every argmax still matching. Always run the f16/q8_0
arm before attributing a quant dip to the port.

### What `punctuate-all*.gguf` is (corrected twice — read the scope note)

⚠ **It is DISTRIBUTED**, not a local bench file: `cstr/punctuate-all-GGUF` plus
CrispASR's `--punc-model punctuate-all` shortcut, which auto-downloads the q4_k
(`src/crispasr_punc_model.h:48`). An earlier version of this section called it
local-only because CrispEmbed's `model_mgr.cpp` has no entry for it — the
shortcut is in the other repo. Checking one registry proves nothing about the
other.

All artifacts below were **SHA256-verified against the published LFS hashes**
before being measured, so none of this is a bad download.

**What the shortcut actually downloads** (`punctuate-all-q4_k.gguf`) vs the
kredor blueprint: **preds 64/67 (95.5%), decoded text 4/6**. Concretely, it
misses a sentence break (`hello. world.` → `Hello world.`) and emits a comma
where the blueprint emits a period. It inherits both differences below.

| | token ids | cos_min | max_abs | preds |
|---|--:|--:|--:|--:|
| local artifact | 5/6 | −0.284548 | 9.6347 | 65/67 |
| re-converted from `kredor/punctuate-all` | 6/6 | 0.999999 | 0.0062 | 67/67 |

An earlier version of this section blamed that entirely on the missing
`tokenizer.ggml.scores`. That is one of **two** independent differences and not
the dominant one. Established by comparing the two files tensor-by-tensor:

1. **No `tokenizer.ggml.scores`** → greedy longest-match on a *Unigram* vocab,
   where greedy is the wrong algorithm rather than an approximation: `fox` has
   no `▁fox` piece, so Viterbi gives `▁`+`fox` and greedy gives `▁fo`+`x`.
   Accounts for line 4 only (max_abs 1.08).
2. **198/199 tensors are byte-identical to `kredor/punctuate-all`; the token
   embedding differs on 9539 rows** — and there it holds *xlm-roberta-base's*
   values where the source model holds **zeros**. kredor zeroes 9531 rows in
   four contiguous ranges (4086–5449, 6816–9545, 10912–12276, 51895–55966),
   which reads as pruning token ranges for languages it does not serve.
   Accounts for lines 0 and 2 (max_abs 9.63 and 5.78), and the correlation is
   exact: every line containing a token in those ranges diverges by ~6–10, every
   line without one matches to f16 rounding (0.0035–0.0055).

Which behaviour is preferable is open — a zero embedding is unlikely to be
intended semantics, and base vectors may well serve those 9531 tokens better.
But `transformers` loads the zeros, so that is the blueprint, and parity is
measured against it. The missing scores are an unambiguous defect; the embedding
difference is a *divergence*, not proof of damage.


## fireredpunc parity vs the Python blueprint, and rerank latency (2026-08-25)

Kaggle P100, idle box, kernel `${KAGGLE_ACCOUNT}/crispembed-punc-rerank-cuda` v2. All of it
against the blueprint reference checked in at `tests/regression/fireredpunc/`
(dumped from the official Apache-2.0 checkpoint in f32 torch).

### fireredpunc: the [SEP] fix holds on CUDA, and imatrix beats plain q4_k

| GGUF | arm | cos_min | max_abs | preds | token ids |
|---|---|--:|--:|--:|--:|
| f16 | CPU | 1.000000 | 0.0021 | 119/119 | 10/10 |
| f16 | **CUDA** | **1.000000** | 0.0026 | **119/119** | 10/10 |
| q8_0 | CPU | 0.999234 | 0.2147 | 119/119 | 10/10 |
| q8_0 | CUDA | 0.999845 | 0.1628 | 118/119 | 10/10 |
| q4_k | CPU | 0.957795 | 1.2649 | 118/119 | 10/10 |
| q4_k | CUDA | 0.937162 | 1.1278 | 118/119 | 10/10 |
| **q4_k-imatrix** | CPU | **0.986058** | 0.7935 | 117/119 | 10/10 |
| **q4_k-imatrix** | **CUDA** | **0.996146** | 0.8288 | **119/119** | 10/10 |
| iq4_xs | CPU | 0.963074 | 0.9366 | 117/119 | 10/10 |
| iq4_xs | CUDA | 0.965709 | 0.7759 | 117/119 | 10/10 |

**f16 is exact on CUDA**, which is what the `[SEP]` removal needed before it
could be trusted there — the dev guide is explicit that "correct on CPU and
Metal" is not sufficient. The CUDA arm is provably CUDA: the backend probe
recorded `ggml_cuda_init: found 1 CUDA devices … Tesla P100` on the GPU arm and
nothing on the CPU arm, so a silent fallback (which would have produced
identical numbers and read as success) is excluded.

**`q4_k-imatrix` is the better artifact and it is already the registry default**
— 0.996146 vs plain q4_k's 0.937162 on CUDA, and the only quant that keeps
119/119 argmax agreement. This is the first time either was measured against
ground truth rather than against each other. `iq4_xs` sits between them, so the
registry's ordering is right.

⚠ **q4_k's cos_min is hardware-dependent: 0.957795 here, 0.935078 on the VPS,
same file byte-for-byte.** Different CPU quant kernels (the VPS builds
`-march=native` on AVX-512) round differently on an aggressive quant. Do not
quote a single q4_k number as if it were a property of the artifact; f16 is the
stable one, and it is exact.

### rerank: `/v1/rerank` costs nothing over `/rerank`

`ettin-reranker-150m-v1-q8_0`, 3 documents, 9 interleaved rounds after a
discarded warm-up.

| route | median | min | max | spread | stdev |
|---|--:|--:|--:|--:|--:|
| `POST /rerank` | 27.1 ms | 26.7 | 27.4 | 1.028x | 0.91% |
| `POST /v1/rerank` | 27.0 ms | 26.6 | 27.7 | 1.042x | 1.08% |

Ratio 0.9982 — **inside the ~1% run-to-run noise, i.e. no measurable
difference**. Ranking identical (`[1, 2, 0]` both routes), and
`|sigmoid(logit) − relevance_score| ≤ 3e-9`.

⚠ **The VPS could not produce this.** The same A/B there gave 8–19 s per call
with a 2.4x within-arm spread — larger than any between-arm difference — because
the box runs several agents at load 13–25. That is a ~700x inflation from
contention alone. It could rule out a large regression and nothing else; the
numbers above are the ones to quote.


## LFM2.5-VL multi-tile NaFlex + projector placement (2026-08-24)

Kaggle P100, `commons_test_ocr_document.jpg` (1920x2485 → a 2x3 tile grid plus a
thumbnail, 7 encoded images, 1788 image tokens), Q4_K LLM + F16 mmproj, CUDA.

| stage | scalar CPU projector | ggml-graph projector | |
|---|--:|--:|--:|
| projector, per image | 4700 ms | **14 ms** | **336x** |
| projector, whole page | 32.9 s | 0.10 s | |
| vision encoder, per image | 244 ms | 249 ms | unchanged |
| prefill, 1816 tokens | 1706 ms | 1698 ms | unchanged |
| **end-to-end** | **38.59 s** | **5.79 s** | **6.66x** |

The projector was **85% of the whole pipeline** and **19x the cost of the entire
27-layer vision transformer it post-processes** — 7 GFLOP running at 1.48
GFLOP/s on hardware that does ~9000 — because it was a hand-rolled scalar CPU
loop that also re-dequantized 55 MB of weights per image. Moving it into the
existing ggml graph is a placement change, not a numerical one: output
byte-identical, all parity stages >0.99 `cos_global`, CER unchanged at 0.0007.
`LFM2_VL_CPU_PROJECTOR=1` (or `LFM2_VL_PROJ_GGML=0`) restores the scalar path.

After the fix the GPU split is decode 57.9%, vision encoder 30.1%, prefill
29.3%, projector 1.7% — the decode is the next target.

**CPU (this VPS, 4 AVX512 cores) is a different regime and no flag fixes it.**
The vision tower is 955 GFLOP per 1024-patch image, so a 7-image page is 6.7
TFLOP; measured 60 s/image ≈ 16 GFLOP/s ≈ 4 per core, which is about what
AVX512 F16 gemm sustains. `GGML_NATIVE=ON` with AVX512 in the binary, threads
already 4/4, and `GGML_BLAS=OFF` is irrelevant for F16 weights. A split page is
~7 minutes there; the only levers are `max_tiles`, `LFM2_VL_MULTI_TILE=0`, or a
GPU.

Quality, same fixture, 2981-character transcription: CER 0.0218 → **0.0007**
(Q4_K) and 0.0127 → **0.0007** (F16) with multi-tile on.


### The same defect measured on M1 Metal (2026-08-24)

Independently, on an 8-core M1 with the Metal backend, `commons_example_receipt.png`
(500x650, single tile, Q4_K): projector **6581 ms → 8 ms**, 31% of a 63.7 s
pipeline. Two very different machines, the same conclusion — the scalar
projector was never a hardware-specific problem.

Three further M1-only findings from that session, none of which can appear on
CUDA or CPU (see `docs/lfm2_vl/PLAN.md` §7–§8):

| change | effect |
|---|---|
| stop stamping `GGML_PREC_F32` on the LLM attention — this fork's Metal backend REFUSES that op, so `sched` ran all 8 attention layers on the CPU, copying the whole KV cache both ways every token | decode 159 → 62 ms/token |
| read the KV cache as a strided view instead of `ggml_cont`-ing it per layer per token (238 MB/token at n_kv 1816) | a further 1.42x |
| `LFM2_VL_FLASH_ATTN` in the VISION encoder had a spurious trailing permute after `flash_attn_ext` (it already permutes internally) — cos_global 0.563 and hallucinated output; fixed and now default on | vision encoder 2237 → 1747 ms |

After those, on M1 the decode step profiles as build 0.5 ms, `sched_alloc` 3.1 ms,
inputs 0.02 ms, **compute 100 ms**, readback 0.6 ms — i.e. graph reuse and the
ShortConv state round-trip are worth at most ~3% and the cost is GPU compute
with no CPU split left in the graph.

## Issue #45 follow-up: the "0 = auto" n_threads contract implemented API-wide; server default fixed (M1, 2026-08-09)

Auditing the non-CLI surfaces for the issue-#45 defect class found a second,
older bug: `crispembed.h` documents `n_threads = 0` as auto, but every init
clamped 0 to ONE thread — so any binding passing 0 in good faith ran its CPU
paths single-threaded (Flutter defaults `nThreads = 0` across ~20 classes;
the Rust -sys docs advertise 0 = auto-detect; Python defaults 4 and was never
affected). Fixed with one `ce_resolve_threads()` (<=0 -> min(4, cores), 1 on
a no-pthread WASM build) applied at all 36 extern-C init boundaries, so every
surface resolves identically and engines receive an already-positive count.

The server carried the CLI's old blanket `-t 1`; now 0 (= API auto).
Measured (warm /ocr call, medium det+rec f16, 1920x200 two-liner, box
partially loaded — ordering is the signal): default 2960/3792 ms vs `-t 1`
4569/8684 ms, recognized text identical. CLI `-t 0` now behaves like `-t 4`
with byte-identical output vs every prior arm sha.

Also fixed while smoke-testing: the server startup gate did not count
`--ocr-det` as a model, so a det+rec-only OCR server printed usage and
exited. Recorded, NOT built: the server cannot select the ppocrv6 pipeline
engine at all (no `--ocr-engine`; its flat det slot hard-codes the DBNet
loader -> `missing stem conv` on a ppocrv6 det GGUF). The CLI's engine
selection goes through `crispembed_ocr_pipeline_init_stages`, which the
server never plumbed — separate feature claim in PLAN.

## Issue #45: v0.17.7 PP-OCRv6 Metal/CPU regression root-caused (thread default), fixed + rec mk adoption beats v0.17.6 by ~35% (M1, 2026-08-09)

Reporter (Subtitle Edit, M4/Metal): PP-OCRv6 medium det+rec f16 pipeline
+18% wall vs v0.17.6, output byte-identical, `CRISPEMBED_CONV2D_MK=1`
recovering ~69%. Reproduced on M1 with subtitle-style strips (1920x64 one
region / 1920x200 two regions), fresh process per invocation (their usage),
interleaved 3-rep arms, all decoded JSON byte-identical in every table below.

**Root cause is the O13b n_threads audit x the CLI's blanket `-t 1`
default.** Until v0.17.7 the det/rec/orientation engines DROPPED their
thread parameter, so the detector's CPU ggml graph (the production det path
on non-CUDA boxes) ran at ggml's own default of 4 threads; honoring the
parameter pinned it to 1. The ggml pin bump and the sched replay change are
exonerated: `-t 4` on the unmodified v0.17.7 binary fully restores v0.17.6
timing (two-liner: v0.17.6 3.88-4.02 s; v0.17.7 default 4.40-4.58 s; v0.17.7
`-t 4` 3.86-3.93 s). CPU-time mirrors it (v0.17.7 default: LESS cpu, more
wall — the signature of lost parallelism, not of a slower kernel).

**Why MK=1 recovered ~2/3 for the reporter:** the medium/large recognizer
has NO GGML graph (`[ppocrv6-graph-bench] graph unavailable large_stem=1
backend=CPU`) — every crop runs the scalar reference convs, which never got
the O7 conv2d_prefs_scope adoption (only det + ppformulanet-l had it). The
mk micro-kernel is a genuine, thread-independent win there (lower cpu AND
wall), orthogonal to the thread regression it partially masked.

**Shipped (`24c3e3ec`):** (1) the G5 `min(4, cores)` -t default now applies
to every CLI lane (explicit `-t` wins, incl. `-t 1`); (2) O7 mk scope in
`recognize_nchw` (covers single + batch scalar lanes). Result vs v0.17.6
(quiet M1, 3 reps): two-liner **3.98 -> 2.47-2.52 s (-38%)**, 64px strip
**1.97 -> 1.21-1.43 s (-35%)**. Attribution arms: `CRISPEMBED_CONV2D_THREADS=1`
3.49-3.57 s (mk alone), `CRISPEMBED_CONV2D_MK=0` 2.70-2.73 s (GEMM+threads,
no mk) — threading and mk each contribute, both env vars keep precedence.
Decoded-output identity gate old-vs-new also run on FR/JA/ZH/RU strips: all
IDENTICAL (RU decodes to blanks on BOTH builds — medium rec dict has no
Cyrillic, pre-existing, recorded in LANGUAGES.md terms, not a regression).

## GLM ViT deep levers, round 1 (user-funded): flash + F16MM lose QUALITY vs the HF reference; the F32-cast policy costs ~30-39% of the vision tower (M1 CPU, 2026-08-08)

All three brief levers turned out to already exist as gates — no new code was
needed to measure them. Branch `perf/glm-vit-levers` (measure-only so far).

**Quality (decoded output, q8_0, `GLM_OCR_FORCE_CPU=1`):** fox + scan_strip
are byte-identical across base / `GLM_OCR_VISION_FLASH=1` /
`GLM_OCR_VISION_F16MM=1` / both. german_kurrent discriminates: flash and
F16MM each produce the SAME 357-byte variant (the byte count Metal produces —
the 357/361 split is precision-class, not platform), flash+F16MM together
CANCEL back to the 361-byte base output. Arbitrated against the REAL HF
GLM-OCR greedy decode on the same image (CPU f32, 367 B): **base is 2x
closer** — char-CER 0.0193 / 4 word edits vs 0.0386 / 12 for the reduced-
precision arms. **Verdict: flash and F16MM are quality losses; both stay
gated.** (The vision-code comment's "F16 collapses" claim and the 08-07
arbitration's "CPU passes with f16 matmuls" are BOTH partially right: output
moves only on the hardest fixture, and away from HF.)

**Timing (indicative — 1-min load 4.6-5.4, recorded honestly; contrast >>
spread):** vision_encoder base 4118/5076 ms vs F16MM 2879/3114 ms (−30-39%);
whole-run user 20.4-25.4 s vs 16.0-17.5 s. This bounds the per-image cost of
the default's in-graph cast-everything-to-F32 policy.

**Lever 2 SHIPPED gated-off (`87d32dbd`): `GLM_OCR_VISION_BAKE_F32`** —
one-time F32 bake of the 120 vision-block matmul weights (1.6 GB).
Byte-identical decoded output on all 3 fixtures (the first attempt baked
the merger/downsample weights too and FLIPPED kurrent — that stage keeps
F16 at F16 by design; the identity gate caught it). **Measured LOSING on
the loaded 16 GB M1** (vision 7.1-7.7 -> 8.6-9.7 s both pairs; +1.6 GB
residency = memory-pressure plausible) — kept opt-in per the
plausible-but-not-winning rule; re-verdict on a big-RAM/server box or a
truly quiet M1. Remaining lever: earlier-spatial-merge (changes the
computation; needs full decoded-output gates). All timing this round is
indicative (1-min load 4.6-7.4) — quiet-box re-take before any flip talk.

## O7 ppformulanet-l: mk scope LANDED (−31% on the neck/proj convs, byte-identical); pix2struct ggml-decode-on-CPU: M1 verdict is NO FLIP (quiet M1, 2026-08-07 evening)

**ppformulanet-l (merged `5d0be2ee`).** Quiet-M1 (load 2.6-3.2) nt1 A/B, 3
interleaved pairs, formula_quadratic q4_k, `/usr/bin/time` process CPU,
outputs byte-identical (sha `302819ecbd41` in all arms and reps):

| arm (nt1) | neck+proj convs ms | whole-run user s |
|---|--:|--:|
| true default (pre-install) | 452.6 / 455.7 / 466.7 | 5.13 / 5.15 / 5.15 |
| `CRISPEMBED_CONV2D_MK=1` | 310.7 / 312.2 / 319.6 | 5.02 / 5.05 / 5.06 |

Stage −31% non-overlapping; whole-run process CPU only **−1.9%** because the
engine is decoder-bound (dec ~3.5 s of ~6.4 s wall) — recorded honestly. The
HMER rule held again: the convs are ONE-SHOT post-ViT neck/proj (new
`[ppfn_l-bench] neck+proj convs` attribution line), not per-token. Scope
installed with the engine's `n_threads`; post-install verification: the TRUE
default runs mk (308-310 ms), `CRISPEMBED_CONV2D_MK=0` restores the
reference loop (464-474 ms), outputs unchanged. O7 remainder: got/deepseek
preprocessing convs.

**pix2struct ggml-decode-on-CPU (M1): the Kaggle x86 1.65x does NOT
justify an M1 CPU flip — it was a threading win, not a kernel win.** fox,
textcaps f16 + q8_0, interleaved pairs, decoder-stage ms + process CPU,
all outputs byte-identical (sha `198c26a926b7`), `path=` line proves each
arm:

| config | scalar dec ms | ggml dec ms | scalar user s | ggml user s |
|---|--:|--:|--:|--:|
| f16 `-t 1` | 4383-4438 | 4892-5277 (**+11-20%**) | 26.2-26.5 | 27.0-27.6 |
| f16 `-t 4` | 2122-2278 | **1594-1652 (−25%)** | 28.2-29.4 | 29.8-31.5 |
| q8_0 `-t 1` | 1472-1722 | 2113-2151 (**+25-45%**) | 6.7-6.8 | 7.4-7.5 |
| q8_0 `-t 4` | 1217-1260 | **800-835 (−34%)** | 8.7-9.1 | 10.2-10.5 |

Kernel-vs-kernel (nt1) the ggml CPU graph LOSES to the scalar loop on M1;
at `-t 4` it buys 25-34% decoder wall by spending MORE total CPU (the
threaded-arms-cost-cpu-seconds rule). By the repo's process-CPU criterion
the CPU default stays scalar; `CRISPEMBED_PIX2STRUCT_GGML_DECODE=1` remains
the opt-in for wall-latency-focused CPU use. The CUDA default from the P100
A/B is unaffected. (Load note: t4/q8 rounds ran at 1-min load 3.8-4.7 —
above the strict bar, but every contrast is 5-20x the observed same-arm
spread.)

## dbnet auto-CUDA default LANDED: the CUDA decoded-text roundtrip passed — ±1px crops do not move the recognizer (kernel `${KAGGLE_ACCOUNT}/crispembed-dbnet-rt` v1, merged `7713c6ad`, 2026-08-07)

Round-N+4 queue #2, the last gate after conv-ab v3/v4's det-only ~6x
box-equivalent verdict. Full dbnet+TrOCR pipeline on P100, det CPU vs CUDA,
2 interleaved reps/arm:

- **fox**: output byte-identical between arms (sha `a3b2317b4ab0` all four
  runs), both arms deterministic.
- **scan_page_pd**: 295=295 regions, both arms deterministic; exactly 4 of
  295 lines differ and every one carries an IDENTICAL recognized string
  ("DRESSING" / "WELCOMING" / "AN" / "AT") — the deltas are one 1px box
  x-coordinate (387→386) and three ±0.01 confidence digits, i.e. the
  already-proven Δ≤1.0px det movement surfacing in printed metadata.
  Arm-vs-arm CER 0.0004 is entirely those digits.

Flip shipped (O11 pattern, `src/ocr_detect.cpp`): CUDA device present ⇒
dbnet det computes on the GPU; Metal/CPU-only boxes keep the CPU default
(verified byte-identical to the pre-flip binary on the no-CUDA M1).
`OCR_DETECT_USE_GPU=0` forces CPU, `=1` forces GPU, unset = per-kind;
`OCR_DETECT_FORCE_CPU` keeps absolute precedence. Caveat recorded honestly:
the fox "CER vs ground truth 7.7" rows in the kernel log compare full stdout
(incl. box lines) against the bare pangram — meaningless as an absolute,
equal across arms, which is all it was for.

## pix2struct ggml decode graph: decoder ~9x on P100, decoded text byte-identical in every arm (kernel `${KAGGLE_ACCOUNT}/crispembed-pix2struct-decode-ab` v1, 2026-08-07)

Round-N+4 queue #1. `CRISPEMBED_PIX2STRUCT_GGML_DECODE` replaces the
per-token CPU scalar loop with a single-backend ggml step graph:
device-resident self/cross KV (got_ocr `alloc_kv_cache` pattern), new K/V
written in-graph via `cpy` into a position view, a dedicated gallocr
reserved once at max KV length (sched-free compute), and the T5 relative
bias entering as a per-step input tensor from the same `t5_relative_bucket`
as the scalar path. Branch `perf/pix2struct-cuda-decode`.

**Local identity gates (Apple M1, contended box — identity only, no timing
verdict):** decoded output byte-identical to the scalar path on fox +
scan_strip × textcaps f16 + q8_0 × CPU backend + Metal (`MTL0` proven in the
run's own stderr).

**P100 A/B (quiet CUDA box, 3 interleaved reps × 4 arms, one lever each,
proof-of-work stdout sha on every row; ccache warm 829 files):**

| arm (q8_0, fox) | decoder ms (3 reps) | encoder ms | decoded text |
|---|--:|--:|:--|
| base (scalar, CPU) | 3640 / 3682 / 3700 | 4806-5127 | ref sha `198c26a926b7` |
| ENC_GPU only (scalar on GPU weights) | 2982-3059 | 5080-5168 | identical |
| GGML_DECODE only (ggml on CPU) | 2220-2248 | 4850-4911 | identical |
| ENC_GPU + GGML_DECODE (**CUDA decode**) | **376 / 409 / 431** | 5005-5125 | identical |

scan_strip q8_0: 4483 → **423 ms** (10.6x). f16 fox: 4606 → **360 ms**
(12.8x). Decoded text identical across ALL arms on both fixtures and both
quants. The encoder is FLAT on CUDA (within ~±4% of CPU) — the win is
entirely the decode graph; the O3 "encoder on GPU" question stays closed
separately.

**Default flipped per-backend-kind (O11 pattern) and MERGED to `main`
(`69e39a62` tip):** CUDA device present ⇒ weights load on the GPU and decode
runs the ggml graph; Metal/CPU-only boxes keep the scalar CPU default
(verified locally byte-identical and still `path=scalar`). `=0`/`=1` keep
absolute precedence for both `CRISPEMBED_PIX2STRUCT_ENC_GPU` and
`CRISPEMBED_PIX2STRUCT_GGML_DECODE`. **Kernel v2 proved the TRUE default
arm** (HMER lesson): default-no-env on P100 runs `path=ggml` at
371-460 ms — indistinguishable from the forced-CUDA arm (369-385 ms) —
while `=0`/`=0` still forces `path=scalar` (3654-3746 ms); decoded text
identical across all arms, both fixtures, q8_0 + f16, in v2 as in v1.

~~TODO carried: ggml-decode-on-CPU unverdicted on M1~~ RESOLVED the same
night (see the "O7 ppformulanet-l / pix2struct CPU" section above): the M1
quiet-box A/B closed it NO-FLIP — the x86 1.65x was threading wall, not
kernel quality; nt1 the ggml graph loses on M1. CPU default stays scalar.

## conv-ab v3 (P100): det-only DBNet is ~6x on CUDA with box-equivalent output; LAYOUT_CONV_F16 still lacks its T4 draw (kernel `${KAGGLE_ACCOUNT}/crispembed-conv-ab` v3, 2026-08-07)

Round-N+3 task 6. The v2 wall was TrOCR-dominated and its arms' decoded text
differed, so v3 isolates detection (`test-ocr-detect`) and compares at the
box level (greedy center-match: count / per-box coordinate delta / score
delta / prob-map stats).

**O9d verdict — DBNet det flips to GPU on CUDA, now proven at the box level:**

| fixture | CPU wall (3 reps) | CUDA wall (3 reps) | boxes | box compare (cpu ref vs cuda) |
|---|--:|--:|--:|:--|
| scan_page_pd | 3.12 / 2.63 / 2.64 s | **0.53 / 0.44 / 0.45 s** | 295 = 295 | max coord Δ **1.0 px**, max score Δ 0.007, 0 unmatched |
| fox | 0.87-0.89 s | **0.30-0.31 s** | 10 = 10 | max coord Δ **0.0 px**, max score Δ 0.001, 0 unmatched |

Walls include model load + CUDA init, so the det-stage ratio is even larger
than the ~6x/~2.9x shown. Both arms fully deterministic across reps
(intra-arm box lists identical); prob-map above-threshold pixel counts differ
by 1 in 94k on the page. This is the dbnet sibling of the ppocr O11 verdict:
**candidate default = GPU-graph det under CUDA-kind backends** (mirror
`gpu_backend_pref.h`); before making it a DEFAULT, run the one remaining
gate — a CUDA decoded-text roundtrip through a full dbnet pipeline
(LEARNING 35), since ±1 px crops can move a recognizer's text.

**LAYOUT_CONV_F16: the draw came up P100 again — the T4 question stays
open.** On P100 the arm reproduces v2: warm Phase 1 65.5 ms (f32) vs 65.1 ms
(f16) — time-neutral — with the known region drift 20→19 (a quality loss, so
f16 stays gated on P100-class hardware). Re-push for a T4 draw when quota
allows (delete-then-push).

**Infra notes:** the ccache seed is HEALTHY — the harness warmed 829 files
from `${KAGGLE_ACCOUNT}/crispembed-ccache` (bare `.ccache` tree; Kaggle auto-extracts
the seed's tar) and the CUDA build finished in ~2.3 min. v3's local
"ccache: cold build" line was a false alarm (it only knew the tar layout;
fixed). ⚠ The CLI's default credential had rotated to another account — a
bare push landed on the wrong account with the attached datasets silently
dropped (kernel deleted; always select the publishing credential explicitly;
the private operator notes were corrected).

## O7 increment 4: posformer measured FLAT — the BTTR verdict again; ppformulanet-l DEFERRED (box contended, arms unmeasurable) (Apple M1, 2026-08-07)

Round-N+3 task 5, one engine per A/B. **posformer is NOT flipped**, by the
same two rules the HMER increment earned:

- **Where `conv2d_cpu` actually runs**: the DenseNet encoder is a ggml graph
  by default (2450 ms vs scalar-fallback 3457 ms, `POSFORMER_SCALAR_ENCODER`
  arm) — its convs are unreachable by the mk kernel. The reachable convs are
  the ARM's 5×5+1×1 per-decode-step pair, inside a decode stage that is only
  ~12% of the run (323 of 2773 ms) — the inverse of HMER's shape, where
  decode was 75%.
- **True-default A/B, 3 interleaved nt1 pairs, process CPU**
  (formula_quadratic, q4_k): default 1.22-1.24 s user vs `CRISPEMBED_CONV2D_MK=1`
  1.23-1.24 s — dead flat, decoder ms ranges overlap (278-324 vs 315-382),
  outputs byte-identical. Recorded, not flipped, no scope installed
  (matching BTTR's 0.58 s-flat verdict).

**ppformulanet-l: measurement ABORTED, no verdict.** Its 4 `conv2d_cpu` calls
(neck + projection, per-image) are a real candidate, but mid-measurement the
box went to load 31-35 (a parallel session's rustc at ~500%) and same-arm
process-CPU spread hit 2x (7.6-14.3 s) — overlapping arms are not evidence
in either direction. Re-run on a quiet box; outputs were byte-identical
between arms in every pair, so only the timing question is open. got/deepseek
preprocessing convs also remain.

## Post-axis-fix parity re-read: PASSes stand, contrasts stand — and the one open FAIL was a STALE REFERENCE, not the port (ppocr det arbitrated cos 0.25 → 0.9999 PASS) (Apple M1, 2026-08-07)

Round-N+3 task 8: every pre-`0923def7` `cos_min` figure was computed over the
wrong axis, so re-read anything whose NUMBER carried a verdict.

**Sweep result — the recorded decisions survive.** Recorded PASSes are safe by
construction (identical data gives cos 1.0 under any grouping). Cross-arm
contrasts (lfm2_colbert CUDA 0.57-vs-0.998, bidirlm text-tower 0.047,
deepseek L26 0.844→0.958) shared the same wrong grouping on both sides, so
their verdicts stand. The h2ovl quant-ladder decisions were keyed on
`cos_glob` + decoded output, not `cos_min` — unaffected.

**The one live single-arm FAIL arbitrated.** The unowned
`test-ppocrv6-det-diff` FAIL vs `PP-OCRv6_medium_det-fox-ref-final.gguf`
(prob-map cos 0.25, "stale-ref suspicion") re-reads to the SAME number under
the fixed harness — it is a whole-map global cosine (one row), never an axis
casualty. Arbitrated per the standing rule by running the real reference:
`tools/dump_ppocrv6_detector_reference.py` on the safetensors teachers
(the original PP-OCRv6 medium/small detector safetensors and a PaddleX
source checkout):

| arm (fox.png, 800x192 prob map) | vs cached fox-ref | vs FRESH paddle ref |
|---|--:|--:|
| medium det f16 | 0.2501 FAIL | **0.999980 PASS** (\|mine\| 119.07 vs 119.01) |
| small det f16 | 0.2422 FAIL | **0.999883 PASS** |

**The ports were always correct.** Every cached fox-ref generation is stale
or incomplete: `medium -ref`/`-ref2` carry an EMPTY prob map (\|ref\|=0),
`-ref-final` a mismatched one, and all generations have empty intermediate
taps. Fresh dated refs installed:
`PP-OCRv6_{medium,small}_det-fox-ref-20260807.gguf` (live-cache); the old
generations should be treated as dead. (The 2026-08-06 "pre-existing
det-diff FAIL" note below is hereby resolved.)

Round-N+3 task 1 carried "R8 ICB replay — still the top Metal-speed item:
Metal decode is per-op-dispatch bound." The repo already contained the
opposite, measured (2026-07-13, "82-89% GPU-execute … ICB caps at ~18% and is
NOT justified"), and the fork already carries the purpose-built probe
(`CRISPASR_METAL_PROFILE=1`, the §210 ICB-feasibility split: encode+commit =
what an ICB replay collapses, GPU execute+sync = what it cannot touch).
Re-measured on current `main` (`6f69131e`, fork pin `890278a8`), decoded
output verified correct in both runs:

| engine (fox.png, 64-token cap) | per-step graph | steps | mean encode | mean total | **encode share** |
|---|--:|--:|--:|--:|--:|
| glm-ocr q8_0 decode | 612 nodes | 18 | 0.9 ms | 40.9 ms | **2.2%** |
| got-ocr2 q4_k decode | 916 nodes | 16 | 1.1 ms | 22.3 ms | **5.1%** |
| glm vision/prefill graphs | 614-1679 nodes | — | — | — | 0.9-1.4% |

An MTLIndirectCommandBuffer replay collapses only the encode column →
**ceiling 2-5% on the heaviest Metal decoders**, before its own costs
(ICB-compatible kernel plumbing, alloc-once contract on every replayed
graph). Host-side contention inflates encode, so the true share is if
anything lower. The handover's premise is dead on both engines; the queue
item is closed, joining R1/R2/R7 as premise-failed-on-measurement. The real
Metal decode lever remains per-op kernel time (the R6/flat-im2col family);
the dispatch-bound story belongs to CUDA, where graph capture already exists.

## Pageseg round 5: the decoder levers measured — recode-beam/DAWG LOSE on CER at 3-52x the cost; a recognition-confidence floor is what actually reaches ≤0.18 (Fraktur 0.196 → 0.149, opt-in) (Apple M1, 2026-08-07)

Round-N+3 task 2. The brief said `--recode-beam`/`--dawg-score` were "the only
remaining paths to ≤0.18". Both halves of that sentence are now measured, and
both are wrong: the decoder levers lose outright, and a lever the residuals
list already named (recognition-confidence junk rejection) gets under the
target by itself.

**Decoder levers: monotonically worse, and expensive.** Fraktur page
(`german_official_print.jpg`, frk q8-seeded, CER vs official 5.5.2, decoded
text deterministic per arm):

| arm | CER | WER | stage |
|---|--:|--:|--:|
| greedy (default) | **0.1959** | 0.3972 | 3.1 s |
| `--recode-beam 2` | 0.2057 | 0.4326 | 10.4 s |
| `--recode-beam 4` | 0.2125 | 0.4468 | 18.8 s |
| `--recode-beam 8` | 0.2194 | 0.4752 | 37.7 s |
| `--recode-beam 2 --dawg-score` | 0.2037 | 0.4255 | 161.6 s |
| `--recode-beam 4 --dawg-score` | 0.2116 | 0.4397 | 365.9 s |
| `--recode-beam 4 --dawg-score --dawg-prefix-score` | 0.2106 | 0.4397 | 364.4 s |

DAWG scoring needed an artifact first: no shipped tesseract GGUF carries the
`dawg_names`/u8 channel the scorer reads (`kv_u8_array` REQUIRES subtype
UINT8 — a plain python-list embed writes INT32 and the runtime silently loads
0 graphs). Built `tesseract-frk-q8_0-seeded-dawg.gguf` by metadata surgery
from frk.traineddata (all 16 tensors byte-identical to the q8-seeded source,
verified; greedy arm byte-identical, sha `66ddee936331`; loader prints
`loaded 3 optional DAWG graph(s)`). The dictionary bonus does recover a
little of the beam's loss (0.2057 → 0.2037 at width 2) but never reaches
greedy, and the scorer calls `word_bonus` inside the beam's sort comparator —
composing the whole prefix per comparison — for a 15x cost on top of the
beam's 3x. Not worth optimizing a losing lever: **beam+DAWG is closed as a
CER path at current scoring weights.** (The floor below is inert under beam
decode — `char_confs` stays empty there — so the two levers stay independent.)

**The winner: reject regions the recognizer itself disbelieves.** Per-region
mean char confidence separates the Fraktur page's junk decodes cleanly —
garbage sits at 0.23-0.47 (the faded-cursive sliver, the seal line, the
footer-with-noise-band crop, a mostly-empty giant box) while every real line
is ≥ 0.70 (worst good: the decorative "№r 1." at 0.7009). New opt-in
value-parsed gate `CRISPEMBED_TESSERACT_MIN_REC_CONFIDENCE` (unset/≤0 = off,
default; only applies when the model exposes a real per-char confidence
buffer; `candidate_conf=`/`candidate_rejected=` lines under
`CRISPEMBED_TESSERACT_PAGESEG_DEBUG`; `--min-rec-confidence` on
`tools/compare_tesseract_page_metrics.py`):

| floor | Fraktur CER | WER | regions |
|---|--:|--:|--:|
| off | 0.1959 | 0.3972 | 22 |
| 0.45 | 0.1538 | — | 19 |
| 0.50-0.65 (identical output) | **0.1489** | **0.3333** | 18 |

**≤0.18 reached: 0.1489**, purely by not emitting text the recognizer scored
as noise. Off-arm byte-identical to untouched main (sha `66ddee936331`);
recognition itself still runs on every crop, so stage time is unchanged.

**Why opt-in and not default: the harm side is real on agreement-scored
scans.** 24-fixture arms A/B (synth-20 truthed + 4 CC0 vs official), floor
0.55: all 20 synth fixtures byte-identical (the floor never fires on clean
renders); `receipt_historical` improves hugely (6.33 → 3.71 — it was mostly
junk); but three noisy scans measure worse vs official
(`commons_test` +0.005, `commons_example_receipt` +0.030, `german_kurrent`
+0.062) — deleting our low-confidence regions removes text that partially
agreed with official's own reading of those areas (on kurrent, junk agreeing
with junk; on the receipt, faint-but-real text). Floor 0.45 shrinks both the
wins and the losses (kurrent +0.043, receipt_historical only 4.68). The
trade is input-dependent — historical print wins, faint modern scans can
lose — so the gate ships **opt-in, recommended ~0.55 for historical/print
pages**, same policy as round 4's gutter-balance fix.

Gates: orchestrator suite 77/77 with the change; 17/17 page-geometry tests;
default arm byte-identical (Fraktur sha + synth 20/20 identical).

## GLM-OCR vision on Metal: CPU is reference-exact, Metal diverges by AMPLIFICATION — decoded output moves only on the hardest fixture (Apple M1, 2026-08-07)

Round-N+2 task 8, concluded. The earlier entry below established WHERE the
divergence is (a layer-13 cliff, not the "stale merger tap" the handover
recorded) but could not say WHICH side was wrong. Running the real HF forward
settles it, and the answer is the opposite of the standing assumption that "the
port vision is HF-validated".

**The reference is correct.** The real `transformers` `GlmOcrVisionModel`
(5.15.0.dev0, `GlmOcrForConditionalGeneration`) on the identical synthetic
gradient image reproduces the published `glm-ocr-ref-2026-08-07.gguf` at
**cos 1.000000** on both `vis_post_norm` and `vis_merger_output`, with
`|HF| == |ref|` at every one of the 24 layers.

**The port is wrong, and only on Metal.** Same f16 artifact, same reference,
backend the only variable:

| backend | vis_post_norm cos_glob | vis_merger_output cos_glob | |
|---|--:|--:|:--|
| **CPU** | **1.000000** | **1.000000** | PASS |
| **Metal** | 0.958 | 0.940 | FAIL |

**⚠ Severity, corrected by measurement.** An earlier revision of this entry said
"every Mac user runs a degraded vision tower". That was too strong — it read a
per-stage cosine on a *synthetic gradient probe* (which maximises the
ill-conditioning) as if it were an output claim. The decoded-output test,
Metal vs CPU on the q8 artifact:

| fixture | Metal | CPU | |
|---|--:|--:|:--|
| fox | 51 B | 51 B | **identical** |
| scan_strip | 555 B | 555 B | **identical** |
| german_kurrent_handwriting | 357 B | 361 B | **differs** (hyphen/spacing) |

Clean inputs are byte-identical; only the hardest fixture moves. Real and worth
fixing, but not a catastrophe.

**⚠ Patch order is the trap that nearly inverted the verdict.** HF derives its
vision position ids assuming the image processor's merge-**block** patch order.
Fed plain raster order, the real model disagrees with the *correct* reference
from layer 0 (`max_abs` 0.0704 at L0, `vis_merger_output` cos 0.774) — which
reads exactly like a model bug and is not one. In block order the same run gives
cos 1.000000. Any future dumper or parity work on this family must get patch
ordering right before believing a divergence. Tool vendored as
`tools/hf_glm_vision_parity.py`, with both arms kept so the trap stays visible.

**Localization so far — measured, do not re-derive:**
- NOT the reference and NOT the numpy dumper (HF agrees with both).
- NOT matmul precision. The CPU arm passes with f16 matmuls
  (`GLM_OCR_VISION_F16MM=1`) *as well as* the default f32-cast path, and
  `ggml_mul_mat_set_prec(GGML_PREC_F32)` on both attention matmuls moves Metal
  by nothing (cos_glob 0.958 before and after — tried, measured, reverted).
- NOT a per-layer structural error. Layer 0 is cos 1.000000 on Metal too; drift
  enters at layer 10 and cliffs at 13 (|mine| 1016.7 vs 855.4) — the point where
  activations first grow large. This ViT reaches |x| ~86000 by layer 23, past
  F16's 65504 ceiling.

**Bisection done, on genuine truncated output.** Two permanent diagnostics were
added for it — `GLM_OCR_VISION_MAX_LAYERS=N` (runs N blocks and returns the real
graph output, post-norm skipped) and `GLM_OCR_DUMP_VIS_OUTPUT=<path>` — because
`set_output` snapshots are documented to read cos ~1.0 on the Metal sched while
the real forward is wrong. Metal vs CPU at the same depth:

| depth | cos(metal,cpu) | max_abs | rel |
|---|--:|--:|--:|
| N=1 | 0.99999987 | 0.0031 | ~5.7e-6 |
| N=2 | 0.99999969 | 0.0060 | ~7e-6 |

So the divergence **starts at ordinary f32 reduction-order magnitude** and is
then amplified: the error grows ~1.7×/layer while the signal grows only
~1.24×, compounding to cos_glob 0.956 by post_norm. That is the signature of an
ill-conditioned stack (|x| reaches ~86000), not of one broken kernel — which is
why no single op accounts for it, and why the CPU arm, sharing BLAS-style
reduction order with the numpy reference, tracks it to cos 1.000000.

**Clean negative worth recording** (do not redo): the sched *did* place the
graph's first weight-less `RMS_NORM` and its leaf input on CPU — exactly the
dev-guide gotcha — with `GGML_SCHED_DEBUG=2` showing `SPLIT #1: CPU` and both
`node_2` and `vis_embed_in` crossing the boundary. `GLM_OCR_VISION_PIN_INPUT=1`
removes that split entirely (single MTL0 split, no copies) and the divergence is
**unchanged**. The guide predicted this ("pinning the input … do NOT fix it").
The gate ships opt-in since it wins nothing measured.

**Mitigation available today**: `GLM_OCR_FORCE_CPU=1` for reference-faithful
vision where that matters more than speed.

Environment note: this required upgrading the conda `transformers` 4.57.6 →
5.15.0.dev0 (plus `huggingface_hub` 0.36.2 → 1.26.1 and `safetensors` 0.5.3 →
0.8.0). `optimum-onnx` pins `transformers<4.58` and now conflicts; roll back with
`pip install "transformers==4.57.6" "huggingface_hub==0.36.2"` if that matters.

## O7 increment 3: HMER adopts the conv2d mk kernel — −25.7% process CPU, byte-identical; the conv-heavy stage was the COVERAGE ATTENTION, not the encoder (Apple M1, 2026-08-07)

Round-N+2 task 5. Candidate selection was by measurement, not by architecture
label: of the engines with models on disk, BTTR on the small formula fixture is
0.58 s total in BOTH arms (too small to matter, the pplcnet verdict again),
while HMER costs 3.4 s and moves.

**Where the convs actually are.** HMER is a "DenseNet-121 encoder + GRU
attention decoder", so the encoder looks like the conv-heavy stage — and it is
not. `CRISPEMBED_HMER_BENCH=1` shows the encoder runs as a **ggml graph** by
default (1187 ms of a 4738 ms page), with the scalar `run_encoder` only a
fallback behind `HMER_OCR_SCALAR_ENCODER`. The `conv2d_cpu` calls that matter
are the two **coverage-attention** convs in `decoder_step`, executed once per
decoded token inside the 3548 ms decode. The scope goes around `greedy_decode`
— one construction for the whole loop — carrying `ctx->n_threads`.

| fixture | opt-out (`MK=0`) | new default | Δ | output |
|---|--:|--:|--:|:--|
| public_domain_formula_photo | 3.42 s | **2.54 s** | −25.7% | `920ddb5113` both |
| mixtex_pow | 1.37 s | **1.12 s** | −18.2% | `6cfa1965bf` both |
| arabic_handwriting | 1.48–1.51 s | **1.29–1.31 s** | −13.2% | `3d6b0df7cb` both |

3 interleaved runs per arm per fixture, nt1-vs-nt1, process CPU (user+sys), and
byte-identical output in every arm — the numbers above are the full observed
ranges, which do not overlap.

**The control that nearly got skipped.** The first pass measured
`CRISPEMBED_CONV2D_GEMM=0` against `CRISPEMBED_CONV2D_MK=1` and read the gap as
the win. That comparison cannot tell you whether the *default* was already on
the gemm path — the forced-legacy arm is not the shipped one. Measuring the true
default (no conv env var at all) was necessary and confirmed it sits with legacy
(3.36–3.76 s vs 3.36–3.38 s), so the −24% is against what users actually run.

The interchange ALONE is flat-to-worse here (`CRISPEMBED_CONV2D_GEMM=1`:
3.43–3.46 s vs the 3.36–3.40 s default), reproducing the R6 M1 result that the
win is the register-blocked micro-kernel rather than the loop interchange.

Also fixed in passing: `HMER_OCR_SCALAR_ENCODER` was a presence test, so the
documented off-switch `=0` turned the scalar encoder ON. Now `core_env::on`.

Gates: 196/196 core-cpu-ops, 77/77 orchestrator, 12/12 CI model-free binaries,
full build clean. `CRISPEMBED_CONV2D_MK=0` restores the reference loop
(verified byte-identical, above).

## GLM vision parity: the "stale merger tap" is a layer-13 cliff, and cos_min itself was measured over the WRONG axis for every engine (Apple M1, 2026-08-07)

Round-N+2 task 8. The brief was "fix the `vis_merger_output` staleness (cos
0.34) so the vision sections gate again". Re-measuring first (prime directive)
overturned both halves of that: the merger is not the first divergence, and
nothing about it is known to be stale.

**Harness bug first — `cos_min` was computed over the SLOW axis.**
`crispembed_diff::Ref::compare()` defaulted its row size to `shape.back()`.
`shape` is GGUF dims in ne order and the dumpers write numpy `(n_tokens, D)`
row-major, which gguf stores as `ne = [D, n_tokens]` — so `back()` is
`n_tokens`. Rows were arbitrary slices straddling token boundaries (GLM vision:
576-float slices of 1024-float tokens, **0.5625 tokens each**), and `cos_min` —
whose whole purpose is to isolate "a single mishandled token position" — was
computed over groupings corresponding to nothing. It survived because identical
data gives cos 1.0 under *any* grouping, so every at-reference-precision stage
still read 1.000000; the number only turns to nonsense once there is a
difference to measure, i.e. exactly when it is relied on. `test_dbnet_diff.cpp`
was already passing `row_dim=0` explicitly — the right conclusion, reached once
and never generalised. **This changes reported `cos_min` for every engine**
(GLM `vis_layer_0` 0.999998 → 1.000000, `vis_merger_output` 0.3398 → 0.4437).

**Then the actual picture** — visible only after adding `|mine|`/`|ref|` and the
aggregate cosines, which were already on the `Report` and simply never printed
(HARD RULE #2b, again):

| stage | cos_min | cos_glob | cos_mean | \|mine\| | \|ref\| |
|---|--:|--:|--:|--:|--:|
| vis_layer_9 | 0.9996 | 0.99998 | 0.99998 | 1045.0 | 1045.0 |
| vis_layer_12 | 0.9809 | 0.9986 | 0.9988 | 861.1 | 859.5 |
| **vis_layer_13** | **0.3687** | **0.8883** | 0.9899 | **1016.7** | **855.4** |
| vis_layer_15 | −0.1115 | 0.6882 | 0.9721 | 11566 | 11832 |
| vis_layer_23 | −0.0149 | 0.8264 | 0.9621 | 86223 | 86006 |
| vis_post_norm | −0.0315 | 0.9581 | 0.9608 | 677.9 | 678.9 |
| vis_merger_output | 0.4437 | 0.9404 | 0.9406 | 22.24 | 22.36 |
| llm_layer_0..15 | 1.000000 | 1.000000 | 1.000000 | — | — |

Layer 13 takes an input matching to 0.19% and emits one **18.8% larger**, while
the reference's *shrinks* 0.5%. `cos_mean` stays 0.91–0.99 while `cos_glob`
craters, so the disagreement lives in a few very-high-magnitude dimensions: this
stack has massive activations (|x| 861 → 86000 over ten layers, with a ~9× gain
in the L14→L15 step alone).

**Ruled out by measurement:** weight quantization — the q8_0 artifact reproduces
the same cliff (|mine| 1014.2 vs f16's 1016.7 against |ref| 855.4), so 4× coarser
weights move the port 0.25% against an 18.8% gap; a broken f16 conversion — no
inf/nan anywhere in the vision weights and max|w| a uniform 1.6–3.1 across all 24
blocks; and a per-*layer* structural difference — HF `GlmOcrVisionModel.forward`
(transformers 5.0.1dev0, `GlmOcrForConditionalGeneration`, fetched and read)
applies an identical block to every layer, so nothing can be special about 13.

**Not ruled out, and the leading hypothesis: arithmetic amplification.** q8-vs-f16
varies only weight *precision* and shares the port's op order and f32
accumulation, so it says nothing about op-order differences against a numpy f32
reference — and at ~9× per-layer gain a small input difference in an amplifying
direction is enough. (An earlier reading of that q8 result as proof of a
structural cause was too strong and is corrected here.)

**Which side is wrong is NOT settled, by design.** It needs the real HF forward
on the same input — the standing rule, and this dumper has already been wrong
once (the `097978cd` rope pairing). The GLM-OCR weights are not in the local
cache and the designated volume is at 100%, so no port or dumper math was
touched. Supporting evidence for the dumper being the suspect: the LLM taps read
cos 1.000000 at all 16 layers because the rope fix HF-anchored them, while the
vision sections were never re-anchored.

**Concrete lead recorded at the code site, UNVERIFIED**: HF merges 2×2 with
`hidden_states.view(-1, merge, merge, C).permute(0, 3, 1, 2)` — four
*consecutive sequence positions*, which is a spatial 2×2 only because the image
processor pre-orders patches into merge blocks. The diff path feeds raw
raster-ordered pixels straight to `encode_vision()`, bypassing that reordering,
while both the port and the dumper take a genuine 2D window of the 24×24 grid.
On the synthetic input those groupings differ, which would hit
`vis_merger_output` on top of what it inherits from layer 13.

Gates: orchestrator suite 77/77; `test-env-gate` / `test-no-repeat-ngram` /
`test-imatrix-alias` green; full build clean.

## Pageseg round 4: the H9 router never had better segmentation params — it had CLEANUP; the coupling is unbundled and the explicit-classical contract restored (Apple M1, 2026-08-07)

Round-N+2 task 2. The handover recorded "the router path BEATS the forced-classical
arm (0.196 vs 0.218) — the stage params differ and nobody knows exactly which one
helps". Measured: **no stage parameter differs at all.**

**The whole gap was preprocessing.** `ocr_orchestrator.cpp` skipped the generic
deskew/crop/whiten cleanup whenever `page_segmentation` / `CRISPEMBED_TESSERACT_PAGESEG`
was set — but the router never sets that flag, so the router's classical route kept
cleanup and the explicitly-flagged one did not. Same segmenter, different image.
Forced-classical WITH cleanup reproduces the router **byte-for-byte**:

| arm (Fraktur page, `german_official_print.jpg`, frk) | CER | WER | regions | chars | text sha |
|---|--:|--:|--:|--:|:--|
| router default (classical + cleanup) | **0.1988** | 0.4113 | 22 | 1111 | `832a55e89039` |
| forced-classical, unified (this change) | **0.1988** | 0.4113 | 22 | 1111 | `832a55e89039` |
| forced-classical + `PAGESEG_CLEANUP=0` (legacy skip) | 0.2214 | 0.4681 | 21 | 962 | `2fecf437abd7` |
| `SEG_ROUTER=0` (dbnet-first opt-out) | 0.2360 | 0.4043 | 21 | 1014 | `fd0fed3180ad` |

Confirmed across the 24-fixture arms corpus (20 truthed synthetic renders + 4 CC0):
forced-classical+cleanup == router on **24/24**. The cleanup skip is now its own
value-parsed gate rather than a rider on the segmentation flag — the unbundling
`PERFORMANCE.md` itself recommended in the H9 section ("the cleanup coupling should
be unbundled from the segmentation choice, since they are independent decisions
that the single `PAGESEG` flag currently forces to move together").

**Second defect, found on the way: the router was overriding explicit callers.**
`--tesseract-pageseg` on the two-column `commons_test_ocr_document` still ended on
DBNet (`path=dbnet(fallback)`) — with the router defaulted ON, the flag had silently
stopped forcing anything, and the H9 commit's claim that it "still forces classical
unconditionally" was false. The router now routes but does not veto: the column
fallback is suppressed for an explicit request (the degenerate empty-boxes fallback
is kept — that is a failure guard, not a preference). Verified on all five fixtures
where the two used to diverge: `--tesseract-pageseg` output is now byte-identical to
`SEG_ROUTER=0 --tesseract-pageseg`, i.e. unambiguously classical.

**Which cleanup default is right is input-dependent — recorded, not hidden.** Over
the 20 truthed synthetic renders the legacy skip is still better (mean CER 0.0110 vs
0.0202); every real scan measured prefers cleanup (Fraktur 0.2214 → 0.1988,
`receipt_historical` 20 → 776 chars, `commons_example_receipt` 264 → 362,
`commons_test` 1671 → 2060). The unified default follows the production router, and
rendered-text callers set `CRISPEMBED_TESSERACT_PAGESEG_CLEANUP=0`.

**Column-detector false positives are REAL but fixing them does not pay — ships
opt-in.** `pageseg_column_count`'s accept test ("most text rows have ink on both
sides of the gutter") cannot separate the cases and does not: true two-column
commons_test scores 0.60, the two false positives 0.62 and 0.82. A single ragged
line with one vertically-aligned word gap looks exactly like two columns to it. What
does separate them is **ink balance across the gutter** — which is what "two
columns" means rather than a fitted number:

| fixture | gutter w | w/page | ink L/R | balance | old accept test |
|---|--:|--:|--:|--:|--:|
| commons_test (**true 2-col**) | 106 px | 0.055 | 129280/129555 | **1.00** | 0.60 |
| synth_02_clean (false pos) | 8 px | 0.011 | 6998/1946 | **0.28** | 0.62 |
| synth_03_clean (false pos) | 8 px | 0.012 | 3682/910 | **0.25** | 0.82 |

Added as an ADDITIONAL accept condition (so it can only move a page DBNet →
classical, never the reverse) with a width escape at 0.03·w for a genuine gutter
whose second column is mostly empty. Red-green: commons_test stays `columns=2`, both
false positives become `columns=1`, `..._GUTTER_BALANCE=0` restores the old accept.
**But the decoded output is a WASH** — synth_02_clean 0.0146 → 0.0000 and
synth_02_skew 0.0219 → 0.0000 against synth_01_noise 0.0299 → 0.0746 and
synth_03_clean 0.0439 → 0.0614, mean 0.0189 → 0.0202. The two regressions are pages
the false positive was accidentally routing to DBNet, which wins on them. So the
column count is a *proxy* for "which segmenter wins" and making the proxy honest does
not by itself improve routing. Per the standing rule it ships **opt-in**
(`CRISPEMBED_TESSERACT_SEG_GUTTER_BALANCE=1`), kept rather than deleted — the
mis-classification is real and a better router will want it.

Gates: production default **byte-identical on 24/24** arms fixtures (router arm
sha-for-sha vs pre-change); Fraktur unchanged at 0.1988; model-free orchestrator
suite 77/77; the 12 CI model-free binaries 0 failures; `test-env-gate` 19 checks;
`test_tesseract_page_geometry` 17 tests. Also fixed: the comparator's
`detector_route` field reported the *requested* route as if observed (it read
"dbnet" for runs the router sent to classical, and "native-tesseract-pageseg" for
runs the router had re-routed away) — now `detector_route_requested` plus a
`detector_route_observed` parsed from the run's own router line, with an absent line
reported as `None` rather than guessed. Same class as the round-3 ROW_DEBUG label bug.

**Residual toward the ≤0.18 target**: unchanged and still the two known items —
the ornament/crest rows' ~60 junk chars need a recognition-confidence signal, and
`--recode-beam`/`--dawg-score` remain unmeasured post-int8-cache. This round bought
correctness and coherence, not the 0.02 CER.

## GLM-OCR mrope pairing fixed — the "thin-strip hallucination" AND the SubtitleEdit '-ich' runaway were one LM rope bug; port now text-identical to the HF reference (Apple M1, 2026-08-07)

Round-N+1 task 3. The queue framed it as a stop-criterion/attention-sink
investigation on wide-short inputs; the bisection went elsewhere entirely.

**Root cause**: GLM-4V's text attention rotates INTERLEAVED dim pairs
(`rotate_half_llm`: `x[0::2]/x[1::2]`, cos `repeat_interleave(2)`), while
ggml's `GGML_ROPE_TYPE_MROPE` rotates NEOX split-half pairs `(j, j+hd/2)`
— and the converter exported q/k verbatim. Every ROTATED position was
mis-paired; position 0 was exact. Text survived on redundancy (fluent
output, argmax intact for ~64 steps), and the failure only surfaced where
decoding needs precise retrieval — wide image grids (scan_strip derailed
into LM paraphrase at the first image-critical token) and repetitive
structure (the Kurrent '-ich' runaway a real user hit in
SubtitleEdit-13238 was the SAME bug — with the rope fixed the runaway is
gone even with the ngram guard disabled, 360 B vs 2051 B).

**Bisection (every step measured, three hypotheses falsified)**: HF
transcribes the strip perfectly → port defect. Learned-pos-embed theory
falsified against the checkpoint (GLM-OCR `del self.embeddings`).
Injecting HF's merged vision embeds still derails → LM-side. mrope
position ids, prompt ids, sections [16,24,24] all match HF. f16 derails
identically → not quant. Text-only forward vs HF: **position-0 token cos
1.00000 at every layer, rotated positions diverge from layer 0**
(logits mean|Δ| 0.86) → the rotation itself. (The old "parity" refs
compared the port against a numpy script sharing the same pairing — a
self-consistent reference validates nothing about the convention.)

**Fix**: load-time permutation of each head's q/k output rows from
interleaved to NEOX order — ggml's rotation then equals HF's exactly,
Q·K dot products are invariant to the shared permutation, and **all
existing GGUF artifacts work unchanged** (no re-publish; SubtitleEdit
users get it with the next release). `GLM_OCR_NO_ROPE_PERMUTE=1` = old
behavior.

| | before | after |
|---|---|---|
| text-only logits mean\|Δ\| vs HF | 0.86 | **0.0012** (f16 noise) |
| per-layer hidden cos (rotated tokens) | 0.99→0.93 | **1.000000** (through L14) |
| scan_strip | derails at token ~65 | **text-identical to HF** (f16 AND published q8) |
| german_kurrent, guard OFF | 2051 B '-ich' runaway | 360 B, no runaway |
| fox / tiny | baseline / `$$\mathrm{Hi}$$` | byte-stable / `H i` |

Gates: 77/77 model-free suite; fox stable; strip probes (2x, square-pad)
all clean now. Sibling audit: qwen2vl (MROPE, NEOX-trained ✓), qwen3vl
(IMROPE ✓); **unlimited_ocr rope-pairing audit vs its HF reference is an
open follow-up** (plain NEOX 1-D rope, GLM-family model). New permanent
diagnostics: `GLM_OCR_DUMP_LOGITS`, `GLM_OCR_DUMP_LLM_LAYERS`.

## O7 first adoption: per-engine conv2d prefs + R6 mk default on the ppocrv6-det scalar path — −26% process CPU, byte-identical (Apple M1, 2026-08-07)

Round N+1 task 5, first increment. `conv2d_cpu` now reads a thread_local
per-engine prefs hook (`core_cpu::conv2d_prefs_scope`) when the
`CRISPEMBED_CONV2D_*` env vars are unset; env keeps absolute precedence in
BOTH directions (`=0` forces the reference loop on a flipped engine — the
old presence-cached statics could not express that). The scope carries the
engine's own `n_threads` into `conv2d_im2col_cpu`, closing the O13b-class
gap for this helper.

**ppocrv6-det scalar path flipped** (the `DET_SCALAR=1` / graph-failure
fallback — the exact path the R6 kernels were measured on). Medium det,
`german_official_print` (1920x2518), nt1-vs-nt1, 3 interleaved same-binary
pairs, process CPU time:

| arm | pair 1 | pair 2 | pair 3 |
|---|--:|--:|--:|
| reference loop (`CRISPEMBED_CONV2D_MK=0`) | 51.9 s | 52.4 s | 52.4 s |
| mk default | **38.5 s** | **39.4 s** | **38.3 s** |

Detector regions 24=24 in every arm; full stdout byte-identical modulo
the timing line; the default GRAPH path (unaffected by construction) is
also identical between arms in all pairs. Unit gate 196/196; model-free
orchestrator suite 77/77.

Not flipped, recorded honestly: `text_sr` (no distributable model exists
to run the decoded-output gate — flip is drafted as a comment at the
scope site); `nafnet` (its default is the ggml conv path, not this
helper). Remaining O7 candidates need their engines' scalar paths
exercised with real models one A/B at a time.

## Pageseg quality round 3: band-clustered rows + rise-gated faint-line widening — classical Fraktur CER 0.271 → 0.218 (beats the 0.235 dbnet-parity target), zero regressions on the 24-image arms gate, default ON (Apple M1, 2026-08-06)

Fable task 1 of the round-N+1 handover. Round 2's scoping held up on
current main (row map re-measured before coding: `threshold=82 blobs=1071
median_h=6 max_row_gap=4`), but the crop-dump diagnosis REFRAMED the
defect: the "vanished Inhalt line" was two problems, and only one of them
was row grouping.

**Defect 1 — fragment-chained rows** (`segment_gray_components_legacy`):
the greedy y0-sorted chain assigns 6 px ink fragments by adjacency to the
MOST RECENT row only; one tall span merges lines while a late-sorting
line orphans into a <2-blob row and is filtered. Fix: rows from the
blob-mass vertical profile — pass-1 bands already matched the true line
map almost exactly; the entire difficulty was the SPLIT policy. Two
falsified cuts recorded: (a) count-driven splitting (band height /
typical height) is wrong in BOTH directions — the 172 px display masthead
is ONE line (shallow interior valleys) while two tightly-set small-print
lines fit under two typical heights with a near-zero interline valley;
(b) a global-argmin valley finder lands in a band's sparse descender tail
(measured: cut=1054 flank 1.4 while the real valley sat unexamined) — the
shipped cut is score-based over running left/right maxima with depth
`mass <= 0.30 × min(flanks)`, recursion re-examining halves, and min-part
capped by the blob scale so a single merged band (skewed page) still
splits (uncapped, base_height degenerates to the multi-line height and
recursion cannot reach the second valley — the v5 skew collapse).

**Defect 2 — clipped faint lines**: most fragments of the faded
small-print Inhalt lines fall below the blob area/height floor, so
blob-extreme crops kept only the surviving middle ("ffend die
Uebertraquna…"). Crops now extend over raster ink columns, per-side
acceptance by a MEASURED discriminator: column counts are inseparable
(faint 8 qualifying over 292 px vs noise 7 over 194), but faded ink's
active-column density RISES under a more permissive threshold
(+20→+60: 0.17→0.39, 0.11→0.33) while salt-and-pepper stays FLAT
(0.04→0.04, including a dense 0.40 patch that defeats any absolute
floor); dark text accepts via near-floor density ≥ 0.5 (noise's flat
maximum was 0.40).

| | legacy (opt-out) | band (default) |
|---|--:|--:|
| Fraktur page CER (vs official 5.5.2) | 0.2713 | **0.2184** |
| Fraktur WER | 0.5248 | **0.4681** |
| stage total (3 interleaved pairs) | 467-474 ms | 471-478 ms |
| synth-20 mean CER | 0.0169 | **0.0044** |

Gates: 24-image arms A/B (synth 20 + 4 CC0) — band wins or ties EVERY
fixture (skew 0.0164/0.0224/0.0073→0.0000, clean 0.0149→0.0000, blur
0.0292→0.0146 and 0.0263→0.0000, commons_test 0.944→0.730, all noise
fixtures identical); truth-less CC0 spot checks recover whole lines
(receipt payment/product lines, Kurrent Bürger-Brief structure vs 7 junk
fragments); model-free orchestrator suite 77/77; opt-out arm
byte-identical to pre-change main; dbnet route untouched by construction.
Also fixed: the ROW_DEBUG `out=` label (was index-based vs the filtered
list; now tracks actual emission and prints true x spans).

**Residuals to below ~0.21**: the ornament/crest rows still decode ~60
junk chars ('„AM I|.', 'SEEEGENSMWEENa1…' — needs the
recognition-confidence signal); the Auditoriats line is recovered but
decodes poorly (very faded — recognizer-side); `--recode-beam`/
`--dawg-score` remain unmeasured post-int8-cache.

## O10 Vulkan bring-up probe: NO — Kaggle GPU containers mount no NVIDIA Vulkan userspace (kernel `${KAGGLE_ACCOUNT}/crispembed-vulkan-probe` v2, P100, 2026-08-06)

Yes/no deliverable, answered NO with evidence, no optimization claims:

- **The fatal wall is the container runtime, not packaging**: no
  `/usr/share/vulkan/icd.d/` manifests and no `libGLX_nvidia.so.0` (driver
  580.159.04 mounts only the CUDA/compute userspace — the NVIDIA container
  runtime's compute+utility capabilities, never graphics/Vulkan). Writing a
  standard `nvidia_icd.json` cannot help when the library it points at does
  not exist. Not fixable from inside a kernel.
- Secondary (moot but recorded for if the wall ever falls): `glslc` is not
  apt-installable on the jammy base (`E: Unable to locate package glslc`
  aborts the whole vulkan-tools transaction; use the shaderc prebuilt), and
  ggml's `-DGGML_VULKAN=ON` configure correctly refuses without it.
- v1 of this probe reported spurious stage-2/3 successes — every rc was
  laundered through `... 2>&1 | tail` (HARD RULE 8's exact trap, in the
  probe's own harness). v2 captures rcs directly; only v2 is evidence.
- Consequence for the R1-R8/O-series Vulkan lane: **CPU lavapipe remains
  the only Kaggle-viable Vulkan validation** (as the v0.17 sync notes
  already recorded); real-GPU Vulkan verdicts need non-Kaggle hardware
  (the MoltenVK-on-M1 route, or a cloud box with graphics capabilities).

## Pageseg quality round 1: separator rejection takes the classical Fraktur CER 0.412 → 0.271 and makes the route faster — the garbage was RULES, not recognition (Apple M1, 2026-08-06)

Fable-task 4, first landing. Per-line diagnosis (`--per-line` /
`--crop-dump-dir` on `compare_tesseract_page_metrics.py`) showed the
classical route's CER deficit was dominated by NON-TEXT crops: the
Reichsgesetzblatt masthead's two horizontal rules (1365x21 / 1473x22 px,
aspect 65-67) each fed the LSTM and flooded 60-300 garbage characters
(`"---=zzz…`, `eeeezee…`) — native emitted 1110 chars vs official's 881.
The three gated experimental segmentation policies are all far WORSE
(projection CER 4.14, component 0.98, baseline 1.59 — they over-split into
48-67 rows); legacy-fallback's 23 rows was already the best geometry.

**Fix: classical separator rejection** (`reject_separator_rows` in
`tesseract_pageseg.cpp`, applied by both the projection and component-legacy
segmenters; `CRISPEMBED_TESSERACT_PAGESEG_KEEP_RULES=1` restores). The
discriminator was chosen from MEASURED crop statistics, and the first cut
failed honestly: max-scanline-ink >= 80% missed both rules (dashed/faded
1899 print — max scanline only 33-35%). The measured separation is **column
coverage** (fraction of box columns with any ink): rules 0.99-1.00 even
when dashed, every text row <= 0.76 (dense blackletter masthead worst).
Final test: coverage >= 0.90 AND height <= 0.6x median row height AND
aspect >= 8.

| | before | after |
|---|--:|--:|
| Fraktur page CER (vs official 5.5.2) | 0.4123 | **0.2713** |
| native chars (official: 881) | 1110 | **890** |
| stage total | 1307 ms | **1115 ms** |

Gates: synthetic 20-fixture corpus mean CER identical between arms
(0.02210 — the filter is a no-op where no rules exist); 4 CC0 fixtures
byte-identical between arms; orchestrator tests + model-free spot checks
green. dbnet route untouched by construction.

**Residuals to 0.235 (the dbnet route's CER), documented for round 2:**
ornament/crest fragments (~60 junk chars; col-coverage 0.19-0.36 —
geometrically text-like, needs a recognition-confidence or rule-adjacency
signal), one right-truncated row (crop-04 loses its tail mid-word — the
split-band x-tightening's column_ink>=4 threshold is suspect), and genuine
Fraktur recognition errors (decoder/recoder semantics — the
`--recode-beam`/`--dawg-score` levers exist and are unmeasured on this
page since the int8-cache landing).

## R6 register-blocked GEMM micro-kernel: −34% process CPU on M1, ~−40% on the x86 det stage, decoded output byte-identical on both — ships opt-in (2026-08-06)

Fable-task 3, the "further step" the R6 tile contract left open. The
im2col-tile consume computed one `dot_product` per output element (2 loads
per 4-8 MACs); the micro-kernel consumes packed weight blocks ([k][r],
packed once per call) against packed column blocks ([k][c], packed per tile
from the L2-resident col buffer) with an outer-product update — NEON 4x4
via `vfmaq_laneq` (2 loads per 16 MACs), AVX2 8x4 via broadcast-FMA (2
loads + 4 broadcasts per 32 MACs), scalar fallback; oc/position remainders
keep the dot consume. Opt-in `CRISPEMBED_CONV2D_MK=1` (implies the GEMM
path); the bitwise tile path is untouched and remains the exact-equality
reference arm; the mk arm is tolerance-gated (≤1e-4 magnitude-scaled,
196/196 unit checks, 9 shapes × nt=1,4) because it reorders per-element
accumulation.

**M1** (medium scalar det page, 3 interleaved pairs): wall useless (2.3x
same-arm spread under parallel-session load); CPU time decisive — process
user 25.8-27.0 s (GEMM nt=4) → **17.7-18.0 s (−34%)** with det the only
changed stage; decoded text byte-identical (`a3a5f938`). A win where the
plain interchange had LOST (M1's shared 12 MB L2 already held the weights —
the mk win is FLOP-side, not cache-side, so it survives).

**x86** (kernel `${KAGGLE_ACCOUNT}/crispembed-mk-ab` v1, 2.2 GHz Xeon AVX2, 3 rounds,
CPU-time via rusage): AVX2 unit gate 196/196 on its first x86 run; process
CPU legacy 252.8-254.5 s / gemm-nt1 251.3-252.9 / **mk-nt1 238.7-241.7
(−14 s ≈ −40% of the ~35 s det-stage share)** / mk-nt4 245.8-247.9
(threading costs CPU seconds, buys wall); decoded output byte-identical
across ALL five arms. The mk stacks on the interchange win exactly as the
small-L2 story predicted.

Stays opt-in with the rest of the `conv2d_cpu` family (per-engine adoption
is the O7 item); the decoded-output identity on both architectures makes
future flips a formality for the engines measured here.

## sched alloc-once/compute-many FIXED in the fork — the O6 replay crash was a restore-on-success design assumption, not a Metal bug (2026-08-06)

Fable-task 5. The `UOCR_PD=1 UOCR_PD_REPLAY=1` gen=2 SIGSEGV was localized
with a new fork diagnostic (`CRISPASR_METAL_PROFILE=3`: per-op profile plus
a pre-encode node/src-buffer trace): the second compute of the stored splits
executed a Metal node whose src still pointed at the CPU split's output —
`ggml_metal_buffer_get_id` then dereferences a CPU buffer's context as a
Metal buffer (poisoned AGXBuffer). Root cause in the fork's sched: split
rewires user-graph srcs to its input copies and RESTORES them on every exit
of compute_splits — correct for the universal reset-per-step pattern,
fatal for alloc-once/compute-many (the replay ran with original
cross-backend srcs).

Fork fix `890278a8` (`sync/upstream-v0.17`): the mutation log records the
rewired src, compute_splits re-applies at entry, and disposal is
state-flagged. Two wrong intermediate cuts recorded honestly, each caught
by a regression the other case demanded: restore-at-reset writes into
recycled graph memory when engines rebuild graphs (vision CPY asserted with
a foreign src), while a pure clear leaves a build-then-run engine's graph
mutated across its alloc-to-first-compute reset (ppocr decoded 0 regions).
The flag distinguishes applied vs restored logs; only applied logs are
written back at disposal.

Verified (M1): the replay repro runs end-to-end (was SIGSEGV at gen=2,
4/4); ppocr medium page byte-identical (`a3a5f938`), layout_detect
byte-identical (`afde4fd4`), unlimited-ocr default unchanged, 4/4
model-free spot checks. Honest PD verdict UNCHANGED: replay ≈ re-init
(181 vs 166 ms/step, single noisy samples) and the PD decode still
diverges — PD stays opt-in research; what this fix buys is a SAFE sched
contract for every future persistent-graph engine (deepseek-style
reset-per-step no longer the only crash-free pattern) and it unblocks the
R8 ICB-replay lane, which needs exactly alloc-once/compute-many.

## layout O2b: six value projections share one input — batched GPU graph is 3.5x on the stage, ships OPT-IN on a 0.500-score threshold flip (Apple M1, 2026-08-06)

Fable-task 6. Re-profiled Phase 2 on current main FIRST (flat-im2col moved
every layout number): Phase 1 is now 561-701 ms (was ~1.4 s), Phase 2
545-588 ms with **value-proj 178-211 ms as the new #1 stage (~35%)** —
larger in share than the O2-era ~101 ms estimate. The CPU lane has no
headroom: `cpu_linear` is already AXPY-vectorized + threaded and runs at its
memory-bound ceiling at `-t 4`.

Structural fact the estimate missed: `memory` (the encoder output) is
CONSTANT across the six decoder layers — all six value projections consume
the same input, so one single-backend gallocr graph computes them together
(one 11-MB upload, one shared transpose-cont, six mul_mats + bias, one
readback per layer). Measured: value-proj **178-211 -> 54-55 ms (3.5x)**,
Phase 2 545-588 -> **366-385 ms (~35%)**, page call ~1.21 -> ~1.14 s.

**Ships opt-in (`CRISPEMBED_LAYOUT_VALPROJ_GPU=1`), default OFF:** the GPU
contraction order is not byte-identical. 6-fixture sweep: 3 pages
byte-identical; german_official / receipt_example show +-0.001 score /
+-0.1 px jitter; **commons_test flips a borderline region at score exactly
0.500 across the confidence threshold (13 -> 14 regions)** — the
LAYOUT_CONV_F16 drift class, so the default stays CPU per the A/B rule
(default arm verified byte-identical to baseline). Follow-ups that could
earn the flip: region-level quality gate across the full fixture set, score
hysteresis at the threshold, and the CUDA arm (different contraction there
anyway; det/rec already flipped on CUDA).

## CUDA-rec 0-results: quantized graph residents uploaded F32 bytes as q8_0 blocks — fixed, byte-exact on P100; det flips to GPU-by-default on CUDA (O11) (2026-08-06)

Fable-task 1. The conv-ab v2 capture's two suspects (logits readback layout,
CTC decode) were both wrong — and the bug was never CUDA-specific.
`pp_graph_resident`'s native-quant path (keep a quantized head weight in its
native type on GPU backends, `pp_graph_linear`) fell into the F32 upload
branch: it dequantized the source to floats and copied those raw bit
patterns into a q8_0-typed resident. The f16 scale field decoded from float
mantissa bytes lands on Inf/NaN, all 18,710 logits go NaN, and
`max_element`'s NaN-poisoned compare returns index 0 — the CTC blank — so
every crop decodes to the empty string: `boxes=38 results=0`, rc=0,
activations sane through stage4 (the exact capture signature).

**Reproduced on M1 Metal** with the q8-head artifact (`results=0`): Metal
had only ever been validated on the f16 artifact, which is why the bug wore
a CUDA costume. Fix: same-type residents copy the raw source bytes (staged
through the host — the source may sit in a backend buffer); cross-type keeps
the F16/F32 conversion paths, asserted exhaustive.

**Proof (kernel `${KAGGLE_ACCOUNT}/crispembed-cuda-rec-fix` v1, Tesla P100):** q8-head
CUDA fused graph vs `NO_GRAPH` scalar CPU reference — strip 12=12 regions,
page 38=38, decoded text **byte-identical** (similarity 1.0000) on both
fixtures; f16 control healthy. M1 gates: q8 strip 0→12 results conf 0.94,
q8 graph == scalar reference byte-for-byte, f16 page byte-identical to
baseline (`a3a5f938`), 12/12 model-free CI checks.

**O11 (unblocked, same branch):** det residency is per-backend-kind — a
~29 ms device-NAME probe (no backend init) defaults the det graph to GPU
only when a CUDA device is present (18x measured: 596-614 ms vs 11.0 s
medium det, conv-ab v1+v2); Metal keeps the CPU default (9x slower there).
`CRISPEMBED_PPOCRV6_DET_GPU=0|1` overrides; `FORCE_CPU`/`DET_GPU_LOAD`
retain their meanings. M1: default still CPU, page output byte-identical;
`=1` runs the det graph on MTL0, output STILL byte-identical
(backend-portable graph). **CUDA auto-engagement proven (kernel v2, P100):**
page detect 9516 ms (v1, CPU det) → **595 ms (16x)**, strip 2315 → 385 ms,
boxes unchanged (38/12), decoded text still byte-equal to the scalar
reference in every arm; page total 12.7 → 3.8 s. Both rec-fix proofs PASS
identically with O11 active.

## OCR runtime residency survey — which engine computes where, and why (2026-08-05)

Code-verified sweep at `9f731fb5` of every OCR-lane engine's backend selection
and `ggml_backend_sched` composition. **The backend/residency column below was
read out of the source, not carried from the audit tables further down this
file** — those are stale in both directions (see "Corrections" at the end of
this section). Timing figures are cited from their own dated sections.

### The distinction that matters: loading backend != computing backend

Nearly every engine calls `crispasr_init_gpu_backend()`
(`src/core/gpu_backend_pref.h`) with a `*_FORCE_CPU` escape, so grepping for
that call tells you almost nothing about where the math runs. Three patterns
exist:

1. **GPU sched** — `ggml_backend_sched_new({gpu, cpu_fallback}, …, 2, …)`.
   Real GPU compute; the CPU entry is only the ggml-mandated last-backend
   fallback.
2. **GPU load, CPU compute** — weights pulled through a GPU backend, then a
   *separate* `enc_sched` built over a lone `ggml_backend_cpu_init()`. The GPU
   handle is frequently freed immediately after load. Reading the load site
   alone misreads these as GPU engines.
3. **CPU everywhere** — deliberate, because Metal lost the measured A/B, or
   because the engine has no ggml graph at all.

### Detector + recognizer lanes (the document baseline)

| Engine | Compute default | Why | Optimizations present |
|---|---|---|---|
| DBNet `ocr_detect` | **CPU** (GPU only under `OCR_DETECT_USE_GPU=1`) | Metal `conv_2d`/`conv_transpose_2d` measured slower than the SIMD CPU path at these resolutions; recorded in `gpu_backend_pref.h` | ggml graph (ResNet+FPN), persistent `gallocr`, scanline box scoring, convex hull + rotating calipers, degenerate-component fallback |
| TrOCR `math_ocr` (rec half of `dbnet_trocr`) | **GPU sched** | Transformer, matmul-bound | **Persistent single decode graph (~4x)** — one of only three engines that reuse a cgraph; beam search; dequant cache; embeddings pre-cached before the decode loop |
| PP-OCRv6 det | **CPU** (`CRISPEMBED_PPOCRV6_DET_GPU_LOAD=1` for GPU) | Same conv verdict as DBNet | ggml graph is the default (`…_DET_SCALAR=1` restores scalar). Medium tier 6.9 s -> 1.0 s and 41.4 s -> 8.7 s vs the scalar detector |
| PP-OCRv6 rec | **GPU sched** (shared backend) | matmul/CTC-bound | **Shape-keyed graph cache** (rebuild only on width/batch change) + **batch-fused multi-crop graph** (`CRISPEMBED_PPOCRV6_BATCH_GRAPH`, on by default; `…_BATCH_GRAPH_CPU_ONLY` restores the old CPU-only restriction) |
| EasyOCR CRAFT + CRNN | **GPU sched** both | — | **Graph built once in `_init` and reused** (`ggml_gallocr_alloc_graph` at init) — the static input shape makes this free |
| Surya det | **GPU sched** | — | Hybrid *by design*: stages 0-2 ggml graph, stage-3 LiteMLA CPU-scalar (runs at 38x38, cheap); BN pre-folded into conv; `nth_element` thresholds |
| PARSeq | **GPU sched** | — | 12-layer ViT graph with flash-attn, dequant cache, cross-attention K/V precompute |
| Tesseract-LSTM | **CPU only** — zero `ggml_build_forward_expand` in the file | Hand-written LSTM, no graph. `CRISPEMBED_TESSERACT_GPU_LOAD=1` only pulls weights and then frees the backend; T18 measured Metal init at ~85% of a one-shot CLI | All weights dequantized at load (zero runtime dequant), SIMD `core_cpu::dot_product` gates, gated int8 recurrent-kernel cache, ~30 opt-in gates (recode/DAWG/pageseg). Parallelism lives in the orchestrator: `CRISPEMBED_TESSERACT_WORKERS` 1 -> 690 ms, 4 -> 300 ms, 8 -> 292 ms |
| `layout_detect` (RT-DETR) | **GPU sched** | — | Backbone+FPN+AIFI in one graph with flash-attn, persistent gallocr, `partial_sort` top-K |

### VLM OCR engines

| Engine | Compute | KV cache | Notes |
|---|---|---|---|
| internvl2, glm, got | GPU sched | F16 ggml, zero-copy | flash-attn; internvl2 caches the *vision* graph (`vis_graph_cached`) |
| qwen2vl / qwen3vl / olmocr | GPU sched | F16 device-resident | fused QKV, precomputed 2D RoPE; decode graph **rebuilt per step**; manual Q@K+softmax+V, no flash |
| deepseek_ocr2 (MoE) | GPU sched | **F32** default; `DS2_KV_F16=1` opt-in (memory win, not quality-neutral on CPU — see the G6 row) | 12 per-layer graphs per token; `DS2_FAST_DECODE=1` persistent graph **measured no win** (build+alloc was 1-6% of decode) and stays opt-in. `DS_LLM_FLASH` opt-in, slower on CPU |
| unlimited_ocr (SAM+CLIP+MoE) | GPU sched | — | ~40 `UOCR_*` gates. `UOCR_PD=1` persistent-decode path **segfaults at gen=2** (pre-existing, opt-in, default unaffected, unowned) |
| smoldocling | **split**: SigLIP vision on GPU, connector + LLM + KV + LM-head on CPU | F16 | G1/F4: vision 2.9-4.6x, totals 2.1-2.25x |
| granite_vision | **split**, same shape | F16 | — |
| **lightonocr** | **CPU only** — `ggml_backend_cpu_init()` hardcoded, no env escape | F16 persistent | Has flash-attn and a monolithic vision graph, all of it on CPU. 31.6 s cold on M1 |
| **pix2struct** | **CPU only** | present | ggml encoder graph on a CPU-only `enc_sched` |

### Math / formula / music OCR

| Engine | Compute | Note |
|---|---|---|
| math_ocr, ppformulanet_l, smt_ocr, transcoda, tromr | GPU sched | ppformulanet_l has batched windows + precomputed RPE, but its 8-layer D=512 decoder is still scalar |
| **bttr, hmer, posformer, mixtex, flova, ppformulanet** | **CPU** | Pattern 2's worst case: the encoders *were* ported to ggml graphs, but `enc_sched` is built over a single `ggml_backend_cpu_init()`. The "prefer GPU backend" comments above those load sites are stale — the code below them calls `ggml_backend_cpu_init()`. mixtex's Swin window attention is additionally still scalar |

### SR / denoise (feeds the OCR chains)

The family computes on a CPU-only `enc_sched`. `dat/hat/swinir` use `init_best`
**only to load**, then copy dequantized weights into a CPU-resident context;
`esrgan/safmn/restormer/instructir` skip even that copy. This is already
recorded as reprioritized-down: there is no GPU sibling to match, so SR-on-GPU
is unsolved research (Metal `ggml_conv_2d` + a GPU-resident weight/graph path),
not a residency toggle. `nafnet`, `safmn` and `pplcnet_orientation` do build
two-backend scheds and will use the GPU.

### Corrections to the audit tables below

- `bttr`/`posformer`/`hmer`/`flova`/`mixtex`/`ppformulanet` are listed in the
  2026-07-11 re-verification as "DenseNet/HGNetv2 -> ggml graphs (default)".
  True, and incomplete: those graphs run on a **CPU-only sched**, so the port
  bought SIMD, not GPU dispatch.
- `lightonocr` appears in the VLM maturity table with "GPU: Yes". It is
  **CPU-only** at HEAD (`lightonocr.cpp:239`), and unlike its siblings has no
  `*_FORCE_CPU`-style gate, so it cannot even be A/B'd without a code change.
- The P3 "`--gpu-backend` ignored (`crispembed.cpp:81` calls `init_best()`
  directly)" gap is **closed** — `crispembed.cpp:101` routes through
  `crispasr_init_gpu_backend()`.
- "0 runtimes reuse the built cgraph" is no longer literally true: math_ocr
  (persistent decode graph), easyocr (static-shape init-time graph) and
  ppocrv6 rec (shape-keyed cache) all do. The claim holds for the VLM decode
  step.

### Where more optimization would pay, ranked by strength of evidence

1. **Tesseract recognizer batching + weight/graph reuse.** The only gap with
   hard numbers on both ends: recognition is 260-354 ms of a ~310 ms stage on
   `scan_strip`, and **38.34 s of 38.69 s** on the German Fraktur page against
   official Tesseract's 9.34 s — an explicit speed *and* quality blocker.
   Detector and crop are 3-4 ms and 102/250 ms. `…_REUSE_SCRATCH` exists but
   its variance (279 vs 282 ms in one pair, 329-338 vs ~300 in others) is too
   wide to claim a win; it needs a warm/paired protocol before anything else.
2. **`layout_detect` deformable cross-attention** — still a 6-nested-loop CPU
   bilinear grid-sample, instrumented as the dominant Phase-2 decoder cost
   (`_deform_ms`, `layout_detect.cpp:1430`). Last surviving June P0.
3. **The CPU-sched formula encoders** (bttr, hmer, posformer, mixtex, flova,
   ppformulanet, pix2struct) — the expensive half of the port is done; they are
   one `sched_new` argument from GPU dispatch. Best work-to-payoff ratio here,
   but the DBNet/PP-OCRv6-det verdict warns that conv-heavy graphs can lose on
   Metal, so each needs its own A/B.
4. **lightonocr's hardcoded CPU backend** — a flash-attn, monolithic-graph
   engine spending 31.6 s cold on CPU with no gate to A/B it.
5. **Decode-step graph caching — but measure first.** Still the nominal #1
   unrealized lever, yet the one time it was built (deepseek T14) it won
   nothing because build+alloc was 1-6% of decode. qwen2vl/granite/smoldocling
   are the remaining candidates; profile the overhead fraction before porting.
   Also blocked on WebGPU (traps `unreachable`), so it needs per-backend
   gating.
6. **`conv2d_cpu` per-patch gather -> true im2col+GEMM, and multithread it.**
   `core/cpu_ops.h:577`, patch buffer at `:609` — one patch at a time into a
   `thread_local` buffer, with a SIMD dot per output channel. This is
   the shared floor under every CPU-resident conv engine — the whole SR family,
   DBNet, PP-OCRv6 det, the DenseNet encoders. Single highest-leverage core
   change.
7. **`scunet_denoise`** — the only SR engine with no `DequantCache` (18 other
   `.cpp` files have one; `grep DequantCache src/scunet_denoise.cpp` is empty).
   Its Swin blocks are still scalar, though no longer serial: WMSA is now
   window-parallel across `n_threads` (`scunet_denoise.cpp:37,269,538`), which
   the stale audit row below predates.
8. **ggml-metal ICB (indirect command buffer) replay** — Metal decode is
   per-op-dispatch bound; CUDA already has graph capture. Highest ceiling,
   highest cost, upstream-shaped work.

## PP-OCR rec Metal batch profile: im2col was 70% of the graph — flat-dispatch kernel 2.3x recognize, 1.6x layout_detect, byte-identical (Apple M1, 2026-08-06)

Fable-task 2 of the OCR-optimization handover. Fixture: `scan_page_pd.png`
606x1000 → 38 boxes, medium det + medium rec f16, Metal, `-t 4`, branch
`perf/ppocr-rec-profile`. New permanent instrumentation this session: the
`[ppocrv6-graph-bench]` line now splits `graph_ms` / `stage_ms` (input
staging) / `alloc_ms` / `readback_ms` / `readback_mb`, and
`CRISPEMBED_PPOCRV6_GRAPH_STOP` gained `stem|stage1|stage2|stage3` stops
beside the existing `backbone|decoder` (profiling-only; decode is garbage on
stop arms).

**Every O13b follow-up candidate was falsified by measurement:**

- **Readback is ~1%**, not a lever: the 60-69 MB logits of a batch-8 width
  group read back in 25-30 ms of a 2.6-3.1 s graph. On-device top-k/argmax
  is pointless on M1 (unified memory).
- **The 18,710-class head is ~1-2%**: `GRAPH_STOP=decoder` (everything but
  the head linear) ≈ the full graph within noise (2574/2765/1526 vs
  2624/2814/1540 ms). "The CTC head dominates" was an inference from the
  output shape, not a measurement.
- **Batch-size tuning wins nothing**: a single width-960 crop's prefix graph
  is ~334 ms; the batch-8 group is ~3104 ms — perfectly linear, no batching
  economy to tune.
- **`CRISPEMBED_PPOCRV6_CONV_DIRECT=1`** (native Metal `ggml_conv_2d_direct`,
  previously unmeasured): recognize 12.5-16 s → **85-88 s, a 6-7x
  REGRESSION**, 3/3 interleaved pairs, output byte-identical. Stays gated.

**Stage attribution** (stop-arm deltas, width-896 batch-8 group): stem ~97 ms,
stage1 ~90, **stage2 ~625, stage3 ~1530, stage4 ~550**, SVTR decoder + head ~0
within noise — the PPLCNetV4 backbone convs own ~95%.

**Per-op attribution** (fork per-op profiler `CRISPASR_METAL_PROFILE=2`,
serialized, batch-8 width-896 graph, 737 nodes): **IM2COL 70-71%**
(1.8-2.0 s, 62 nodes, ~30 ms avg), MUL_MAT 17.5%, CONT 8%. The heavy nodes
are the `ggml_conv_2d_dw` lowerings (IC==1, N=C*batch=4096): the standard
Metal im2col kernel loops each thread N/ntg0 times with per-plane strides on
both src and dst — ~0.4 GB/s on a ~50 MB F16 materialization. The 1x1 convs'
im2cols (8-thread threadgroups) were individually cheap.

**Fix (ggml fork `89a2039d`, branch `sync/upstream-v0.17`):**
`kernel_im2col_flat` — one thread per dst element from a
`(ceil(OW*CHW/256), OH, N)` grid; contiguous dst writes, 2D-local dw reads,
32-bit row-local index math only. Two failed cuts recorded honestly: a fully
flat int64-divmod index was SLOWER than legacy (int64 division is emulated on
Apple GPUs and cost more than the copy); extending naively without the grid
change regressed 25%. Selection predicate (`N*KH*KW < 128 || IC == 1`) is
shared between pipeline getter and encoder; **`CRISPASR_METAL_IM2COL_FLAT=0`
restores the legacy kernel** (bisection lever). This re-derives the pre-v0.17
`CRISPASR_METAL_IM2COL_OCC` variant that the sync dropped, as its drop note
prescribed.

**Verdict (interleaved same-binary pairs, 3x, all outputs byte-identical):**

| arm | recognize (3 pairs) | page total |
|---|---|---|
| legacy | 14022 / 13431 / 13685 ms | 16.3-16.8 s |
| flat | **5843 / 5994 / 6201 ms (2.3x)** | **8.6-9.3 s (1.8x)** |

Fused batch-8 width-group graphs: 2.6-3.1 s → 0.7-1.2 s (~2.6x). Side win —
**layout_detect** (RT-DETR, N=1 convs also hit the tiny-threadgroup class):
1556/1624 ms → **951/991 ms (1.6x)**, regions byte-identical, which revises
O1's "Phase 1 is steady-state Metal compute" wall downward. Quality gates:
18-fixture ppocr-lane sweep (fox, scan_page, scan_strip + 15 CC0) byte-identical
flat-vs-legacy, 13/13 model-free CI checks, `test-backend-smoke` correct=1.
Timing caveat: box shared with parallel sessions (load 4-6 during pairs);
interleaving carries the verdict, and the effect (2.3x) dwarfs the noise.
Open on other backends: the flat predicate is Metal-only; CUDA/Vulkan im2col
untouched. The `crispstrobe-ops` branch (old v0.10 lineage, recently active)
does NOT carry this kernel — port it there if that lineage ships Metal.

## Kaggle conv A/B (O8+O9): the im2col interchange WINS on x86, PP-OCR det flips to GPU on CUDA (18x), LAYOUT_CONV_F16 stays gated (P100 + Xeon, 2026-08-06)

**v2 addendum (same kernel, second P100 run — v1 verdicts REPLICATE):** o8
gemm4 17.5-20.4 s across both runs, det-CUDA 550-614 ms vs det-CPU
9.5-11.0 s, f16-layout region drift again. Two v2-specific findings:

- **dbnet CPU-vs-CUDA arm: INCONCLUSIVE as designed.** Whole-pipeline wall
  (114.3 s CPU-det vs 111.7 s CUDA-det) is dominated by the TrOCR
  recognition of 38 regions, so the det fraction is invisible — and the two
  arms' decoded TEXT DIFFERS, meaning the det backend changes boxes or the
  probability map. A v3 needs a det-only dbnet harness (bench print + box
  compare), not a wall clock. No dbnet-CUDA claim is made.
- **CUDA-rec 0-results diagnosis capture**: with
  `CRISPEMBED_PPOCRV6_GRAPH_DEBUG=1` on CUDA0, the fused rec graph's tap
  activations are numerically sane through `stage4`, the 18,710-wide logits
  graph builds and computes — yet results=0 (rc=0, boxes=38/12). The fault
  is therefore DOWNSTREAM of graph compute: the logits readback layout or
  the CTC decode consuming it (a scrambled readback argmaxes onto the blank
  class and CTC-collapses every crop to empty, which reproduces the exact
  symptom). This is the starting point for the Fable-queue CUDA-rec item;
  the full stderr is archived in the kernel output.

Kernel `${KAGGLE_ACCOUNT}/crispembed-conv-ab` v1 (Tesla P100-PCIE-16GB sm_60, Intel Xeon
2.00 GHz), full log `convab.log` in the kernel output; every arm's stdout was
captured and cross-compared per the proof-of-work rule.

**O8 — R6 conv2d arms on x86** (PP-OCRv6 medium SCALAR detector,
`scan_page_pd`, detector-only, 3 interleaved rounds, 38 regions in every arm;
bitwise unit gate 180/180 with the GEMM gate on AND off — byte-equality holds
on AVX2 lanes):

| arm | round times (ms) | vs legacy |
|---|---|--:|
| legacy | 35934 / 37226 / 34689 | — |
| gemm nt=1 | 30820 / 31508 / 31489 | **~0.87x (13% win)** |
| gemm nt=4 | 20438 / 20352 / 20336 | **0.57x (1.76x)** |

**The M1 verdict was L2-size-dependent, exactly as hypothesized**: on M1's
12 MB shared L2 the interchange alone lost 4-7%; on this small-private-L2
Xeon it wins ~13% before threading. Disposition unchanged for now (gate
stays opt-in) — but a per-arch default (interchange on x86, legacy on
Apple-Silicon) is now evidence-backed if an engine wants it.

**O9a — PP-OCRv6 det residency on CUDA**: the "CPU by measurement" default is
a **Metal-only verdict — it FLIPS on CUDA**:

| arm | det graph_ms | boxes |
|---|--:|--:|
| det CPU graph (Xeon) | 11008 | 38 |
| det CUDA graph (`CRISPEMBED_PPOCRV6_DET_GPU_LOAD=1`) | **596-614** | 38 |

18x, identical box count. This is the first hard datapoint for the
per-backend-kind residency defaults (O11): a CUDA/A1000 build should default
PP-OCR det to the GPU graph while M1 keeps CPU.

**O9b — new bug found: PP-OCR REC on CUDA emits 0 results** in BOTH arms
(boxes=38, recognize runs 3.6-3.7 s, stdout ~19 bytes — the "decoded text
identical" check between arms is therefore VACUOUS, and the det verdict above
rests on box counts + det-bench, not text). Unowned; smells like the known
CUDA contiguity/get_rows class — needs the cuda-diag treatment before any
CUDA rec default exists.

**O9c — `LAYOUT_CONV_F16` on P100**: no speed change (warm Phase 1 66.6 ms
f32 vs 65.9 ms f16 — sm_60 has no tensor cores) and a quality drift (20 -> 19
regions, first-line diff). Stays gated off everywhere measured so far; the
tensor-core question needs a T4 assignment (Kaggle randomizes) — v2. Also
notable: layout Phase 1 on CUDA is **60-110 ms vs M1 Metal's ~1.4 s** — the
M1 cost is Metal-specific, not inherent to the graph.

v2 TODO for the kernel: add the DBNet CUDA arm (the Fraktur-lane detect cost)
and retry until a T4 assignment for the f16 tensor-core arm.

## Tesseract Fraktur page re-measured (O4/R1): recognition is 0.4 s not 38.3 s, official is 1.8 s not 9.3 s, and detection owns the gap (Apple M1, 2026-08-06)

Measure-first pass on the R1 backlog item — the "highest evidence" item's
evidence was two-generations stale. Same fixture
(`german_official_print.jpg` 1920x2518), same comparator
(`tools/benchmark_tesseract_page.py`, `test-ocr-orchestrator`, workers 4,
`frk` q8-seeded), 3 repeats, all reported:

| | old record (2026-08-02) | current main |
|---|--:|--:|
| native recognize | 38,338 ms | **382-423 ms** |
| native detect (dbnet, short-side 736) | 102 ms | 3,804-3,822 ms |
| native stage total | 38,690 ms | 4,314-4,368 ms |
| official tesseract 5.5.2 (end-to-end) | 9,340 ms | 1,803-1,833 ms |
| CER vs official text | 0.5279 | **0.2351** (stable across repeats) |

Attribution, verified by disable-arm: the **int8 recurrent-weight cache**
(`379434b1` + `e49d390d`, landed 2026-08-01/02, **default-ON** — the survey's
"gated int8 recurrent-kernel cache" wording was wrong, the env is the opt-out
`CRISPEMBED_TESSERACT_DISABLE_INT_CACHE=1`) gives recognize 4,346 ms -> 581 ms
(7.5x) on its own; the Metal-init load skip (`25ceb9db`, 5.9 s -> 0.47 s per
recognizer load — the old "recognize" span also swallowed worker loads) and
LSTM scratch reuse (`31f71239`) cover the rest of the 38 s. Detector artifact
is not a factor (q8 vs f16 dbnet both ~3.85 s).

**The Fraktur-lane frontier now** (same runs):

| route | stage | detect | recognize | CER |
|---|--:|--:|--:|--:|
| dbnet + int8 rec | 4.31-4.37 s | 3.80-3.82 s | 0.38-0.42 s | **0.2351** |
| classical pageseg + int8 rec | **1.15-1.24 s** | 0.04 s | 1.07-1.16 s | 0.4123 |
| official 5.5.2 | 1.80-1.83 s | — | — | (reference) |

Neither native route dominates: the pageseg route is FASTER THAN OFFICIAL but
loses ~0.18 CER; the dbnet route wins quality but pays 3.8 s of CPU conv
graph (consistent with dbnet's documented ~10 s/1472x736 CPU cost; Metal
measured 139 s — no help there; CUDA untested, and dbnet is NOT yet in the
conv-ab kernel's O9 phase — add in v2). The H9 column-count router already
arbitrates the two routes. Remaining items: dbnet-on-CUDA, pageseg quality
(the existing crop-geometry/decoder-semantics lane). **Recognizer per-line
batching — R1's prescribed fix — is dead: ~0.4 s total at stake.**

## VLM decode-graph overhead (O5): R5 closed — 2.2% qwen2vl, 9.2% granite, and smoldocling never had a graph (Apple M1, 2026-08-06)

The R5 backlog item's own rule was "profile build+alloc as a fraction of
decode; single-digit percent closes the item." Branch
`perf/o5-decode-overhead`, `scan_strip.png`, `-t 4`:

| engine | decode | build+alloc | fraction | steps | source |
|---|--:|--:|--:|--:|---|
| qwen2.5-vl-3b q4_k | 20708 ms | 446 ms | **2.2%** | 125 | existing `QWEN_DBG=1` per-step build/upload/compute/read timers (measured under heavy interactive load — CPU-side build share is inflated if anything; correct OCR text) |
| granite-vision-2b q4_k | 11660 ms (64.8 ms/tok) | 1075 ms | **9.2%** | 180 | NEW permanent split on the `[granite_ocr-bench] decode:` line |
| smoldocling q8_0 | — | — | **0 by construction** | — | `sd_llm_decode_step` is a hand-written CPU loop (`core_cpu` + `sd_linear`) with a host `std::vector` KV cache — there is no decode graph to cache |

Verdict: **no persistent-decode-graph port is justified for any of the three**
— the deepseek T14 result (built it, won nothing, 1-6% overhead) generalizes.
granite's 9.2% is the borderline case: a port would buy at most ~1 s of a
21.7 s end-to-end run; the number is on its bench line for whoever revisits.

Survey corrections bagged along the way: smoldocling's KV is HOST memory (not
"F16 device-resident"), and granite's DEFAULT decode is the per-step ggml
graph (`gv_run_llm_body` T=1, Metal-resident F16 KV) with the scalar loop as
fallback — the R5 text had both backwards in parts.

## PP-OCRv6 medium-tier page profile (O13b): recognize is 71-74%, det ignored -t, and the CPU-only story is 4-6x off (Apple M1, 2026-08-06)

Measure-first profile on the production surface
(`crispembed -m rec --ocr page --ocr-engine ppocrv6 --ocr-det det`), medium
det + medium rec f16, `scan_page_pd.png` 606x1000 → 38 boxes, Metal build,
branch `perf/ppocr-profile`. Text output identical across every arm below.

Stage split (`CRISPEMBED_PPOCRV6_BENCH=1`), `-t 4`, three runs:

| stage | ms |
|---|--:|
| detect (CPU ggml graph) | 5992-6502 |
| crop | 2.7-3.4 |
| orientation | 1.2-1.4 |
| recognize (Metal fused batch graphs) | 16720-19131 |
| model loads (separate line) | ~1232 |

**Recognize is 71-74% of the page.** Per-graph attribution
(`CRISPEMBED_PPOCRV6_GRAPH_BENCH=1`): the fused width-group graphs cost
2-4 s each on MTL0 (e.g. 3931 ms for an `18710x120` logits output) — the
18,710-class CTC head dominates the output side. This, not anything on the
R1-R8 list, is the #1 PP-OCR lever; next step is a per-batch Metal profile
(conv vs SVTR decoder vs head vs readback).

**Detector bug found and fixed: `ppocrv6_det::init(const char*, int)`
declared its thread parameter anonymously and never applied it** — every
caller's `-t` silently ran at ggml's default. With the fix, `-t` is honored:
graph_ms 9.1-9.3 s at a TRUE `-t 1` vs 6.0-6.4 s at `-t 4` vs 6.4-7.9 s at
`-t 8` — saturating at 4 threads (memory-bound). OCR text byte-identical
across t=1 / t=4 / pre-fix binaries (threading partitions rows; no element's
reduction order changes).

**Rec backend truth** (same fixture, `-t 4`): Metal graph **17-19 s**;
CPU scalar (`CRISPEMBED_PPOCRV6_FORCE_CPU=1`) **107.5 s**; CPU graph
(`FORCE_CPU=1 BATCH_GRAPH=1` — FORCE_CPU alone deliberately means the scalar
reference) **69.4 s** (measured under load; det in that run inflated to
18 s, so treat 69 s as an upper bound). The one-shot Metal default is right
on this box. The portability finding: **a GPU-less platform runs medium-tier
rec 4-6x slower than Metal** — the concrete PP-OCR stake in the R6-x86 /
CUDA lane, and a reason to consider promoting the CPU-graph combo where no
GPU exists.

**Diagnostic fix:** the orchestrator's `[ppocrv6-width-bench]` line printed
PRE-bucket width estimates — "27 unique widths" on a page whose real graph
shapes number 8 (the recognizer buckets to 64 by default). It now mirrors
the bucketing; the old line materially misled this very profile.

Unowned follow-ups: `CRISPEMBED_PPOCRV6_ONESHOT_CPU_MAX_REGIONS` observed
not taking effect in-process (the backend stayed MTL0 at 999); pre-existing
`test-ppocrv6-det-diff` FAIL vs `PP-OCRv6_medium_det-fox-ref-final.gguf`
(prob-map cos 0.25, empty intermediate taps, byte-identical with and without
the threads fix — stale-ref suspicion).

## layout_detect Phase 1 (O1): steady-state Metal compute, no warmup story; F16 conv path measured SLOWER on M1 and stays gated (2026-08-05)

Follow-up to the Phase-2 fix below, branch `perf/layout-phase1`,
`layout-heron-f32.gguf` / `scan_page_pd.png`, Metal build.

- **Warm == cold.** With the new `CRISPEMBED_LAYOUT_REPEAT=N` CLI diagnostic,
  three back-to-back detects in one process timed 1603.7 / 1404.1 / 1524.1 ms
  of Phase 1 — no meaningful pipeline-warmup component. The new bench-line
  split shows graph compute is all of it (feat readback+misc: 5-8 ms).
- **The ~1.4 s is the post-9.8x state**: the in-code metal-prof note records
  direct convs at 11.4 s and the im2col+GEMM rewrite at ~1.2 s; the graph is
  ~99.6% GPU-execute. For a ~100-GFLOP-class detector this is a few percent
  of M1 f32 peak — the inefficiency is per-op (im2col traffic, f32 GEMM), not
  graph-structural.
- **`LAYOUT_CONV_F16=1` (new, opt-in, default OFF) LOSES on M1 Metal:**
  Phase 1 2241/2181 ms vs 1661/1408 ms F32 in the same interleaved session.
  The path composes F32-activation `ggml_im2col` with an F16 destination +
  F16xF16 `mul_mat` (the fork's `ggml_conv_2d` forces F32 im2col for F32
  activations, and Metal's im2col kernel rejects an F16 *source* — the naive
  cast-both-inputs version aborts with `unsupported op 'IM2COL'`). Quality is
  not the problem: same 20 regions, same order, scores within ±0.002, boxes
  within ±0.1 px. Kept gated per the plausible-path rule — on F16-tensor-core
  backends (CUDA/A1000) this is the first one-env A/B to run.
- **O2a rider:** the Phase-2 self-attn block re-read and re-transposed
  ~0.85 MB x 6 layers of immutable weights every call; now cached per layer.
  Regions byte-identical (verified pre- and post-format). The saving is below
  the loaded dev box's noise floor and is recorded as removed work, not a ms
  claim. Next Phase-2 candidate: value projection on GPU (est. 101 -> ~30 ms
  at `-t 4`), open as O2b.

## scunet_denoise R7 closed by measurement: weight dequant copies are ~0.1% of a tile pass — no DequantCache (Apple M1, 2026-08-05)

The R7 backlog item ("only SR engine without a DequantCache") argued from
presence, not cost. A permanent atomic accumulator in `to_f32` (printed on the
`CRISPEMBED_SCUNET_BENCH` total line, branch `perf/r7-scunet`) measured, on
`scunet-color-f32.gguf` / `scan_strip.png` 520x260 at `-t 4`: **all weight
`to_f32` copies sum to ~4-5 ms of a ~4.3 s tile pass** (14.1 ms cumulative
over three tile passes totalling ~12.7 s). For an f16 artifact (fp16→fp32
conversion of ~18 MB of weights per tile) the bound is a few times that —
still ~1%. No cache added; denoised PPM output byte-identical with the
instrumentation in place. scunet's actual cost is the Swin/conv compute
(~27 s for this small image), which belongs to the deprioritized SR-on-GPU
research item, not to caching.

## layout_detect Phase 2: the R2 "deform loop dominates" claim was stale — the level input projection was 64%, fixed 2.66x, byte-identical (Apple M1, 2026-08-05)

Measure-first pass on the R2 backlog item (branch `perf/r2-deform`,
`layout-heron-f32.gguf`, `scan_page_pd.png` 606x1000, Metal build, `-t 4`).
New per-stage timers are permanent behind `CRISPEMBED_LAYOUT_DETECT_BENCH`:

| Phase-2 stage | before (ms) | after (ms) |
|---|--:|--:|
| level input projection | **548.8** | 28.5-37.0 |
| value projection | 110.5 | 100.7-115.9 |
| enc-bbox-head | 37.6 | 37.2-38.0 |
| self-attn ggml block | 70.4 | 44.2-49.4 |
| ffn ggml block | 13.1 | 12.8-14.7 |
| deformable-sample loop | 16.1 | 14.7-18.3 |
| **Phase 2 total** | **846-856** | **311-337 (median 318)** |

The deformable-sample loop — the R2 backlog's named target, "instrumented as
the dominant Phase-2 decoder cost" — is **~2% of Phase 2 on current main**;
that claim predates `2a43e4f4` (2026-07-11), which threaded the decoder
cpu_linears and dethroned it. The survey carried it forward unverified.

The actual hotspot was the decoder **level input projection** (1x1 conv over
8400 tokens, `layout_detect.cpp` `input_proj`): a scalar `(n, o, i)` nest
whose inner reduction strode `feat_col` by N_lv, single-threaded — 549 ms.
Rewritten in the `2a43e4f4` AXPY form (contiguous inner axis, identical
per-element accumulation order over `i`, threaded over disjoint output rows;
`cpu_linear` itself could not serve because its square-weight heuristic picks
the MatMul convention and this weight is ONNX Conv `(out, in)`). Ungated, per
the `2a43e4f4` precedent, because the arithmetic is order-identical:
**CLI region output byte-identical to baseline at `-t 1` and `-t 4`**,
re-verified after the clang-format rebuild. Contiguity alone (before
threading) is 549 -> 77.6 ms at `-t 1` (7.1x).

Whole layout call: 2332 -> 1686-1817 ms. **Phase 1 (Metal backbone+encoder,
~1.4 s, thread-count-invariant) is now ~80% of the call** — the next lever is
GPU-graph-side (profile warmup vs steady-state and sched composition first),
not another scalar island. After it, Phase 2's remaining items are the
value projection (~101 ms) and the self-attn block's per-call weight
re-dequant/re-transpose/re-upload.

## R6 conv2d_cpu im2col-tile A/B: threading is the win (2.04x wall at nt=4), the interchange alone is not — on M1 (2026-08-05)

`core_cpu::conv2d_im2col_cpu` (branch `perf/conv2d-gemm`) gathers a tile of
output positions into an L2-sized column buffer and runs the output-channel
loop OUTSIDE the position loop, so each weight row is read once per tile
instead of once per output pixel; a fork-join pool threads over tiles. Every
output element is still `bias + dot_product(patch, w_row, K)` on a patch
gathered in the same order, so the result is **bitwise identical to the
generic path at any thread count** — enforced by an exact-equality unit guard
(`test_conv2d_im2col_equivalence`, 9 shapes covering tile tails, the
16-position tile floor, groups, boundary gathers, nt=1 and nt=4). Gates:
`CRISPEMBED_CONV2D_GEMM=1` (+ `CRISPEMBED_CONV2D_THREADS=N`, default 1),
default OFF.

**Protocol.** PP-OCRv6 medium detector, scalar path
(`CRISPEMBED_PPOCRV6_DET_SCALAR=1`, the canonical `conv2d_cpu` workload),
`scan_page_pd.png` 606x1000, detector-only (`PPOCRV6_DIRECT_MAX_REGIONS=0`),
same binary, arms selected by env gate, interleaved pairs, one process per
run, M1 16 GB with an interactive user (1-min loadavg 6.7-9.8). All 5 nt=4
pairs and the smoke pair reported, nothing trimmed. All arms returned
detector_regions=38.

| pair | legacy elapsed_ms | gemm nt=4 elapsed_ms | ratio |
|---|--:|--:|--:|
| 1 | 31871 | 15643 | 0.491 |
| 2 | 48401 (load spike) | 15307 | 0.316 |
| 3 | 31910 | 15598 | 0.489 |
| 4 | 31730 | 15530 | 0.489 |
| 5 | 31581 | 15567 | 0.493 |

Median ratio **0.489 = 2.04x wall**, nt=4 arm spread 2% (15307-15643 ms)
while the legacy arm ate the load spike. Total user CPU rises 31.6 -> ~45.2 s
(E-core spillover + interchange overhead), so this is a latency win, not an
energy win.

**nt=1 is a small REGRESSION on this box**: +6.6% user CPU in the smoke pair
(31.74 -> 33.84 s) and +4.4% in a back-to-back pair under heavy load (19.37
-> 20.22 s). Reading: the M1's 12 MB shared L2 already holds these weight
matrices, so the legacy path's per-pixel weight re-streaming was largely
cache-served and the column buffer's write+read traffic is pure overhead.
Caveat observed while measuring: absolute user CPU for the IDENTICAL legacy
arm swung 19.4 vs 31.6 s between quiet-ish and loaded batches (macOS
QoS/core-type placement), so only within-pair ratios are quoted.

**Verdict: opt-in, default unchanged** (per the standing A/B rule). The win
to bank now is threading for engines that want it; the interchange hypothesis
still needs the small-L2 x86 arm — **TODO: Kaggle AVX2 A/B of the same three
arms** (also the relevant CPU baseline for any CUDA-box residency decision).
A register-blocked GEMM micro-kernel (changes accumulation order, forfeits
byte-equality) stays open until this path's x86 verdict is in.

Rider (R4, same branch): `lightonocr` gained the missing backend gate —
`CRISPEMBED_LIGHTONOCR_GPU=1` (got_ocr sched pattern, CPU fallback,
`set_n_threads` guarded), `CRISPEMBED_LIGHTONOCR_FORCE_CPU=1` override.
Default arm verified 0 Metal markers + byte-identical output to the
pre-change binary; Metal arm proven live (`ggml_metal` init in stderr) with
**decoded text identical to CPU** on `scan_strip.png` q4_k. First probe:
Metal 7.2 s wall / 1.4 s user vs CPU(-t 4) 5.4 s wall / 20.4 s user — no
wall win on this small fixture, CPU stays the default; the question is now
askable per backend/fixture without a code change.

## Embedder one-shot CLI init: 4.8x, and it was a 683 MB shader-cache file (Apple M1 Metal, 2026-08-05)

A one-shot `crispembed -m model.gguf --json "text"` paid ~0.9 s of fixed init
before doing ~6-20 ms of work, which is why ONNX Runtime "felt faster" despite
CrispEmbed being ~1.4x ahead warm-vs-warm. T18 profiled it
(`CRISPEMBED_INIT_BENCH=1`) instead of guessing: 683 of the 820 ms of internal
init was ggml-metal opening its persistent `MTLBinaryArchive` pipeline cache at
`~/Library/Caches/ggml-metal/Apple_M1.archive`, which had grown to 683 MB
(~1 ms/MB to open). The archive is append-only across every engine and binary on
the machine, it measurably bought nothing (first encode 20.3 ms with it, 17.4 ms
without), and a one-shot CLI can never write an entry back to it — it is
serialised from a static destructor and these binaries leave via `_exit()`.
CrispEmbed now skips an archive above a 64 MB cap
(`CRISPEMBED_METAL_PIPELINE_CACHE_MAX_MB=0` restores the old behaviour).

**Protocol.** Interleaved alternating arms, one process per run, medians over
7 pairs (one-shot) / 5 pairs (batch); both arms are the SAME binary selected by
env gate; pairs gated to 1-min `vm.loadavg` <= 8 (observed 1.8-2.5, **0 pairs
discarded**); an M1 16 GB with an interactive user on it. Nothing trimmed.

| case | before | after | speedup |
|---|--:|--:|--:|
| multilingual-e5-small q8_0, one-shot `--json "ein test"` | 895 ms (892-901) | **186 ms** (184-187) | **4.81x** |
| arctic-embed-m-v2 q8_0, one-shot | 911 ms (908-916) | **202 ms** (200-264) | **4.51x** |
| e5-small, warm batch of 512 texts | 5977 ms | 5451 ms | 1.10x |
| arctic, warm batch of 64 texts | 1672 ms | 908 ms | 1.84x |

**Output is byte-identical** — verified on the vectors, 64 texts per model:
worst cosine 1.000000000, `|before|` = `|after|` = 1.000000 (ratio
1.000000000), and the emitted JSON compares equal byte-for-byte. Every change
is in init; no math path was touched. The batch rows are the no-regression
gate: warm throughput did not move except by the init saving.

Init breakdown, e5-small (before → after): Metal device+pipeline-cache
683.1 → 29.4 ms; duplicate GGUF metadata parse 29.7 → 0.0 ms (the loader used to
re-parse a file the caller had already parsed); GGUF parse 29.3 ms, weights
46.9 ms, vocab read 6.0 ms, **SentencePiece build 12.0 ms** — the 250k-vocab
XLM-R tokenizer build was the ticket's prime suspect and is 2% of the cost.

Backend/thread sweep after the fix, batch-64 (each arm includes its own init):

| model | Metal `-t 1` | CPU `-t 1` | CPU `-t 4` |
|---|--:|--:|--:|
| multilingual-e5-small q8_0 | 0.77 s | 0.76 s | **0.35 s** |
| arctic-embed-m-v2 q8_0 | **0.91 s** | 2.77 s | 0.91 s |

The backend default is no longer the interesting knob; the `-t 1` default is.
`--gpu-backend cpu` also now genuinely skips GPU init (0.86 s → 0.14 s one-shot)
— it previously matched no GPU device, warned, and fell back to Metal anyway.

## DeepSeek-OCR-2 decode: a persistent step graph is 1.40x — but not for the reason the task assumed (Apple M1 Metal, 2026-08-05)

`deepseek_ocr2` built, allocated, computed and freed **one graph per layer per
token** (12 per token) plus a separate LM-head graph, bouncing the hidden state
host<->device 24 times per token. T14 replaced that with a single decode-step
graph (embedding lookup -> 12 layers -> final norm -> logits), the
`qwen2vl_ocr.cpp::build_decode_step_graph` pattern.

**Protocol.** Interleaved, alternating arms, one process per run, 9 scored pairs
plus a discarded cold pair, `commons_example_receipt.png` (217 generated tokens,
both arms identical), pairs gated to 1-min loadavg <= 8 (observed 1.4-2.5) on an
otherwise idle M1 with an interactive user. Both arms are the SAME binary
selected by env gate. Numbers are the `[deepseek-ocr2-stage-bench]` line, which
is net-of-load.

| arm | decode med | min | max | spread | total med | prefill med | sam med | qwen2_enc med |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| legacy per-layer | 11473.7 ms | 11022.9 | 12117.2 | 0.095 | 15815.2 ms | 461.1 | 2754.4 | 378.6 |
| persistent (default) | **8191.5 ms** | 8035.6 | 13463.7 | 0.663 | **12784.8 ms** | 462.1 | 2821.5 | 375.5 |

**1.40x decode / 1.24x end-to-end, decoded text byte-identical on all 25 gold
fixtures.** Per-pair ratios 0.700 / 0.676 / 0.971 / 0.694 / 1.049 / 0.697 /
0.718 / 1.176 / 0.725, median **0.700**; 6 of 9 sit at 0.68-0.73. The persistent
arm's 0.663 spread is three upward excursions, not a wider distribution — its
floor is flat at 8035-8192 ms while legacy's own spread is 0.095. Median quoted,
spread quoted, nothing trimmed. Stages neither arm touches are unchanged, which
is the control: prefill 461 vs 462 ms, sam 2754 vs 2822 ms, qwen2_enc 379 vs
376 ms.

**CPU arm — 5/5 synth byte-identical; ONE cc0 fixture differs by ONE codepoint,
and it is explained.** On `commons_example_receipt.png` under `DS2_FORCE_CPU=1`
the legacy arm emits `**Jackson–Washington**` (U+2013 en dash) where the
persistent arm emits `**Jackson-Washington**` (ASCII hyphen), plus one extra
blank line. That is the entire diff. Mechanism: the legacy path runs the final
RMSNorm host-side in `rmsnorm_cpu` (sequential f32 accumulation) and dispatches
the LM head as its own graph, while the persistent path does both in-graph with
a different reduction order; the last-bit logit difference resolves a near-tie
between `-` and `–`. The comparison matrix shows this is a property of the
FIXTURE, not of the new path:

| config | bytes | sha12 | CER |
|---|--:|---|--:|
| CPU legacy | 574 | `ad1afaa6e857` | 0.22604 |
| CPU persistent | 573 | `06cc11c9184c` | **0.22359** |
| Metal legacy | 566 | `046b089ec4e7` | **0.22359** |
| Metal persistent | 566 | `046b089ec4e7` | **0.22359** |

Three of the four configurations agree exactly, and the outlier is **legacy on
CPU**, not the new path — the persistent arm on CPU converges to the same text
both Metal arms produce. CPU-vs-Metal disagreement (table-cell whitespace) is
strictly larger than arm-vs-arm disagreement on this page. CER moves 0.22604 ->
0.22359 on this one fixture, i.e. toward the cross-backend consensus; every other
scored fixture is bit-for-bit equal, so both corpora's mean CER is identical to
5 decimals between arms.

### The premise was wrong: build+alloc was 1%, not the bottleneck

The task was scoped as "amortise the per-layer graph rebuild". `DS_PROFILE=1`
says that rebuild is **26 ms out of 5223 ms of decode on CPU (1%)** and ~3-6% on
Metal. Amortising it could never have paid 40%. What actually paid is that one
graph per token replaces **13 backend dispatches and 24 host<->device
hidden-state transfers per token**. **Before porting this pattern to
qwen2vl/granite/smoldocling, measure the overhead fraction** — the lever is
dispatch and transfer count, not graph construction, and an engine whose decode
is already one dispatch per token has nothing to win here.

### Copying qwen2vl's KV read verbatim was a 2.42x REGRESSION

qwen2vl reads the FULL allocated `max_seq` every step and lets an F16 mask hide
the unwritten tail — correct, and cheap at its shapes. Here `max_seq` is
`n_prompt + max_new + 64` = **1408** while only ~478 slots are ever live, so every
layer of every token attended over ~3x too many slots and materialised three full
`cont(permute(...))` copies of a `[1280 x 1408]` K/V. Measured, same protocol,
5 pairs:

| arm | decode med | per-pair ratio vs legacy |
|---|--:|---|
| legacy per-layer | 13654.9 ms | — |
| persistent, full-`max_seq` read | 32419.5 ms | 2.669 / 2.098 / 2.424 / 3.439 / 2.362 (med **2.424**) |

Fixed by bucketing the read depth to a multiple of 256 (`DS2_KV_BUCKET`, default
256; `0` restores the qwen2vl behaviour), which keeps the shape CONSTANT across
consecutive steps — the property `sched_alloc`'s no-realloc fast path actually
needs — while reading only a little more than is live. Decode 32419 -> 8192 ms.
**A borrowed pattern can invert on the ratio of allocated `max_seq` to live
slots; that ratio is the thing to check before copying one.**

### Gates

`CRISPEMBED_DEEPSEEK_OCR2_BENCH=1` emits `[deepseek-ocr2-stage-bench]`
(net-of-load; prefill and decode accumulated separately). Decode path:
`DS2_LEGACY_DECODE=1` restores per-layer, `DS2_FAST_DECODE=1` names the default
explicitly, `DS2_KV_BUCKET=<n>` tunes the read depth, `DS2_KV_F16=1` switches the
cache to F16 (a PRECISION change, gated separately and NOT part of the
byte-identity gate — unquantified), `DS2_FORCE_CPU=1` pins the CPU backend.

## Tesseract lane: classical page segmentation is 4x faster — on the pages it suits

Measured 2026-08-02/03 on a genuinely quiet box (load 1.7-3.4, the first quiet
window in this whole round). `CRISPEMBED_TESSERACT_PAGESEG=1` replaces the DBNet
CNN detector with projection-based segmentation, which is what Tesseract itself
does — it has no neural detector at all, and that is the whole reason
`tesseract-cli` reads a page in 0.17 s while our lane took 0.70 s.

**On the 20-fixture synthetic corpus (exact ground truth), it wins on both axes:**

| detector path | CER | ms/page |
|---|--:|--:|
| DBNet (current default) | 0.02880 | 884 |
| `CRISPEMBED_TESSERACT_PAGESEG=1` | **0.01460** | **220** |

4.0x faster and CER halved, which also puts the lane ahead of `tesseract-cli`
(CER 0.026-0.036) on quality and level with it on speed (220 ms vs ~170 ms).
Single-page wall clock was 0.70 -> 0.18 s against tesseract-cli's 0.17 s,
reproducible to the centisecond over three rounds.

**CORRECTED 2026-08-03 — the real-scan failure was a bundled flag, not the
segmenter.** `CRISPEMBED_TESSERACT_PAGESEG` sets *two* things: use classical
segmentation, **and skip cleanup** (deskew/binarise/whiten), the latter at a
second site in `ocr_orchestrator.cpp` on the grounds that "page segmentation
measures row ink on the original page". On real scans that second half is what
destroys the result. Same fixture, same segmenter, cleanup the only difference:
`receipt_historical.png` yields **2 boxes without cleanup and 38 with**.

Corrected comparison, regions/characters:

| fixture | DBNet | classical, no cleanup | classical + cleanup |
|---|---|---|---|
| `receipt_historical.png` | 40 / 494 | 2 / 11 | **38 / 616** |
| `commons_example_receipt.png` | 17 / 195 | 8 / 144 | **18 / 280** |
| `german_official_print.jpg` | 21 / 848 | 23 / 944 | 21 / 835 |
| `commons_test_ocr_document.jpg` | **31 / 1754** | 9 / 149 | 18 / 677 |
| `german_official_document.jpg` | **25 / 836** | 7 / 19 | 8 / 34 |
| `simple_table.jpg` | 1 / 5 | **2 / 40** | 1 / 5 |
| `public_domain_formula_photo.jpg` | 0 / 0 | **11 / 84** | 0 / 0 |

With cleanup left on, classical segmentation **beats DBNet on receipts** (616 vs
494 characters on the historical one). It still loses on dense documents. And the
no-cleanup variant is the only configuration that finds anything at all on
`simple_table` and `formula_photo`. Three regimes, no dominant path — so the
earlier "projection segmentation loses 92-98% of the text" statement was
measuring the flag bundle, not the segmenter, and is withdrawn.

### The router: implemented, and both accept-tests falsified

`CRISPEMBED_TESSERACT_SEG_ROUTER=1` runs classical segmentation and falls back to
DBNet when the result looks implausible. The routing *decision* is the unsolved
part, and two candidate probes were measured and rejected:

**Ink coverage** (Otsu binarise, fraction of foreground inside the boxes;
`CRISPEMBED_TESSERACT_SEG_COVERAGE=1`). Rejected by a clean counterexample:
`commons_test_ocr_document.jpg` scores **1.0000 coverage while losing 91% of the
text**. The failure is not ink landing outside boxes — it is boxes at paragraph
granularity when the recogniser needs lines. `receipt_historical` 0.0043 and
`simple_form` 0.0460 are correctly flagged, but `formula_photo` 0.2615 and
`simple_table` 0.4601 are false alarms on pages where classical is the *only*
path that works.

**Median box height / page height.** Rejected: the ranges overlap outright.
Failures 0.037, 0.008, 0.102; successes 0.017, 0.045, 0.083, 0.035, 0.170.

The instrumentation stays because it is cheap and gated, and the negative results
are recorded so the next attempt starts past them. What the data says a working
probe must capture is *granularity relative to the page's text*, not placement
and not absolute size — something like expected line count from the ink row
profile against actual box count.

**A caveat on the labels themselves:** none of the 14 CC0 scans has ground truth,
so "better" above is a character-count proxy against DBNet. Tuning a threshold on
eight proxy-labelled pages would be fitting noise. This is blocked on O8 (corpus
provenance), and that dependency should be respected rather than worked around.

### Cleanup is a SECOND, independent axis — and the corpora disagree about it

`CRISPEMBED_TESSERACT_PAGESEG_CLEANUP=1` now keeps cleanup on while still using
classical segmentation, so the two decisions can be measured separately for the
first time. Default unchanged.

20-fixture synthetic corpus (exact ground truth):

| arm | CER | ms/page |
|---|--:|--:|
| DBNet (default) | 0.02880 | 893 |
| classical, no cleanup | **0.01460** | **224** |
| classical + cleanup | 0.03590 | 265 |

Real CC0 scans, regions/characters:

| fixture | DBNet | classical | classical + cleanup |
|---|---|---|---|
| `receipt_historical.png` | 40 / 494 | 2 / 11 | **38 / 616** |
| `commons_example_receipt.png` | 17 / 195 | 8 / 144 | **18 / 280** |
| `commons_test_ocr_document.jpg` | **31 / 1754** | 9 / 149 | 18 / 677 |
| `german_official_document.jpg` | **25 / 836** | 7 / 19 | 8 / 34 |
| `german_official_print.jpg` | 21 / 848 | **23 / 944** | 21 / 835 |
| `simple_table.jpg` | 1 / 5 | **2 / 40** | 2 / 31 |

**The two corpora want opposite settings.** Cleanup roughly *halves* quality on
clean rendered text (CER 0.0146 -> 0.0359) and is worth 56x the characters on a
historical receipt (11 -> 616). The original code comment — that cleanup moves
the coordinates the row-ink profile depends on — is correct for rendered text and
exactly wrong for scans, where cleanup is what makes the row profile legible.

So the routing problem is **two-dimensional**: {DBNet, classical} x {cleanup,
no cleanup}, four combinations, and each of them is the best choice on some page
in this small set. No single default is defensible, which is why all four remain
reachable and the default is unchanged. It also means a router that only picks
the segmenter would still leave most of the available quality on the table.

### H9 router: column detection works, and the segmentation axis is solved

`CRISPEMBED_TESSERACT_SEG_ROUTER=1` routes on detected column count. A candidate
gutter is a run of near-empty columns in the page interior **that has ink on both
sides on a majority of text-bearing rows** — the both-sides test is what makes it
work. Column totals alone called `german_official_print` two-column and
`receipt_historical` three-column, because a ragged right margin or a short
receipt line leaves a tall empty band indistinguishable from a gutter.

Detection, 9/9 correct:

| fixture | columns |
|---|--:|
| `commons_test_ocr_document.jpg` | **2** |
| `german_official_print`, `receipt_historical`, `commons_example_receipt`, `simple_form`, `simple_table` | 1 |
| synthetic clean / noise / skew | 1 |

End-to-end routing, CC0 (characters):

| fixture | routed path | router | DBNet |
|---|---|--:|--:|
| `commons_test_ocr_document.jpg` | dbnet (fallback) | 1754 | 1754 |
| `german_official_print.jpg` | classical | 835 | 848 |
| `receipt_historical.png` | classical | **600** | 494 |
| `commons_example_receipt.png` | classical | **280** | 195 |

The multi-column page keeps DBNet's full output; the single-column receipts gain
20-25% more text. On the synthetic corpus with cleanup left off, the router gives
**CER 0.01538 at 254 ms/page against DBNet's 0.02880 at 893 ms** — half the error
at 3.5x the speed.

**The cleanup axis is still unrouted, and it is the reason this is not yet a
default.** Cleanup wants to be OFF for clean rendered text (synthetic CER 0.0154
off vs 0.0316 on) and ON for real scans (`receipt_historical` 600 characters vs
11). The router currently inherits whatever the `PAGESEG` flag implies, so no
single invocation is best on both corpora:

| setting | synthetic CER | receipts |
|---|--:|---|
| router (cleanup on) | 0.03156 | good (600 / 280 chars) |
| router + `PAGESEG` (cleanup off) | **0.01538** | poor (cleanup disabled globally) |

Both axes need a per-page decision. The segmentation axis now has a validated
probe. The cleanup axis does not, and two candidate signals were measured and
**rejected** — recorded here so the next attempt does not repeat them:

| probe | synthetic | scans | verdict |
|---|---|---|---|
| paper-class noise (sd above Otsu) | 6.9-13.2 | 5.0-14.0 | **overlaps completely** |
| illumination spread (8x8 tile 90th-pct background) | 0.00 all six | 0.0-45.0 | **counterexample** |

The illumination probe looked promising — every synthetic fixture scores exactly
0.00 — until `commons_example_receipt.png` also scored 0.00 while *wanting*
cleanup (144 characters without it, 280 with). So the axis is not
render-versus-scan, which was the framing behind both probes. Whatever separates
"cleanup helps" from "cleanup hurts" is not global image statistics.

**Root cause, found by looking at the damage instead of computing another
scalar.** Dumping `--cleanup-only` on `synth_00_clean.png` and comparing shows
exactly what cleanup does to a page it hurts: background whitening
(morphological closing) **erodes the antialiased glyph edges** — strokes thin,
serifs break, sentence-final periods almost vanish. On clean rendered type whose
shape depends on mid-grey antialiasing that is destructive; on a scan with thick
saturated ink and background artefacts the same operation removes only the
artefacts. That explains the CER split (0.0146 without cleanup, 0.0316 with)
without reference to noise or illumination.

Knowing the mechanism did **not** yield a working probe. Two further candidates
were measured and rejected:

| probe | result |
|---|---|
| ink retained after cleanup | `commons_example_receipt` keeps only **38%** of its ink and reads *better* (280 vs 144 chars) — what was removed there was background, not glyphs |
| recognizer mean confidence | **2/5 correct**, and biased: picks cleanup-ON even where OFF yields more text (`german_official_print` 944 chars at 0.70 against 835 at 0.76) |

That confidence result matters beyond this item: **cleaned crops read as more
confident even when the text is worse.** Confidence is not a safe quality gate
anywhere in this pipeline.

The local version was then tried too — ink loss **inside** detected text boxes
against loss **outside** them, which should separate glyph erosion from artefact
removal. It does not, and it surfaced a structural blocker that rules out the
whole family:

- In-box loss does not separate: 15.7% on `synth_00_clean` (cleanup unwanted)
  sits between `receipt_historical` 5.5% and `commons_example_receipt` 65.2%
  (both wanted).
- **Cleanup changes the image geometry.** `german_official_print.jpg` comes back
  2532x1938 from 2518x1920, because deskew rotates and crop trims. Any
  before/after *pixel-aligned* comparison is therefore undefined on precisely the
  pages that need deskew — which is most real scans. Seven probes in, this is the
  finding with the longest reach: it invalidates the entire before/after-diff
  family, not just this instance.

Seven approaches are now falsified on this axis (ink coverage, box height, paper
noise, illumination spread, ink retention, confidence, in-box erosion). Two
independent obstacles are now identified rather than suspected: no page-level
statistic separates ink-that-is-glyph from ink-that-is-artefact, and no
pixel-aligned before/after measure survives cleanup's own geometry change.

**Recommendation: stop probing and get labels.** Every remaining idea is a
proxy for "which output is more correct", and that question is answerable
directly and cheaply for a handful of pages. Transcribing 5-10 CC0 scans turns
the cleanup axis into a two-arm scoring run, and simultaneously unblocks O8, the
WER column, and the H9 acceptance gate. Continuing to invent proxies against
character-count labels — one of which was already shown to be directionally wrong
on `german_official_document` — has a worse expected return than an hour of
transcription.

Until then the router stays opt-in.

### Looking at the fixtures corrected the labels and found the actual signal

The router probes were being tuned against character counts on scans nobody had
looked at. Opening them changed two things.

**Half the CC0 set cannot score the English lane at all.** `german_official_document.jpg`
is an 1848 handwritten Fraktur *Bürger-Brief* — ornate Kurrent script, fold
creases, photographed at an angle — being read by an **English** Tesseract-LSTM.
Its "836 characters" against classical's "34" is not a win; it is an English
model transliterating Fraktur (`Sveer- Dvie]` for *Bürger-Brief*,
`Dir Sberitggermfier` for *Wir Ober-Bürgermeister*). Both arms are wrong; the
character count merely rewards the one that hallucinates more fluently. **That
label is withdrawn**, and the same applies to `arabic_handwriting.jpg`,
`german_kurrent_handwriting.jpg`, `handwritten_letter.jpg` (handwriting),
`arabic_printed_line.png` (needs `tesseract-ara`) and
`public_domain_sheet_music.jpg` (not prose). A Fraktur model is in the cache
(`tesseract-frk-*`) and is what that fixture actually needs.

`simple_table.jpg` is 200x102: its title and 5x5 grid are legible but the cell
digits are unrecoverable at that resolution even upscaled 6x, so it can support a
*directional* judgement (DBNet returning 5 characters for ~35 text cells is a
clear miss) but never a CER gate.

**The real routing signal is column count.** `commons_test_ocr_document.jpg` —
the fixture where classical loses hardest, 1754 characters against 677 — is
clean printed English in **two columns**. A horizontal row-ink projection merges
the two columns into single rows, which is projection segmentation's textbook
failure mode. That explains every result in the table above without appeal to
density or noise: the pages classical wins on (receipts, `german_official_print`,
the synthetic corpus) are single-column; the one it loses hardest on is
two-column.

That is also a cheap probe, and a principled one rather than a fitted threshold:
take the **vertical** ink projection and look for a sustained low-ink valley
spanning the page height. One column, no valley. It costs the same pass the
segmenter already makes. Neither ink coverage nor box height could have found
this, because both are page-level scalars and the property is structural.

**Recommended next step for H9:** implement column detection as the accept test,
validate on the six fixtures that the English lane can legitimately score
(`commons_test_ocr_document` two-column, `german_official_print`,
`receipt_historical`, `commons_example_receipt`, `simple_form`, `simple_table`
single-column), and keep the Fraktur/Arabic/handwriting fixtures out of the
English-lane gate entirely.

**This is now blocked on labels, not on ideas.** Choosing among four
configurations per page needs ground truth on real scans; the CC0 set has none,
so every "better" above is a character-count proxy. See O8.

**Still the actionable item: a router, not a flip** — and separately, the
cleanup coupling should be unbundled from the segmentation choice, since they
are independent decisions that the single `PAGESEG` flag currently forces to
move together.


## ⚠ The 1x1 and depthwise conv fast paths are NOT wins — measured, both stay off

**Retracted: the "9.1% faster on M1" figure this file previously headlined does
not replicate.** It came from a single median-of-3 A/B. Repeating it as
interleaved off/on pairs — which cancels drift, unlike two separate medians —
gives this:

| host | pair deltas (gate off -> on) | mean | sd | 95% CI |
|---|---|--:|--:|---|
| M1 Mac (NEON) | +15.7, -1.5, -1.2, +1.9 | +3.7% | 8.1 | [-4.2, +11.7] |
| VPS Xeon (AVX2) | -7.6, -2.3, -3.3, -13.3, +1.9, -4.2 | -4.8% | 5.2 | [-8.9, -0.7] |

Read the Mac row carefully: three of the four pairs sit inside ±2%, and the mean
is carried entirely by pair 1, whose *baseline* was the outlier (10.23 CPU-s
against ~9.5 for the others) rather than its gated arm being fast. Drop that
pair and the mean is **-0.3%**. The confidence interval spans zero. The original
8.59 -> 7.81 reading was the same artifact: an unlucky high baseline, not a fast
kernel.

**Conclusions that survive:**

- On x86 the 1x1 tiled kernel is a **regression** — five of six pairs negative,
  CI excludes zero, roughly -5%.
- On ARM it is **neutral**, not a 9% win.
- There is therefore **no architectural flip**. The earlier "sign flips with the
  instruction set" story was a noisy Mac measurement set against a real x86
  regression. Both gates stay off, and this time the reason is that neither
  earns its place, not that the evidence is split.
- The depthwise gate's single-shot 3.6% on the Mac is unverified against this
  same noise floor and was neutral on x86. Treat it as unmeasured.

### The measurement protocol itself was the bug

This is the durable finding. PLAN §1 prescribes median-of-3 CPU-seconds with a
control before and after, and that protocol **cannot resolve an effect of this
size on either machine**:

| host | sd of paired delta | interleaved pairs needed to resolve a 5% effect at 95% |
|---|--:|--:|
| M1 Mac | 8.1% | **41** |
| VPS Xeon | 5.2% | **16** |

A median-of-3 is three samples, and comparing two separately-taken medians is
strictly worse than pairing because slow drift lands entirely in one arm. Any
past finding in this file at the 3-10% level that rests on a single median-of-3
should be treated as unverified until re-run as interleaved pairs with n
reported. The control-before/control-after bracket does not rescue it: both
controls can agree within 30% while the measured arms straddle a 15% swing, as
pair 1 above did.

**What to do instead:** interleave the arms in one loop, report every pair, and
publish the spread rather than a single number. If the CI includes zero, the
honest result is "no measurable effect", which is a perfectly good outcome for a
gated path.

## PP-OCRv6 scalar detector — where the convolution time goes (Apple M1, 2026-08-02)

Per-convolution profile of the CPU scalar detector, the dominant cost of the
PP-OCRv6 lane and the shared shape family for the other classical lanes.
Enable with `CRISPEMBED_PPOCRV6_DET_PROFILE=1`; fixture
`tests/regression/images/cc0/german_official_print.jpg` (1920x2518, detector
input 960x736).

| convolution class | share of detector conv time | rate |
|---|--:|--:|
| 1x1 pointwise | 51.6% | ~1.2 GF/s |
| depthwise (groups == channels) | 20.4% | 0.02-0.19 GF/s |
| deconv (2x2 stride 2) | 6.4% | ~0.6 GF/s |
| all other convolutions | 21.6% | ~1.0 GF/s |

**Read the shares, not the absolute totals.** The same profile measured
17,506 ms and 12,089 ms of total convolution time on two runs minutes apart,
because this box routinely sits at load 30-110 with several agent builds
running; the class proportions moved by under 3 points across the same pair.
Any absolute figure here is contended wall clock and is not a benchmark.

Heaviest single layer: a 7x7 **depthwise** convolution, 96 channels at 240x184,
2394 ms and 13.7% of all convolution time at 0.17 GF/s. Depthwise is the
generic `conv2d_cpu` path's worst case by construction — with one input and one
output channel per group there is nothing to amortise the patch gather against,
so it gathers a kh*kw window and consumes it in a single `dot_product`, once per
output pixel.

### 1x1 convolution kernel A/B

Same binary, gate off vs on, CPU-seconds (`user+sys`) median-of-3, bracketed by
the external `tesseract` load control. Wall clock is unusable on this box; CPU
time held across the window.

| arm | CPU-s |
|---|--:|
| control (`tesseract`, before) | 0.40 |
| `CRISPEMBED_CONV1X1_FAST` off (default) | 8.59 |
| `CRISPEMBED_CONV1X1_FAST=1` | **7.81** |
| control (`tesseract`, after) | 0.42 |

**This 9.1% did not replicate — see the retraction at the top of this file.**
Repeated as interleaved pairs the kernel is neutral on ARM and a ~5% regression
on x86; the 8.59 baseline here was an unlucky-high sample. The description of
the traversal change below is still accurate as a description; it is the
speed claim that failed: the old form streamed the whole output plane once per (oc, ic)
pair, the current one blocks the pixel axis into 8192-element tiles so a tile's
input slab stays L2-resident and computes four output channels at a time.
Decoded-text equivalence: **34 of 34 fixtures identical, 0 differing** — the 20
synthetic ground-truth fixtures plus all 14 CC0 scans, gate off vs on, same
binary. H1's acceptance criteria (CPU-seconds down, decoded output identical,
control in range) are therefore met **for this engine**.

The gate nevertheless stays opt-in, which is the disciplined reading of H1's own
constraint: `conv2d_cpu` is shared by 15 engines — `ppocrv6_det`, `ppocrv6_ocr`,
`pplcnet_orientation`, `surya_det`, `nafnet_denoise`, `text_sr`, `got_ocr`,
`deepseek_ocr2`, `unlimited_ocr`, `ppformulanet_ocr`, `ppformulanet_l_ocr`,
`bttr_ocr`, `hmer_ocr`, `posformer_ocr` — and exactly one of them has been
measured. A global flip needs an A/B per engine with a runnable fixture, not an
extrapolation from the one with the largest 1x1 share.

### Depthwise convolution kernel A/B — a partial win, and why it is only partial

`conv2d_depthwise_cpu` (`CRISPEMBED_CONVDW_FAST=1`) replaces the per-output-pixel
gather with a loop inversion: per channel and output row, walk the kh*kw taps and
accumulate a whole output row per tap, so each tap is a contiguous axpy, the
input row stays in L1 across all taps, and the boundary test becomes a per-tap
column range in closed form. Same binary, same fixture, CPU-seconds median-of-3,
box at load 23:

| arm | CPU-s |
|---|--:|
| control (`tesseract`, before) | 0.48 |
| both gates off | 8.69 |
| `CRISPEMBED_CONVDW_FAST=1` | 8.38 |
| `CRISPEMBED_CONV1X1_FAST=1` + `CRISPEMBED_CONVDW_FAST=1` | 7.95 |
| control (`tesseract`, after) | 0.45 |

**3.6% for depthwise alone — well short of what a 20.4% share should give**, so
the kernel is maybe 25-30% faster rather than the several-fold the 0.02-0.19
GF/s rate suggested was available. Recorded as a gated partial win, not a
success.

Two things ruled out for whoever picks this up:

- **It is not a vectorization failure from pointer aliasing.** The obvious
  suspicion is that `orow[ox] += wv * s[ox - lo]` cannot vectorize because `out`
  and `in` might alias. Checked with `clang++ -O3 -Rpass=loop-vectorize`: the
  aliasing and `__restrict` forms *both* vectorize, width 4 interleave 4, via
  runtime alias checks. Adding `__restrict` is not the fix.
- **Per-layer profiler numbers cannot settle this at n=1.** A single profiled run
  per arm reported total convolution time moving 8787 -> 9402 ms *between arms*,
  which is larger than the effect being measured. Only the median-of-3
  CPU-seconds A/B above is trustworthy here.

The remaining suspect is loop-invocation overhead rather than the loop body: the
7x7 layer runs 49 taps x 240 rows x 96 channels = **1.13M invocations** of a
~184-element inner loop, each paying a runtime alias check, prologue and a
remainder epilogue. The fix that follows from that is to make each invocation do
more work — unroll across taps so one pass over the output row accumulates
several kx taps at once, cutting both the output-row traffic and the invocation
count by the unroll factor, with the row borders kept on the current general
path. Not attempted yet.

### EasyOCR lane — where the time actually goes (2026-08-02)

`CRISPEMBED_EASYOCR_STAGE_BENCH=1` on `commons_test_ocr_document.jpg`
(1920x2518, 289 detector boxes grouped to 27 lines). Absolute figures are
contended wall clock on a box at load 30+; the shares are the result.

| stage | ms | share |
|---|--:|--:|
| detect (DBNet) | 24,778 | ~55% of lane |
| recognize loop | 20,130 | ~45% of lane |
| — crop extraction | 41 | 0.2% of loop |
| — `set_width` graph rebuilds | 4,825 | 24% of loop |
| — recognize | 15,263 | 76% of loop |

**Detection is the larger half of this lane.** The recognizer is 76% of 45%,
about a third of the lane, so the "EasyOCR CRNN is 2.2x the Tesseract LSTM"
comparison is measuring a whole-lane number against a component.

`EASYOCR_WIDTH_SORT=1` cuts graph rebuilds from 25 to 14 (27 regions, 14
distinct canvas widths) and `set_width` from 4,825 to 2,348 ms — roughly half,
~12% of the recognition loop but only ~5% of the lane. That reconciles with the
0-3% previously recorded for P6, which was measured against total lane time
where detection dominates. The ceiling is the distinct-width count, not the
region count.

Fixed while measuring this: the width-sort key hardcoded the 2-pixel detector
crop margin while the recognition loop applies it only when
`add_detector_crop_margin` is set, so the external-geometry path sorted by
widths it never requests — 19 rebuilds against 15 distinct widths. Verified
19 -> 15 after deriving the key from the same `pad`.

### Cost of a GPU backend an engine never computes on

`text_sr`, `tps_locnet` and `bert_ner` each built a GPU backend, used it only to
pull the GGUF through `core_gguf::load_weights`, copied every weight out to host
vectors and freed it, without ever running a graph on it — the same bug P2 fixed
in `tesseract_lstm`. No GGUF for any of the three is cached locally, so rather
than extrapolate from P2's 12.5x the cost was measured at its source with
`test-backend-smoke`, which builds a backend and runs one trivial graph on it.
Median-of-3, box at load 38:

| backend | CPU-s | wall |
|---|--:|--:|
| `metal` | 2.62 | 6.71 |
| `cpu` | 0.03 | 0.03 |

~2.6 CPU-seconds and ~6.7 s wall per invocation, dominated by Metal shader
library compilation. This is init plus a trivial graph rather than pure init,
and it is a per-process cost — it dominates a one-shot CLI invocation of a small
model and vanishes in a warm server. All three now load through
`ggml_backend_cpu_init()`, with the old path kept behind `TEXT_SR_GPU_LOAD`,
`TPS_LOCNET_GPU_LOAD` and `BERT_NER_GPU_LOAD`. An end-to-end before/after on a
real model for each engine is still outstanding.

## EasyOCR GGML parity benchmarks — Apple M1, 2026-08-01

All measurements below use the same `scan_strip.png` input and Miniconda
PyTorch reference where stated. Native timings are warm graph timings unless
noted; they are acceptance evidence, not claims that the current implementation
meets the speed target.

### Recognizers

| Path | Native Metal | Python CPU reference | Ratio | Output/parity |
|---|---:|---:|---:|---|
| Latin Gen2 formula, width 200 | 16.523 ms | 12.460 ms | 1.33x | `x=0442` both; all stages pass |
| Latin Gen2 scan, width 128 | 10.885 ms | 7.137 ms | 1.53x | `82` both; all stages pass |
| Latin Gen1 ResNet, width 128 | 154.082 ms | 78.648 ms | 1.96x | `==#` both; all stages pass |
| English Gen2 scan, width 200 | 16.536 ms | 10.035 ms | 1.65x | `032` both; all stages pass |
| English Gen2 scan, width 128 | 10.697 ms | 7.287 ms | 1.47x | `@32` both; strict timestep-11 row cosine remains open |

Native is slower in every recognizer measurement. These are cross-device
directional comparisons; graph/kernel and dynamic-width optimization remain
open. Repeated native outputs are stable after fixing persistent LSTM state
storage aliasing.

### CRAFT detector

| Backend/model | Native graph | Python CPU reference | Ratio | Output/parity |
|---|---:|---:|---:|---|
| Metal, runtime-BN F16 | 850.018 ms | 396.027 ms | 2.15x | 106 boxes both; taps pass |

The runtime-BN F32 graph matches captured Python tensors to floating-point
noise. Runtime-BN F16 also decodes 106 boxes. The older folded-F16 artifact
decoded 107 because accumulated CNN/BN error crossed a threshold; it is stale.
CPU-forced and Metal CRAFT outputs are byte-identical on this fixture.

### DBNet detector

| Backend/model | Graph | Postprocess | Total | Python CPU reference | Ratio | Output/parity |
|---|---:|---:|---:|---:|---:|---|
| CPU, F16, 1 thread | 4178.6 ms | 8.3 ms | 4186.9 ms | 1213.450 ms | 3.45x | all taps pass; 96 regions |
| CPU, F16, 4 threads, persistent graph | 5661.1 ms warm | ~10 ms | ~5661 ms | 1213.450 ms | 4.67x | 98 rapid regions; `Brighton` present |
| CPU, F16, 8 threads, persistent graph | 2907.2 ms warm | ~10 ms | ~2907 ms | 1213.450 ms | 2.40x | 98 rapid regions; `Brighton` present |
| Metal, F16, persistent graph | 3499.4 ms warm | ~10 ms | ~3499 ms | 577.342 ms MPS | 6.06x | 98 rapid regions; `Brighton` present |

The Python reference reports `torch.get_num_threads()=4` and
`torch.get_num_interop_threads()=8`. Thus the 8-thread native result is the
best available throughput measurement but is not a same-thread comparison;
native remains slower even with twice the reference compute threads. On the
same M1 Metal device, the Python MPS blueprint averages `577.342 ms`, making
native Metal `6.06x` slower; this isolates the remaining gap to CrispEmbed's
Metal convolution/deconvolution kernels. F16
matches the fresh official MMOCR reference at backbone, neck, head, and
probability-map boundaries. The detector now uses a shape-keyed persistent
GGML graph; diagnostic tap retention is opt-in via
`OCR_DETECT_CAPTURE_TAPS=1`. Native quality is on par on this fixture, but all
native backend timings miss the reference speed target. Increasing CPU threads
and graph persistence help operationally but do not close the compute gap. Q4_K decodes the same 96 regions but diverges
at `backbone_stage_0` (global cosine `0.9960006`, RMS `0.07697`) and ends at
final-map cosine `0.9311001`; Q4_K is a quantization-quality TODO, not an
accepted parity variant.

An opt-in `OCR_DETECT_DIRECT_CONV=1` experiment was not promoted. GGML's CPU
direct-convolution kernel requires F32 weights, and the F32 direct graph did
not complete a diff run within roughly two minutes on the shared M1; it is not
parity or performance evidence. The default persistent im2col path is
unchanged. A later optimized/vectorized direct kernel remains a performance
TODO. One subsequent baseline run was resource-contended (44.1 s cold /
66.7 s warm with 8 threads), so it is excluded from the stable ratios above.
An attempted cumulative per-tap profiler was also rejected: prefix graphs
shared the persistent tensor arena and changed the restored run to zero boxes.
It produced no valid stage timings; isolated-allocator profiling remains open.

Benchmark results on Intel Xeon Skylake (4 threads), CPU-only, no GPU.

## Server Mode Latency (model loaded once)

Single-text encoding latency via HTTP server (`/embed` endpoint).

| Model | Quant | Params | Dim | Avg (ms) | Texts/s |
|-------|-------|--------|-----|----------|---------|
| all-MiniLM-L6-v2 | F32 | 22M | 384 | 15.5 | 64 |
| arctic-embed-xs | F32 | 22M | 384 | 15.5 | 64 |
| gte-small | F32 | 33M | 384 | 30 | 33 |
| octen-0.6b | Q8_0 | 600M | 1024 | 308 | 3.2 |
| octen-0.6b | Q4_K | 600M | 1024 | 294 | 3.4 |

## macOS Metal (Apple M1)

Benchmarked with Metal backend + embedded shaders, `./benchmark.sh --multi -n 20`.

### all-MiniLM-L6-v2 (22M params, 384d)

| Engine | Single text | Batch (10 texts) |
|--------|------------|-------------------|
| fastembed-rs (Rust, ONNX) | 3.9 ms / 258 t/s | 19 ms / 533 t/s |
| **CrispEmbed Python** (Metal, ctypes) | 4.0 ms / 248 t/s | 62 ms / 161 t/s |
| HuggingFace sentence-transformers | 11.4 ms / 88 t/s | 23 ms / 431 t/s |
| CrispEmbed Server (Metal + HTTP) | 21.9 ms / 45 t/s | 31 ms / 318 t/s |
| FastEmbed Python (ONNX) | 33.5 ms / 30 t/s | -- |

### gte-small (33M params, 384d)

| Engine | Single text | Batch (10 texts) |
|--------|------------|-------------------|
| fastembed-rs (Rust, ONNX) | 4.1 ms / 243 t/s | 21 ms / 479 t/s |
| **CrispEmbed Python** (Metal, ctypes) | 6.4 ms / 155 t/s | 70 ms / 142 t/s |
| HuggingFace sentence-transformers | 22.6 ms / 44 t/s | 226 ms / 44 t/s |
| CrispEmbed Server (Metal + HTTP) | 24.9 ms / 40 t/s | 52 ms / 190 t/s |

### arctic-embed-xs (22M params, 384d)

| Engine | Single text | Batch (10 texts) |
|--------|------------|-------------------|
| **CrispEmbed Python** (Metal, ctypes) | 3.7 ms / 267 t/s | 46 ms / 220 t/s |
| fastembed-rs (Rust, ONNX) | 4.0 ms / 251 t/s | 29 ms / 342 t/s |
| FastEmbed Python (ONNX) | 4.1 ms / 244 t/s | -- |
| CrispEmbed Server (Metal + HTTP) | 22.2 ms / 44 t/s | 35 ms / 287 t/s |

CrispEmbed Python wrapper (ctypes, Metal) matches or beats fastembed-rs for
single-text latency. Batch throughput gap is due to per-text Python loop --
a C-level batch API would close it.

### VLM OCR decode — GOT-OCR2 (Qwen2-0.5B decoder), per token

| Decoder weights | Decode / token | Size |
|-----------------|----------------|------|
| **Q4_K** | **~20 ms** | 445 MB |
| F16  | ~38 ms | 1.44 GB |
| Q8_0 | ~42 ms | 599 MB |

Q4_K is fastest **and** smallest — prefer it over Q8_0 for autoregressive
decode on M1. Q8_0 being slower than F16 here is a Metal `mul_mv` (single-token
mat-vec) kernel issue, not a bandwidth effect; see
[`docs/metal-q8_0-mul_mv-slow-m1.md`](docs/metal-q8_0-mul_mv-slow-m1.md). Correctness
is unaffected (all three quants: cos ≥ 0.99996 vs f32, identical OCR — see
[`docs/got-ocr2.md`](docs/got-ocr2.md)).

### DBNet text detection — scanline box scoring (2026-07-13, M1 CPU)

`extract_boxes`' polygon scoring was O(bbox_area × contour_len) (ray-cast every
bbox pixel against the full traced contour) — pathological when a degenerate
component yields a very long contour. Rewritten as a scanline polygon fill
(even-odd-identical → **byte-identical boxes**, `OCR_DETECT_SCALAR_SCORE=1` for
the old path). dbnet-ic15-q4_k, forced CPU, a 10-line page:

| Stage | Before | After |
|-------|--------|-------|
| DBNet postprocess | 43 326 ms | **1 540 ms** (~28×) |
| Detection total (graph 3 s + postproc) | 46.4 s | **4.9 s** |
| Full DBNet+TrOCR pipeline (14 regions) | ~46 s | **7.2 s** (detect 4.4 · batch-enc 2.5 · decode 0.3) |

Note the decode is not the pipeline bottleneck here — the detection conv graph
and the ViT crop encoder are (both inherent compute). See LEARNINGS / HISTORY.

### DBNet degenerate-component fallback (2026-07-31, Apple M1 Metal)

The existing scanline scorer exposed a second postprocessing failure: valid
4-connected DBNet components could produce a one-point contour, making polygon
score zero and rejecting every box at the default `box_threshold=0.5`. The
postprocessor now falls back to the component bounding box and mean probability
for contours with fewer than three points.

On `tests/regression/images/fox.png` with
`dbnet-ic15-q4_k.gguf`, this changes detection from **0 to 10 boxes**. The
full DBNet+TrOCR pipeline recognizes 10 regions in about **5.0 s warm** on the
M1 Metal path (detection ~3.0 s, batched crop encoding ~1.8 s, decoding ~0.2 s).

### External document-parser comparison (2026-07-31)

The local CrispEmbed live check used the repeatable `fox.png` fixture and
GGUF models from `$CRISPEMBED_GGUF_DIR`:

| Engine / environment | Detection | Recognition | Timing | Quality check |
|---|---:|---:|---:|---|
| CrispEmbed DBNet + TrOCR, Apple M1 Metal | 10 regions | 10 regions | ~5.0–5.3 s/image warm | 8/10 words exact, CER 6.1% |

Expected text was `THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG 12345`; the two
word errors were `TAX` for `FOX` and `IAZY` for `LAZY`.

The comparison implementation could not be executed on this host: its CPU probe requires the
OpenCV development package, its live production path requires the documented
CUDA/TensorRT stack, and no usable Docker daemon or NVIDIA device is available.
Its repository reports **520–559 images/s** for forms/receipts and **200+
images/s** for dense documents on one RTX 5090, plus **92% FUNSD / 93% CORD
word-F1** and **0.90 OmniDocBench-125 overall at 20 pages/s**. Those are
The external NVIDIA benchmark claims are not measurements from this machine, and
are not directly comparable to the M1 single-image fixture above.

The actionable conclusion is to keep CrispEmbed's portable GGUF/Metal path,
but prioritize OCR quality and detector/recognizer batching before claiming
production parity. A fair head-to-head requires the same document corpus,
warmup policy, output metric, and an NVIDIA CUDA/TensorRT host.

#### TrOCR quantization A/B

This was not a TrOCR-vs-Python failure. The same detector, crops, decoder, and
ggml runtime were run with the recommended Q8 recognizer versus the locally
available Q4 model:

| Recognizer | Model size | Output on fox fixture | Warm total |
|---|---:|---|---:|
| TrOCR-small-printed Q4_K | 43 MB | `TAX`, `IAZY` errors | 4.75 s |
| TrOCR-small-printed Q8_0 | 64 MB | exact 10/10 words | 5.13 s |

The model card explicitly warns that Q4_K degrades this narrow 256-dimensional
decoder and recommends Q8_0. Q8_0 is therefore the immediate quality fix;
the ~8% end-to-end cost increase is small because detection and the encoder
dominate this fixture.

## Ollama Integration (Q8_0, Apple M1)

All CrispEmbed models verified in Ollama fork with Ollama-compatible GGUF export.

### Encoder Models (Q8_0 and Q4_K vs HuggingFace F32)

| Model | Dim | Q8_0 cos | Q4_K cos | Q8_0 Size | Q4_K Size |
|-------|-----|----------|----------|-----------|-----------|
| all-MiniLM-L6-v2 | 384 | 0.9998 | 0.970 | 24 MB | 18 MB |
| gte-small | 384 | 0.9999 | 0.991 | 34 MB | 24 MB |
| arctic-embed-xs | 384 | 0.9999 | 0.995 | 24 MB | 18 MB |
| multilingual-e5-small | 384 | 0.9999 | 0.990 | 126 MB | 115 MB |
| pixie-rune-v1 | 1024 | cross-lingual OK | cross-lingual OK | 581 MB | 437 MB |
| arctic-embed-l-v2 | 1024 | L2-norm=1.0 | L2-norm=1.0 | 581 MB | 437 MB |
| granite-embedding-97m-r2 | 384 | 0.99958 | not built | 106 MB | — |
| granite-embedding-311m-r2 | 768 | 0.99976 | not built | 331 MB | — |

### Decoder Models (Q8_0 and Q4_K in Ollama)

| Model | Arch | Dim | Q8_0 Size | Q4_K Size | L2-Norm | Diversity |
|-------|------|-----|-----------|-----------|---------|-----------|
| qwen3-embed-0.6b | Qwen3 | 1024 | 610 MB | 300 MB | 1.000 | 0.599 |
| octen-0.6b | Qwen3 | 1024 | 610 MB | 400 MB | 1.000 | 0.649 |
| f2llm-v2-0.6b | Qwen3 | 1024 | 610 MB | 400 MB | 1.000 | 0.711 |
| harrier-0.6b | Qwen3 | 1024 | 610 MB | 400 MB | 1.000 | 0.504 |
| harrier-270m | Gemma3 | 640 | 287 MB | 239 MB | 1.000 | 0.922 |
| jina-v5-nano | Qwen3 | 768 | 222 MB | 168 MB | 1.000 | 0.237 |
| jina-v5-small | Qwen3 | 1024 | 610 MB | 400 MB | 1.000 | 0.746 |

All 13 Ollama-verified Q4_K models: L2-normalized, semantically correct embeddings.
Diversity = 1 - avg cosine similarity between 4 different test texts (higher = better discrimination).

## GPU Inference (CUDA)

Tested on NVIDIA RTX A1000 Laptop GPU (4GB VRAM), via HTTP server.

| Model | Quant | Avg (ms) | Texts/s | Batch (10) |
|-------|-------|----------|---------|------------|
| all-MiniLM-L6-v2 | F32 | 7.4 | 135 | 211/s |

GPU inference **matches HuggingFace PyTorch** (10.6ms vs 10.8ms) and
**beats fastembed ONNX** (10.6ms vs 13.4ms). Both HF and CrispEmbed use
CUDA on this hardware. The ggml_backend_sched dispatcher offloads
matmul, flash attention, and norm ops to CUDA.

True batched encoding: single graph with 4D flash attention for B texts.
Batch mode (10 texts): 190-211 texts/s on CUDA. HF gets 347/s via
PyTorch's native batch parallelism (more mature GPU batching).

## CPU Batch Mode

| Model | Batch Latency | Per-text | Texts/s |
|-------|--------------|----------|---------|
| all-MiniLM-L6-v2 | 114ms | 11.4ms | 88 |

Optimizations: graph caching, flash attention (fused QKV), buffer reuse,
sorted batch processing (group by token count for graph cache hits).

**True single-graph batching for bidirectional encoders (2026-07, opt-in).** The
default path encodes each text in its own graph. Two fused batch paths are available
for absolute-position encoders (BERT/XLM-R/MiniLM/BGE/E5), both bit-parity with
per-sequence encoding (cos ≥ 0.9999):

| Path | Env | Attention | Notes |
|------|-----|-----------|-------|
| Packed block-diagonal | `CRISPEMBED_ENCODER_PACKED=1` | O(T_total²) | one graph, block-diagonal mask; token-budget grouped (`CRISPEMBED_ENCODER_PACK_MAXTOK`, def 384). Size/backend dependent |
| Rectangular 4D per-item | `CRISPEMBED_ENCODER_4D=1` | O(B·T²) | separate 4D items + per-item pad mask; length-sorted chunks (`CRISPEMBED_ENCODER_4D_GROUP`, def 32) |

The 4D path is **consistently faster than both sequential and packed** (≈1.2×–1.5× at
batch 8/32/128 of short texts, on M1 CPU) and is the recommended path; it stays opt-in
pending a real-Metal A/B (measurements above are CPU-only). See PLAN.md § C3.

## Comparison with HuggingFace and fastembed (ONNX)

Single-text latency, same hardware (CPU, 4 threads).

| Model | CrispEmbed | HF PyTorch | fastembed ONNX | vs HF | vs ONNX |
|-------|-----------|------------|----------------|-------|---------|
| MiniLM-L6-v2 | **15.5ms** | 54ms | 29.5ms | **3.5x faster** | **1.9x faster** |
| gte-small | **30ms** | 79ms | -- | **2.6x faster** | -- |
| arctic-embed-xs | **15.5ms** | -- | 4.9ms | -- | 0.32x |

Optimizations: graph caching, flash attention, pre-merged QKV weights, buffer reuse.

CrispEmbed is **1.9-3.5x faster than HF PyTorch** and **1.9x faster than fastembed ONNX**
for MiniLM on pure CPU. Fastembed ONNX is 3x faster for arctic-embed-xs due to ORT's
Level3 graph JIT compilation (operator fusion, fused LayerNorm, layout optimization).
We apply QKV weight fusion and flash attention but cannot match ORT's runtime compilation.

Key advantages:
- No Python runtime overhead (direct C++ inference)
- No ONNX runtime dependency
- Graph + work buffer reuse across calls
- ~20MB binary vs ~500MB Python + ONNX environment

## Model Sizes

| Model | F32 | Q8_0 | Q4_K | Q8_0 ratio |
|-------|-----|------|------|------------|
| all-MiniLM-L6-v2 | 87 MB | 24 MB | 19 MB | 3.6x |
| gte-small | 128 MB | 35 MB | 25 MB | 3.7x |
| arctic-embed-xs | 87 MB | 24 MB | 19 MB | 3.6x |
| multilingual-e5-small | 453 MB | 123 MB | 113 MB | 3.7x |
| pixie-rune-v1 | 2.2 GB | 580 MB | 436 MB | 3.7x |
| arctic-embed-l-v2 | 2.2 GB | 580 MB | 436 MB | 3.7x |
| granite-embedding-97m-r2 | 362 MB (F16) | 106 MB | not built | 3.5x |
| granite-embedding-311m-r2 | 1.1 GB (F16) | 331 MB | not built | 3.5x |
| octen-0.6b | 1.6 GB | 607 MB | 397 MB | 2.7x |
| f2llm-v2-0.6b | 1.6 GB | 607 MB | 397 MB | 2.7x |
| jina-v5-nano | 585 MB | 219 MB | 164 MB | 2.7x |
| jina-v5-small | 1.6 GB | 607 MB | 397 MB | 2.7x |
| harrier-0.6b | 1.6 GB | 607 MB | 397 MB | 2.7x |
| harrier-270m | 741 MB | 279 MB | 231 MB | 2.7x |
| qwen3-embed-0.6b | 1.6 GB | 607 MB | 291 MB | 2.7x |

## Quantization Quality

Cosine similarity between F32 and quantized models (1.0 = identical).

| Model | Q8_0 | Q4_K |
|-------|------|------|
| all-MiniLM-L6-v2 | 0.9995 | 0.97 |
| gte-small | 0.9998 | 0.99 |
| arctic-embed-xs | 0.9999 | 0.99 |
| multilingual-e5-small | 0.9999 | 0.99 |
| pixie-rune-v1 | 0.9991 | 0.95 |
| arctic-embed-l-v2 | 0.9989 | 0.95 |
| granite-embedding-97m-r2 | 0.99958 | not built |
| granite-embedding-311m-r2 | 0.99976 | not built |
| octen-0.6b | 0.9995 | 0.97 |
| harrier-0.6b | 0.9999 | 0.99 |
| harrier-270m | 0.9998 | 0.99 |
| qwen3-embed-0.6b | 0.9996 | 0.97 |

| all-mpnet-base-v2 | 0.9998 | 0.99 |
| nomic-embed-text-v1.5 | 0.9994 | -- |
| gte-modernbert-base | 0.9999 | -- |
| bge-small-en-v1.5 | 0.9999 | 0.99 |
| bge-base-en-v1.5 | 0.9999 | 0.99 |
| bge-large-en-v1.5 | 0.9999 | 0.99 |
| all-MiniLM-L12-v2 | 0.9999 | 0.99 |
| mxbai-embed-large-v1 | 1.0000 | 0.99 |
| snowflake-arctic-embed-m | 0.9999 | 0.99 |
| snowflake-arctic-embed-l | 0.9999 | 0.99 |

Q8_0: all > 0.995. Q4_K: most > 0.95.

## BLAS Acceleration

OpenBLAS 0.3.26, Intel Xeon Skylake, 4 threads.

| Model | Quant | no-BLAS | BLAS | Speedup |
|-------|-------|---------|------|---------|
| gte-small | F32 | 114ms | 123ms | 0.9x |
| gte-small | Q8_0 | 116ms | 116ms | 1.0x |
| octen-0.6b | Q8_0 | 422ms | 410ms | 1.0x |

BLAS provides minimal benefit because quantized kernels use ggml's SIMD paths.
Use Q8_0 for CPU speed, GPU (CUDA/Vulkan) for maximum throughput.

## RAG Retrieval Quality

Retrieval quality on synthetic IR dataset (50 documents, 15 queries, graded relevance).
Model: all-MiniLM-L6-v2. Hardware: Intel Xeon Skylake, 4 threads, CPU-only.

| Engine | Model | MRR@10 | NDCG@10 | Recall@10 | Recall@100 | Time |
|--------|-------|--------|---------|-----------|------------|------|
| CrispEmbed F32 | all-MiniLM-L6-v2 | 1.0000 | 0.7846 | 0.7556 | 1.0000 | 0.63s |
| CrispEmbed F32 | bge-small-en-v1.5 | 1.0000 | 0.7470 | 0.6889 | 1.0000 | 3.19s |
| CrispEmbed Q8_0 | bge-small-en-v1.5 | 1.0000 | 0.7470 | 0.6889 | 1.0000 | 3.00s |

MRR@10 = 1.0: the most relevant document is always ranked first.
Recall@100 = 1.0: all relevant documents found within top-100.

**Key finding**: GGUF F32 embeddings produce identical retrieval quality to
HuggingFace (both are bit-identical, cos >= 0.999). Q8_0 quantization
(cos >= 0.995) should produce negligible retrieval quality degradation.

## Bi-Encoder Reranking

Bi-encoder reranking uses cosine similarity of L2-normalized embeddings.
CrispEmbed's `rerank_biencoder()` encodes query + all documents in a single
batch call, then computes dot products.

Example (all-MiniLM-L6-v2, query: "What is machine learning?"):

| Document | Score |
|----------|-------|
| Machine learning is a subset of artificial intelligence. | 0.7124 |
| Neural networks learn patterns from training data. | 0.5897 |
| The weather in Paris is mild in spring. | 0.0153 |

Correct ranking with clear separation between relevant and irrelevant docs.

### One prefix for everything versus a prefix by role (14 December 2026)

The CLI's `--biencoder` used to put the automatic query prefix in front of the
documents too. Now documents get the model's passage prefix, or none.
BEIR SciFact test split, 300 queries over all 5,183 documents, Q8_0 models,
v0.17.21 release binary on an Apple Silicon Mac (Metal), prefixes given with
`--prefix`:

| Model | Documents get | nDCG@10 | MRR@10 | Top-1 |
|-------|---------------|---------|--------|-------|
| multilingual-e5-small | query prefix (before) | 0.6772 | 0.6452 | 169 |
| multilingual-e5-small | passage prefix (after) | 0.6777 | 0.6460 | 167 |
| bge-small-en-v1.5 | query prefix (before) | 0.7113 | 0.6754 | 178 |
| bge-small-en-v1.5 | no prefix (after) | 0.7138 | 0.6835 | 182 |

E5 is level and BGE slightly better. These are small differences on one
dataset, with no significance test. The new scoring follows the model cards;
`CRISPEMBED_BIENCODER_ROLES=0` restores the old one. Scores change with it, so
check any fixed score threshold.

### Nomic Embed v2 with and without its prefixes (14 December 2026)

`nomic-v2-moe-*.gguf` passed as a file got no automatic prefix, while the same
model by its registry name did. Both now get the model card's prefixes
(`search_query: `, `search_document: `). BEIR test splits over all documents,
v0.17.21 release binary on an Apple Silicon Mac (Metal), nDCG@10:

| Dataset | File | No prefix (before) | Prefixes by role | Difference (95% interval) |
|---------|------|--------------------|------------------|---------------------------|
| SciFact (300 queries, 5,183 docs) | IQ4_XS | 0.7370 | 0.7234 | -0.0136 (not computed) |
| SciFact | Q8_0 | 0.7355 | 0.7299 | -0.0055 (-0.0212 to +0.0097) |
| NFCorpus (323 queries, 3,633 docs) | Q8_0 | 0.3465 | 0.3476 | +0.0012 (-0.0063 to +0.0091) |

The prefixes bring no measurable gain here, and SciFact with IQ4_XS is lower
with them. They are on because name and file must give the same vectors. Both
datasets are English. Vectors made from a file without a prefix do not match the new
ones: rebuild the index, or set `CRISPEMBED_NOMIC_V2_PREFIX=0`.

## Feature Parity with fastembed-rs

| Feature | CrispEmbed | fastembed-rs | Winner |
|---------|-----------|-------------|--------|
| Single-text latency (MiniLM, M1 Metal) | 3.6 ms | 3.8 ms | CrispEmbed |
| Batch throughput (10 texts, M1 Metal) | 787 t/s | 528 t/s | CrispEmbed |
| Binary size | ~20 MB | ~500 MB (ONNX) | CrispEmbed |
| Quantization quality (Q8_0) | cos > 0.995 | INT8 varies | CrispEmbed |
| Model count (embedding) | 37 | 49 | fastembed-rs |
| Model count (reranker) | 7 | 20 | fastembed-rs |
| Sparse retrieval | BGE-M3 + SPLADE | SPLADE + BGE-M3 | Tie |
| ColBERT multi-vector | Yes | No | CrispEmbed |
| Image embedding | SigLIP + BidirLM-Omni | 5 models | Tie |
| Prompt prefix | Yes | Yes | Tie |
| Bi-encoder reranking | Yes | Yes | Tie |
| GPU backends | CUDA/Metal/Vulkan | ONNX EP | Tie |

## Notes

- CrispEmbed uses ggml inference with SIMD-optimized quantized matmul
- Graph and work buffers are reused across calls (3.2x throughput improvement)
- When built with CUDA/Vulkan/Metal, `ggml_backend_sched` auto-dispatches to GPU
- Decoder models (Qwen3/Gemma3) are 10-15x slower than encoders (28 layers vs 6)
- Server mode eliminates model loading overhead (~100-300ms per cold start)
- Prompt prefix adds negligible overhead (string concatenation before tokenization)
- Bi-encoder reranking cost = 1 batch encode + N dot products (O(N*dim) after encode)

## Latency Benchmark (Intel Xeon Skylake, CPU, 4 threads)

Single-text and batch (10 texts) encoding latency via Python ctypes wrapper.

| Model | Dim | Single (ms) | Batch 10 (ms) | Texts/s |
|-------|-----|------------|---------------|---------|
| all-MiniLM-L6-v2 | 384 | 12.7 | 48.8 | 205 |
| bge-small-en-v1.5 | 384 | 34.5 | 537.3 | 19 |
| all-MiniLM-L12-v2 | 384 | 443.0 | 239.0 | 42 |
| bge-base-en-v1.5 | 768 | 124.4 | 543.4 | 18 |
| all-mpnet-base-v2 | 768 | 66.4 | 292.9 | 34 |
| nomic-embed-text-v1.5 | 768 | 88.9 | 310.2 | 32 |

MiniLM-L6 is fastest (6.4ms single). NomicBERT is efficient for its size
(768d in 41.4ms). Batch throughput varies due to model size and graph complexity.

## Head-to-Head: CrispEmbed vs FastEmbed (ONNX)

Same models, same texts, same hardware (Intel Xeon, 4 threads, CPU-only).

| Model | Engine | Single (ms) | Batch 10 (ms) | Texts/s |
|-------|--------|------------|---------------|---------|
| all-MiniLM-L6-v2 | **CrispEmbed** | **6.4** | **23.6** | **424** |
| all-MiniLM-L6-v2 | FastEmbed | 60.8 | 255.9 | 39 |
| bge-small-en-v1.5 | CrispEmbed | 14.7 | 55.4 | 181 |
| bge-small-en-v1.5 | **FastEmbed** | **8.4** | **41.2** | **243** |
| snowflake-arctic-embed-m | CrispEmbed | 40.1 | **126.5** | **79** |
| snowflake-arctic-embed-m | FastEmbed | **33.3** | 127.5 | 78 |
| all-mpnet-base-v2 | CrispEmbed | 31.2 | 138.7 | 72 |
| nomic-embed-text-v1.5 | CrispEmbed | 41.4 | 150.6 | 66 |

**CrispEmbed vs FastEmbed**: CrispEmbed is **9.5x faster** on MiniLM-L6 (our most
optimized model: QKV fusion + flash attention + graph caching). On 12-layer models
(BGE-small, Arctic-M), FastEmbed's ONNX Runtime graph optimization (Level3 JIT,
operator fusion) gives it a slight edge. On Arctic-M batch, they're tied.

**Cosine similarity**: CrispEmbed vs FastEmbed cos=0.999999-1.000000 on all models.

## Per-Step Benchmark Instrumentation

Every runtime in CrispEmbed has opt-in per-step timing controlled by environment
variables. Set `CRISPEMBED_<MODULE>_BENCH=1` to get `[module-bench]` lines on
stderr showing millisecond timing for each processing phase (preprocess, encoder,
decoder, postprocess, per-tile, per-decode-step, total).

Zero overhead when unset — the flag is read once at init and stored as a bool.

| Category | Env vars |
|---|---|
| Embedding | `CRISPEMBED_CRISPEMBED_BENCH`, `VIT_EMBED`, `CNN_EMBED`, `CLIP_TEXT`, `LFM2_EMBED`, `DECODER_EMBED` |
| OCR detect | `CRISPEMBED_OCR_DETECT_BENCH`, `LAYOUT_DETECT`, `SURYA_DET`, `CC_DETECT` |
| OCR recognize | `CRISPEMBED_PARSEQ_BENCH`, `BTTR`, `HMER`, `POSFORMER`, `TESSERACT`, `PIX2STRUCT`, `MIXTEX`, `MATH_OCR`, `PPFN`, `PPFN_L` |
| VLM/LLM OCR | `CRISPEMBED_QWEN2VL_BENCH`, `GOT_OCR`, `GLM_OCR`, `GRANITE_OCR`, `INTERNVL2`, `DEEPSEEK_OCR2`, `LIGHTONOCR`, `SMOLDOCLING` |
| Super-resolution | `CRISPEMBED_ESRGAN_BENCH`, `DAT_SR`, `HAT_SR`, `PAN_SR`, `SAFMN_SR`, `SWINIR_SR`, `TBSRN_SR`, `TEXT_SR` |
| Denoise/restore | `CRISPEMBED_NAFNET_BENCH`, `SCUNET`, `RESTORMER`, `INSTRUCTIR`, `ADAIR` |
| NER/KIE | `CRISPEMBED_GLINER_BENCH`, `BERT_NER`, `LILT_KIE` |
| Pipeline | `CRISPEMBED_OCR_PIPELINE_BENCH`, `OCR_ORCH`, `KIE_PIPELINE`, `SCAN_CLEANUP`, `TABLE_PARSE` |
| Misc | `CRISPEMBED_PCS_BENCH`, `FIREREDPUNC`, `BIDIRLM_AUDIO`, `BIDIRLM_VISION`, `FACE_ALIGN`, `DEWARP`, `TPS_LOCNET` |

Example:
```
CRISPEMBED_PARSEQ_BENCH=1 ./crispembed-cli ocr image.png
# [parseq-bench] preprocess: 0.3 ms
# [parseq-bench] encoder graph (12 layers): 4.2 ms
# [parseq-bench] decoder CA K/V precompute: 0.1 ms
# [parseq-bench] decoder total (5 steps): 1.8 ms
# [parseq-bench] total: 6.4 ms
```

---

## Runtime Optimization Audit (June 2026)

Full line-by-line code review of all ~57K lines of C++ across 60+ runtime files.
Covers every runtime in the codebase: what optimizations are already in place,
and where the biggest opportunities remain.

### Methodology

Every `.cpp` and `.h` file in `src/` was read in full. Findings are grouped by
runtime category. "Existing" means the optimization is already implemented;
"Missing" means there is a concrete opportunity for improvement.

---

### 1. Core Shared Infrastructure (`src/core/`)

**Files**: `cpu_ops.h` (292L), `vlm_attention.h` (222L), `bpe.h` (218L),
`gguf_loader.cpp/.h` (487L), `mel.cpp/.h` (416L)

#### Already optimized

| Technique | Where | Notes |
|-----------|-------|-------|
| Memory-mapped model loading | `gguf_loader.cpp` | `mmap`/`MapViewOfFile`, zero-copy weight access |
| Double-precision accumulator | `cpu_ops.h` LayerNorm/RMSNorm | Prevents float cancellation on long vectors |
| GPU-safe dequantization | `cpu_ops.h` `to_f32()` | Uses `ggml_backend_tensor_get`, works for Metal/CUDA tensors |
| Quantized weight support | `cpu_ops.h` `to_f32()` | Handles F32/F16/Q4/Q8 via `ggml_get_type_traits()->to_float` |
| In-place activations | `cpu_ops.h` | `silu_inplace`, `hardswish_inplace`, `relu6_inplace` |
| Numerically-stable softmax | `cpu_ops.h` | Max-subtract before `expf` |
| GQA support | `vlm_attention.h` | `kv_repeat = n_heads / n_kv_heads` reduces KV memory |
| Lazy byte_encoder table | `bpe.h` | Built once, cached in static |
| Two-pass GGUF loading | `gguf_loader.cpp` | Metadata pass is no-alloc |
| Mel spectrogram parameterization | `mel.cpp` | Single code path for 9 audio models |

#### Opportunities

| Priority | Location | Issue | Impact |
|----------|----------|-------|--------|
| **P0** | `cpu_ops.h` `linear_cpu` | No SIMD — naive scalar matmul O(N*M) | 4-8x with AVX2/NEON |
| **P0** | `cpu_ops.h` `linear_cpu` (tensor overload) | Re-dequantizes full weight matrix every call — no caching | Eliminates thousands of redundant alloc+dequant per decode |
| **P1** | `vlm_attention.h` `apply_rope` | `powf`/`cosf`/`sinf` computed per-element; no frequency table precomputation | 3-5x on RoPE-heavy models |
| **P1** | `mel.cpp` mel projection | Naive triple-loop matmul (T*128*201 ≈ 38M scalar MACs) | 10-20x with SIMD/BLAS |
| **P1** | `cpu_ops.h` `conv2d_cpu` | 6-nested scalar loops, no im2col or tiling | 5-10x with im2col+GEMM |
| **P2** | `vlm_attention.h` `gqa_attn_step` | `std::vector<float> scores(n_kv)` allocated per-head inside loop | Remove per-head allocation churn |
| **P2** | `vlm_attention.h` `swiglu_ffn` | Allocates two intermediate_dim vectors every call | Pre-allocate once |
| **P2** | `mel.cpp` STFT loop | Each frame's FFT is independent — no OpenMP parallelism | Linear speedup with core count |
| **P2** | `gguf_loader.cpp` mmap | No `madvise(MADV_SEQUENTIAL)` hint | Better kernel readahead on cold loads |
| **P3** | `gguf_loader.h` tensor map | `std::map` instead of `std::unordered_map` | ~2-5x faster tensor lookups |
| **P3** | `bpe.h` BPE merge loop | O(N^2) in symbol count; `vector::erase` from middle | Priority queue → O(N log N) |
| **P3** | `cpu_ops.h` `layernorm2d_cpu` | Iterates `(y, x, c)` but accesses stride-H*W — cache-hostile | NHWC layout or transpose |

---

### 2. VLM OCR Runtimes (Vision-Language Models)

**Files**: `qwen2vl_ocr` (2432L), `deepseek_ocr2` (1719L), `internvl2_ocr` (1715L),
`granite_vision_ocr` (614L), `got_ocr` (1455L), `glm_ocr` (1216L),
`lightonocr` (1365L), `smoldocling_ocr` (1011L), `pix2struct` (690L)

#### Optimization maturity ranking

> **REFRESH 2026-07-20 (code-verified):** every VLM decoder below now DEFAULTS to a
> ggml F16-KV GPU decode path; the `core_vlm` CPU-scalar decode survives only as a
> gated fallback (`CRISPEMBED_*_SCALAR` / `use_ggml` guards). The pre-refresh columns
> claiming "F32 CPU vectors" / "CPU scalar (core_vlm)" / "no KV cache" for
> qwen2vl/smoldocling/granite/pix2struct were STALE. Corrected:

| Rank | Runtime | LLM decode (default) | KV cache | GPU |
|------|---------|----------------------|----------|-----|
| 1 | **internvl2_ocr** | ggml flash_attn | F16 ggml tensor (zero-copy) | Yes |
| 2 | **glm_ocr** | ggml flash_attn (monolithic) | F16 ggml tensor | Yes |
| 3 | **got_ocr** | ggml flash_attn | F16 ggml tensor | Yes |
| 4 | **qwen2vl_ocr** | ggml + `build_decode_step_graph` | **F16 ggml backend** (`alloc_kv_cache`) | Yes |
| 5 | **lightonocr** | ggml flash_attn | F16 ggml persistent (`ggml_cpy`) | Yes |
| 6 | **deepseek_ocr2** | ggml per-layer graphs (default); persistent single-graph decode implemented but **opt-in** `DS2_FAST_DECODE=1` — measured NO win 2026-08-05, see the T14 section | **F32** default (`alloc_ds_kv_cache`); F16 opt-in `DS2_KV_F16=1` | Yes |
| 7 | **smoldocling_ocr** | `sd_run_llm_body` ggml (default; `use_ggml`) | **F16 ggml backend**; core_vlm = fallback | Yes |
| 8 | **granite_vision_ocr** | `gv_run_llm_body` ggml (default; diff cos 0.9999) | **F16 ggml backend**; core_vlm = opt-out | Yes |
| 9 | **pix2struct** | CPU scalar + DequantCache | KV cache (Phase 2) — CPU, GPU port low-priority | No |

#### Already optimized (best practices found in at least one runtime)

| Technique | Where | Notes |
|-----------|-------|-------|
| Flash attention (`ggml_flash_attn_ext`) | internvl2, glm, got, lightonocr, smoldocling (vision) | Fused Q@K+softmax+V in single op |
| F16 KV cache in ggml tensors | internvl2, glm, got, lightonocr | Zero-copy view+cpy writes, halves memory |
| Prefill/decode separation | qwen2vl, internvl2, deepseek, got, glm, lightonocr | Full-sequence prefill, single-token decode |
| Fused QKV projection | qwen2vl | Single matmul for Q/K/V |
| `ggml_backend_sched` GPU dispatch | qwen2vl, internvl2, deepseek, got, glm | Automatic CPU/GPU placement |
| Precomputed RoPE tables | qwen2vl (2D), got, lightonocr (2D) | Host-side cos/sin computed once |
| Monolithic vision graph | glm, lightonocr | All layers in single graph (vs per-layer rebuild) |
| Skip logits during prefill | smoldocling | Skips V-sized LM head matmul for non-last tokens |
| Lazy expert dequant (MoE) | deepseek | Only dequantizes selected experts |
| Multi-threaded MoE dispatch | deepseek | Token-parallel expert evaluation |
| Periodic wbufs.clear() | smoldocling | Prevents unbounded dequant buffer growth |

#### Opportunities

| Priority | Issue | Affected runtimes | Impact |
|----------|-------|-------------------|--------|
| ~~**P0**~~ DONE | ~~Adopt F16 ggml KV cache (internvl2 pattern)~~ **— landed; all VLM decoders default to ggml F16-KV GPU decode (verified 2026-07-20, see maturity table)** | qwen2vl, deepseek, smoldocling, granite | Eliminates O(seq_len) per-step re-upload; halves memory |
| **P0** | Use `ggml_flash_attn_ext` for LLM decode | qwen2vl, deepseek | qwen2vl uses manual Q@K+softmax+V; deepseek uses per-layer graphs |
| **P0** | Move granite to ggml graphs | granite_vision_ocr | Entire engine is CPU-scalar — 10-50x potential speedup |
| **P0** | Implement batched prefill for smoldocling/granite | smoldocling, granite | Token-at-a-time through 30-40 LLM layers is catastrophic |
| **P0** | Move pix2struct to ggml graphs + add KV cache | pix2struct | Fully scalar, no KV cache, O(T^2) recompute per step |
| **P1** | Patch embedding conv → ggml matmul | ALL 9 runtimes | Every runtime uses scalar 6-deep nested loops |
| **P1** | Move deepseek Qwen2 encoder to ggml | deepseek_ocr2 | 24-layer bidirectional transformer entirely CPU-scalar |
| **P1** | Single multi-layer LLM graph (vs per-layer) | deepseek | 12 graph builds per decode token |
| **P1** | Cache dequantized weights | qwen2vl, deepseek, lightonocr, got, smoldocling, granite | `to_f32()` re-dequantizes same weights every call |
| **P1** | Scalar CPU downsample/merger → ggml | glm, got | Conv+matmul neck/projector still scalar |
| **P2** | InternVl2: native GQA in flash_attn (skip ggml_repeat) | internvl2 | Avoids duplicating KV heads before attention |
| **P2** | Vision tiles: batch multiple tiles in one graph | internvl2 | Currently sequential per-tile graph allocation |
| **P2** | Token embed via direct read (not mini-graph) | qwen2vl | Building a full ggml graph for one `ggml_get_rows` |
| **P2** | Decode graph reuse (not rebuild per step) | deepseek | Graph structure is identical across steps |
| **P2** | Windowed attention in qwen2vl vision | qwen2vl | window_size=112 declared but unused in graph |
| **P3** | LM head on CPU → ggml for deepseek final norm+head | deepseek | (D=1280, V=129280) scalar matmul for lm_head |
| **P3** | F32 causal mask → F16 | qwen2vl | internvl2 already uses F16 mask |

---

### 3. Math/Formula OCR Runtimes

**Files**: `math_ocr` (1241L), `mixtex_ocr` (1198L), `bttr_ocr` (1134L),
`hmer_ocr` (1013L), `posformer_ocr` (946L), `ppformulanet_ocr` (944L),
`ppformulanet_l_ocr` (1474L)

#### Encoder optimization ranking

| Rank | Runtime | Encoder type | Approach |
|------|---------|-------------|----------|
| 1 | **ppformulanet_l_ocr** | SAM-ViT | ggml graph, batched windows, precomputed RPE |
| 2 | **math_ocr** | DeiT | ggml graph |
| 3 | **ppformulanet_ocr** | HGNetv2 (CNN) | Scalar CPU with shared `core/cpu_ops.h` helpers |
| 4 | **mixtex_ocr** | Swin-Tiny | Scalar CPU with shared helpers |
| 5 | **bttr_ocr** | DenseNet | Scalar CPU with duplicated local helpers |
| 5 | **posformer_ocr** | DenseNet | Scalar CPU with duplicated local helpers |
| 5 | **hmer_ocr** | DenseNet-121 | Scalar CPU with duplicated local helpers |

#### Already optimized

| Technique | Where | Notes |
|-----------|-------|-------|
| ggml graph encoder (SIMD matmuls) | ppformulanet_l, math_ocr | Vision layers computed via ggml graphs |
| Batched windows in ggml graph | ppformulanet_l | All 16 windows processed in parallel |
| Precomputed RPE lookup tables at init | ppformulanet_l | `get_rel_pos()` done once, stored per-layer |
| Cross-attention K/V pre-computation | ALL 7 runtimes | Projected once from encoder output before decode loop |
| Self-attention KV cache | ALL except hmer (GRU) | Per-layer growing cache for autoregressive decoding |
| Dequant cache | math_ocr, bttr, hmer, posformer | Avoids redundant F16→F32 conversion |
| Pre-cached embeddings before decode loop | math_ocr | Token + position tables dequantized once |
| Folded BatchNorm | hmer | BN params pre-folded into conv weights |
| Beam search | bttr_ocr | Full beam search with length normalization |
| Bilinear image resize | bttr, hmer, posformer | Higher quality than nearest-neighbor |
| GELU as tanh approximation | ppformulanet | Avoids expensive `erf()` |

#### Opportunities

| Priority | Issue | Affected runtimes | Impact |
|----------|-------|-------------------|--------|
| **P0** | DenseNet encoder → ggml graphs or im2col+GEMM | bttr, posformer, hmer | All convolutions are 7-nested-loop scalar — dominates runtime |
| **P0** | Swin encoder → ggml graphs | mixtex | 12500-token window attention is scalar O(N^2*D) per window |
| **P0** | HGNetv2 CNN encoder → ggml | ppformulanet | 57M-param CNN at 384x384 via scalar `conv2d_cpu` |
| **P1** | Add beam search | mixtex, math_ocr, hmer, posformer, ppformulanet, ppformulanet_l | Only bttr has it; beam width=3 helps math OCR accuracy significantly |
| **P1** | Migrate duplicated helpers to `core/cpu_ops.h` | bttr, hmer, posformer | ~300 lines of duplicated conv2d/relu/layernorm/linear in each |
| **P1** | Cache dequantized weights at init | mixtex, ppformulanet, ppformulanet_l | `to_f32()` called per-block per-call, same weights every time |
| **P1** | ppformulanet_l: scalar decoder → ggml | ppformulanet_l | Encoder is ggml-optimized but 8-layer D=512 decoder is still scalar |
| **P2** | Pre-compute attention masks (shifted windows) | mixtex | Recomputed from scratch per block — deterministic for fixed dims |
| **P2** | Pre-compute 2D positional encoding | bttr, posformer | sinf/cosf/powf recomputed every inference call |
| **P2** | ggml context reuse across layers | ppformulanet_l | New 8MB context allocated and freed for each of 12 layers |
| **P2** | Global dequant cache → per-context | math_ocr | Global static `unordered_map` is thread-unsafe |
| **P2** | Nearest-neighbor → bilinear resize | math_ocr, mixtex, ppformulanet, ppformulanet_l | 4 of 7 runtimes use nearest-neighbor |
| **P3** | bttr beam search: top-K selection instead of full sort | bttr | O(V*beam_width) candidates created then sorted |
| **P3** | hmer coverage conv per step | hmer | conv2d(256,256,3x3) per decoder step — expensive attention mechanism |

---

### 4. Embedding & NER Runtimes

**Files**: `decoder_embed` (1638L), `vit_embed` (674L), `clip_text_embed` (433L),
`cnn_embed` (1323L), `lfm2_embed` (722L), `bert_ner` (321L), `gliner_ner` (1703L),
`lilt_kie` (676L), `fireredpunc` (802L), `bidirlm_vision` (692L), `bidirlm_audio` (129L)

#### Already optimized

| Technique | Where | Notes |
|-----------|-------|-------|
| Flash attention | vit_embed, clip_text, lfm2_embed, gliner_ner (GQA), fireredpunc, decoder_embed (batch path) | `ggml_flash_attn_ext` |
| Fused QKV weights | vit_embed, bidirlm_vision | Q/K/V concatenated at load → single matmul |
| Batched encoding with prefix sharing | decoder_embed | Detects shared prefix, deduplicates (B-1)*P tokens |
| F16 attention mask | decoder_embed, clip_text | Halves mask memory |
| Fused soft_max_ext | decoder_embed (batch), bidirlm_vision | Scale + mask + softmax in one ggml op |
| BN folding at load | cnn_embed | BatchNorm params pre-folded into affine scale+shift |
| LoRA hot-swap | decoder_embed | CPU-side merge/unmerge with lazy base weight snapshot |
| Pre-cached BiLSTM weights | gliner_ner | Dequantized to F32 once at init |
| DeBERTa disentangled attention | gliner_ner | Full c2c + c2p + p2c implementation |
| Pre-computed bilinear position interpolation | bidirlm_vision | Corner indices + weights baked once per encode |
| Pre-computed 2D RoPE cos/sin | bidirlm_vision | Full tables on CPU, passed as graph inputs |
| Generic ONNX graph replayer | cnn_embed | Can replay arbitrary CNN topologies from metadata |
| `ggml_gallocr` reuse | lfm2_embed | Allocator stored on context, reused across calls |
| Gemma3 numerical stability | decoder_embed | RMSNorm output clamped to [-1000, 1000] for F16 safety |
| Delegates to CrispASR encoder | bidirlm_audio | Reuses existing optimized audio encoder |

#### Opportunities

| Priority | Issue | Affected runtimes | Impact |
|----------|-------|-------------------|--------|
| **P0** | No flash attention in single-text path | decoder_embed | Uses manual Q@K+softmax+V; only batch path uses flash_attn |
| **P1** | BiLSTM is fully scalar | gliner_ner | 4*512*1024 + 4*512*512 ≈ 3M MACs per timestep, no SIMD/BLAS |
| **P1** | Layer fusion matmuls are scalar | gliner_ner | [1024, 1024] output projection per token via scalar loops |
| **P1** | Graph rebuilt every call | ALL 11 runtimes | Graph structure is identical for same seq_len; should cache |
| **P1** | No flash attention | bidirlm_vision, lilt_kie | Manual Q@K+softmax+V despite amenable structure |
| **P2** | Fuse QKV in clip_text | clip_text_embed | 3 separate matmuls where 1 would suffice |
| **P2** | Scalar L2 normalization | decoder_embed, vit_embed, lfm2_embed, bidirlm_audio | Could use SIMD or ggml ops |
| **P2** | Scalar dense projection matmul | decoder_embed | Triple-nested scalar loop for post-pooling projection |
| **P2** | DeBERTa relative position expansion O(T^2*H) | gliner_ner | Creates [H, T*T] F32 tensor on CPU every call; T=200 → 117MB |
| **P2** | `ggml_gallocr` rebuilt per call | vit_embed, clip_text, cnn_embed, fireredpunc, gliner_ner, decoder_embed | Only lfm2_embed reuses the allocator |
| **P3** | No batched encode API | vit_embed, clip_text, lfm2_embed, bert_ner, gliner_ner, lilt_kie, fireredpunc | Single-input only |
| **P3** | Conv1D kernel cast every call | lfm2_embed | `ggml_cast` adds a graph node per invocation; pre-cast at load |
| **P3** | F32 attention mask | bidirlm_vision | F16 would halve the 20MB mask for 2304 tokens |
| **P3** | WordPiece re-tokenization for word counting | fireredpunc | Re-tokenizes each word to count subtokens; track during initial pass |

---

### 5. Super-Resolution & Image Restoration Runtimes

**Files**: `dat_sr` (1396L), `hat_sr` (945L), `swinir_sr` (695L), `esrgan_sr` (252L),
`safmn_sr` (438L), `pan_sr` (383L), `tbsrn_sr` (533L), `text_sr` (670L),
`nafnet_denoise` (564L), `scunet_denoise` (792L), `restormer` (749L),
`instructir` (469L), `adair` (944L)

#### Already optimized

| Technique | Where | Notes |
|-----------|-------|-------|
| Tiling with Hann-window overlap blending | dat_sr, hat_sr, swinir_sr, pan_sr, text_sr, restormer | Raised-cosine window prevents seam artifacts |
| Dequant cache | dat_sr | `dequant_cache` avoids re-dequantizing the same tensor |
| Ping-pong buffer reuse | esrgan_sr, nafnet, text_sr | Swap buf_a/buf_b to avoid allocation per layer |
| BatchNorm fusion at inference | dat_sr, tbsrn_sr | Pre-computed `scale = weight / sqrt(var+eps)` |
| GPU-safe tensor reads | 12 of 13 runtimes | `ggml_backend_tensor_get()` instead of `tensor->data` |
| Transposed attention (C×C not HW×HW) | restormer, adair | Efficient for high-resolution images |
| Scratch buffer reuse | safmn_sr, swinir_sr, tbsrn_sr, nafnet, text_sr | Pre-allocated tmp buffers passed to blocks |
| Bicubic upscale with Keys kernel | text_sr | Proper reconstruction filter |
| Single-tile fast path | dat_sr | Skips tiling overhead for small images |
| FORCE_CPU env var | Most runtimes | Debug override for backend selection |

#### Opportunities

| Priority | Issue | Affected runtimes | Impact |
|----------|-------|-------------------|--------|
| **P0** | No SIMD anywhere — all conv/linear/attention is scalar | ALL 13 runtimes | conv2d accounts for ~80% of compute; 5-10x with SIMD |
| **P0** | No weight dequant caching | 12 of 13 (all except dat_sr) | Re-dequant same weights per-block per-image |
| **P0** | Per-pixel vector allocations in scunet | scunet_denoise | `std::vector<float>` allocated per spatial position in LN and MLP — 100K+ heap allocs per Swin block |
| **P1** | No tiling support | esrgan, safmn, nafnet, scunet, instructir, adair | OOM or poor cache behavior for images >512px |
| **P1** | Batch linear/GEMM instead of per-token calls | dat_sr, swinir_sr, hat_sr, scunet | QKV as N separate `linear_cpu` calls → one GEMM |
| **P1** | Redundant CHW↔HWC layout conversions | dat_sr, hat_sr | 30-50 full-image transposes per forward pass |
| **P2** | Pre-compute attention masks and position biases | hat_sr, swinir_sr, dat_sr | Rebuilt per tile despite being deterministic for fixed size |
| **P2** | `ctx->get()` unbounded wbufs growth | hat_sr, swinir_sr, pan_sr, text_sr, nafnet, restormer, instructir, adair | Appends new dequantized vector every call, never reuses |
| **P2** | Fuse BatchNorm into conv weights at model load | dat_sr, tbsrn_sr | Currently applied as separate pass after conv |
| **P2** | instructir SCA weight dequant inside per-channel loop | instructir | Re-dequantizes entire weight matrix C times |
| **P3** | scunet conv_transpose2d scatter-add | scunet | Writes to output with random access — cache-unfriendly |
| **P3** | PE2D recomputed every SRB iteration | tbsrn_sr | `tbsrn_pe2d(64, ...)` called 5 times with identical params |
| **P3** | restormer rst_layernorm_bf computes variance twice | restormer | First sum-of-squares pass is dead work |
| **P3** | adair FFT zero-pads to next power of 2 | adair | 129→256, wastes ~2x compute; mixed-radix would help |

---

### 6. Detection, Pipelines & Utilities

**Files**: `layout_detect` (1872L), `surya_det` (1341L), `ocr_detect` (947L),
`parseq_ocr` (810L), `tesseract_lstm` (663L), `ocr_pipeline` (169L),
`ocr_orchestrator` (940L), `ocr_render` (600L), `table_parse` (393L),
`kie_pipeline` (316L), `cc_detect` (280L), `image_preprocess` (520L),
`classical_preproc` (690L), `face_align` (193L), `dewarp` (309L),
`scan_cleanup` (572L), `morph_fast` (312L), `tps_warp` + `tps_locnet` (508L),
`pdf_info` (739L), `pcs` (817L), `tokenizer*` (764L)

#### Already optimized

| Technique | Where | Notes |
|-----------|-------|-------|
| ggml graph for full backbone+encoder | layout_detect, ocr_detect | ResNet + FPN + attention all in one graph |
| ggml graph for ViT encoder | parseq_ocr | 12-layer ViT with flash_attn |
| ggml graph for XLM-RoBERTa | pcs | 12-layer encoder with flash_attn |
| Hybrid graph + scalar forward | surya_det | Stages 0-2 ggml graph, LiteMLA scalar |
| Flash attention | layout_detect (AIFI), parseq_ocr, pcs | `ggml_flash_attn_ext` where applicable |
| Dequant cache | parseq_ocr | Maps tensor data pointers to F32 buffers |
| All weights dequanted at load | tesseract_lstm | Zero runtime dequant cost |
| BN pre-folded into conv | surya_det | Eliminates BN arithmetic at runtime |
| Union-find with path compression | cc_detect | O(α(N)) CC labeling |
| 32-pixel word-level morphology | morph_fast | 32x throughput vs per-pixel ops |
| Integral images for Sauvola binarization | scan_cleanup, classical_preproc | O(1) per-pixel mean/variance |
| Separable bicubic resize with anti-aliasing | image_preprocess | Matches torchvision quality |
| `__builtin_popcount` for row sums | classical_preproc | Hardware-accelerated bit counting |
| partial_sort for top-K queries | layout_detect | Avoids full sort |
| `std::nth_element` for thresholds | surya_det | O(N) partial sort |
| Viterbi DP for SentencePiece | tokenizer_spm | Optimal segmentation |
| Convex hull + rotating calipers | ocr_detect | Min-area rotated rectangles |
| Lazy engine loading | ocr_orchestrator | Unused engines have zero overhead |
| Early exit for flat pages | dewarp | Skip warp if max_disp < 2px |
| DPI estimation via PDF metadata | ocr_orchestrator | Auto-selects SR tier |
| Pre-computed resampling weights | image_preprocess | Index + weight arrays built once per dimension |
| Gaussian elimination with partial pivoting | tps_warp | Robust TPS solve |
| Cross-attention K/V pre-computation | parseq_ocr | Computed once from encoder output |

#### Opportunities

| Priority | Issue | Affected runtimes | Impact |
|----------|-------|-------------------|--------|
| **P0** | Deformable cross-attention is CPU-scalar | layout_detect | 6-nested-loop bilinear sampling — dominates decoder runtime |
| **P1** | LSTM gates have no SIMD | tesseract_lstm | Hot inner dot-product loop is unvectorized |
| **P1** | LiteMLA attention is CPU-scalar | surya_det | O(N^2 * head_dim) scalar matmuls (stubbed graph path) |
| **P1** | Sequential region recognition | ocr_pipeline, table_parse | Each crop recognized individually — batch into single encoder pass |
| **P1** | Image loaded from disk multiple times | ocr_orchestrator | stbi_load called N times for N engine attempts on same image |
| **P1** | Cleaned image written to temp PNG then re-loaded | ocr_orchestrator | PNG encode/decode round-trip; pass pixel buffer directly |
| **P1** | min_pool/max_pool are O(K^2) per pixel | scan_cleanup | K=51 means ~2500 comparisons/pixel; deque-based sliding window → O(1) amortized |
| **P2** | Otsu threshold duplicated 6 times | table_parse, cc_detect, classical_preproc, scan_cleanup, dewarp | Extract to `core/` shared utility |
| **P2** | Per-step allocations in parseq AR decode | parseq_ocr | ~15 vectors allocated/freed per decode step × 26 steps |
| **P2** | TPS warp evaluates all N control points per pixel | tps_warp | Coarse grid + bilinear interpolation of displacement field |
| **P2** | No multithreading in pixel-level ops | image_preprocess, dewarp, scan_cleanup, face_align | All pixel loops single-threaded despite accepting n_threads |
| **P2** | BPE merge is O(N^2 * V) | tokenizer_bpe | Priority queue → O(N log V) |
| **P2** | Locnet weights re-dequantized every predict call | tps_locnet | Cache F32 weights at load time |
| **P2** | Hough voting O(edge_pixels * n_angles) | scan_cleanup | Quadratic for dense images |
| **P3** | WordPiece uses linear scan for longest match | tokenizer | Trie would be O(len) |
| **P3** | PDF parser loads entire file into memory | pdf_info | mmap would handle large PDFs |
| **P3** | Debug fprintf unconditionally in production | layout_detect, surya_det, ocr_detect | Should be gated behind verbosity level |
| **P3** | `std::vector<float>` return-by-value in hot paths | surya_det, parseq_ocr, face_align | Allocates and copies large buffers; use pre-allocated workspaces |

---

### Cross-Cutting Summary

#### What the codebase does well

1. **ggml graph acceleration** — The best runtimes (internvl2, glm_ocr, decoder_embed batch)
   use ggml compute graphs for all heavy math, getting SIMD-optimized matmuls and
   automatic GPU dispatch for free.

2. **Flash attention** — Used in 10+ runtimes for fused Q@K+softmax+V with proper scaling.

3. **Quantized model support** — Universal GGUF loading handles F32/F16/Q8_0/Q4_K
   transparently. Cosine similarity vs F32 is >0.995 for Q8_0 across all models.

4. **Memory-mapped weights** — `mmap`/`MapViewOfFile` in `gguf_loader.cpp` avoids
   copying multi-GB model files into userspace.

5. **KV cache** — Most autoregressive decoders implement proper KV caching with
   incremental append (best: internvl2's F16 ggml-resident zero-copy cache).

6. **Tiling with overlap blending** — SR/restoration runtimes handle arbitrary image
   sizes via overlapping tiles with Hann-window blending.

#### Top 10 highest-impact optimization opportunities

| # | Opportunity | Scope | Status |
|---|------------|-------|--------|
| 1 | **SIMD in `core/cpu_ops.h` helpers** | 30+ runtimes | **DONE** — `dot_product()` AVX2+FMA/NEON, 710 FMA instructions |
| 2 | **Dequantized weight caching** | ~40 runtimes | **DONE** — `DequantCache` in core; migrated smoldocling + granite |
| 3 | **Adopt F16 ggml KV cache** (internvl2 pattern) | 6 VLM decoders | Partial — pix2struct (F32 vector), lightonocr, granite, smoldocling, qwen2vl done |
| 4 | **Flash attention everywhere** | 5 runtimes | **DONE** (3/5) — decoder_embed, bidirlm_vision, pix2struct. lilt_kie incompatible (BiACM). deepseek pending. |
| 5 | **Move remaining scalar encoders to ggml graphs** | 7 encoders | **DONE** (pix2struct). DenseNet (bttr/posformer/hmer) and Swin (mixtex) remain. |
| 6 | **Batched prefill for VLM decoders** | smoldocling, granite | **DONE** — smoldocling F16 KV + batched prefill, granite projector+LLM graphs |
| 7 | **Graph caching** | All 60+ runtimes | Pending (architectural) |
| 8 | **Pre-compute RoPE frequency tables** | core_vlm users | **DONE** — `RoPEFreqTable`; migrated smoldocling + granite |
| 9 | **Batch linear → GEMM** in SR attention | 5 SR runtimes | **DONE** — dat_sr, swinir_sr, hat_sr, scunet, mixtex via `linear_batch_cpu` |
| 10 | **Eliminate per-step heap allocations** | 12 runtimes | **DONE** — pix2struct, bttr, posformer, hmer, math, parseq, mha_1q_cpu, vlm_attention, layernorm2d |
| 11 | **BPE tokenizer O(N²) → O(N log N)** | bpe.h + tokenizer_bpe | **DONE** — linked list + priority queue |
| 12 | **`std::unordered_map` for tensor lookup** | gguf_loader + 14 files | **DONE** — O(1) avg lookups |

#### Architectural recommendations

1. ~~Centralize dequant caching in `core/cpu_ops.h`~~ — **DONE**: `DequantCache` struct
   added. Migrated in smoldocling_ocr and granite_vision_ocr.

2. ~~Add SIMD to `linear_cpu` and `conv2d_cpu`~~ — **DONE** for `linear_cpu` (AVX2+FMA
   and NEON via `dot_product()`). `conv2d_cpu` still scalar (needs im2col restructure).

3. **Standardize KV cache on internvl2 pattern**: F16 ggml backend tensors with
   `ggml_view` + `ggml_cpy` writes. Port this to all VLM decoders.

4. **Migrate remaining duplicated helpers**: bttr, hmer, and posformer each have ~300
   lines of duplicated conv2d/relu/layernorm/linear. Migrate to `core/cpu_ops.h`.

5. **`ggml_gallocr` reuse** — DONE. Persistent gallocr on context for 7 engines
   (vit_embed, clip_text_embed, parseq_ocr, cnn_embed, ocr_detect, surya_det,
   layout_detect). LFM2 migrated to `ggml_backend_sched` + T-bucketing.

---

## Runtime Optimization Audit — Re-verification (2026-07-11)

Full re-sweep of the codebase against the June audit above. **Nearly every P0/P1
the June audit flagged has since been executed.** The tables above are retained
for history but are now stale: read this section for the current state. Findings
here were verified against current code (`git` HEAD), not carried from the doc.

### June-audit claims that are now WRONG (code has moved on)

| June claim | Current reality | Evidence |
|---|---|---|
| `conv2d_cpu` "still scalar / needs im2col restructure" (arch-rec #2) | Per-patch gather into a `thread_local` buffer + SIMD `dot_product` per output channel, with a hoisted interior-fast-path boundary check. Effectively single-patch im2col+SIMD. | `core/cpu_ops.h:345-400` |
| `mel.cpp` projection "naive triple-loop matmul" | `core_cpu::dot_product` fast path for the contiguous layout; scalar retained only for transposed/accumulator cases | `core/mel.cpp:116-117` |
| VLM decoders "F32 CPU KV re-uploaded each step / CPU-scalar" (qwen2vl, deepseek, smoldocling, granite, pix2struct) | Device-resident KV everywhere, but the F16 half of this claim was **WRONG for deepseek_ocr2** and is corrected 2026-08-05: its cache is device-resident **F32** by default (`alloc_ds_kv_cache`), F16 only under `DS2_KV_F16=1`. Its flash path is also opt-in (`DS_LLM_FLASH`), not the default. | qwen2vl_ocr.cpp:1091-1092,2412; deepseek_ocr2.cpp `alloc_ds_kv_cache`/`ds_kv_type`; granite_vision_ocr.cpp:626-627; smoldocling_ocr.cpp:685-686; pix2struct.cpp:347 |
| SR "No SIMD anywhere / no dequant caching 12-of-13 / no tiling" | 11/13 SR runtimes on ggml graphs; DequantCache fleet-wide (12 files); Hann-window tiling universal | esrgan_sr.cpp:362; instructir.cpp:164; scunet_denoise.cpp:327 |
| decoder_embed "no flash in single-text path" | Single-text path (B≤1) now calls `ggml_flash_attn_ext` | decoder_embed.cpp:1196,1421 |
| gliner "BiLSTM fully scalar" | Gate matmuls use `core_cpu::dot_product` (SIMD); only the per-timestep sequencing is inherent | gliner_ner.cpp:915-916 |
| tesseract "LSTM gates no SIMD" | SIMD via `core_cpu::dot_product` | tesseract_lstm.cpp:256-257 |
| Math-OCR scalar encoders (DenseNet bttr/hmer/posformer, HGNetv2 ppformulanet, Swin mixtex) | DenseNet/HGNetv2 → ggml graphs (default); mixtex projections on ggml (window attention still scalar — see gaps) | bttr/posformer/hmer/ppformulanet; mixtex_ocr.cpp:126 |

### Verified DONE since June (net-new work)

- **Device-resident KV cache** across the VLM decoder set; **persistent
  single decode graph** in math_ocr (TrOCR ~4×). **Correction 2026-08-05:** the
  claim that deepseek_ocr2 had a persistent single decode graph was wrong — it
  rebuilt 12 graphs per token until T14 built one, and the result was measured
  as no win and left opt-in (`DS2_FAST_DECODE=1`). Its KV is F32, not F16.
  Other VLM decoders (qwen2vl/granite/smoldocling) have device-resident KV but
  still rebuild the decode graph per step.
- **WebGPU/WASM tier** (OCR build): ~950 lines of authored WGSL kernels
  (LayerNorm, IM2COL/CONV_2D/POOL_2D/CONV_TRANSPOSE_2D/UPSCALE/ARANGE) landed in
  the pinned `ggml` submodule. Detection ~60×, det+rec pipeline ~1.8×, ~2.8×
  total vs SIMD-CPU. Multithreaded via `--proxy-to-pthread`.
- **Beam search** added to math_ocr, bttr, ppformulanet, ppformulanet_l.
- **imatrix** quant rollout (20 models); confirmed **zero inference cost** —
  the eval-callback early-returns unless `CRISPEMBED_IMATRIX_OUT` is set
  (`imatrix.cpp:131`). It is a calibration/quant-time artifact only.

### True remaining gaps (2026-07-11)

| P | Area | Gap | Impact |
|---|---|---|---|
| **P1** | Graph caching (all runtimes) | **0 runtimes reuse the built cgraph.** Decoders rebuild + `sched_reset`+`alloc_graph` per token; device KV landed but the graph around it is rebuilt each step. Blocked on WebGPU (traps `unreachable`) — needs per-backend gating (safe on Metal/CPU). | #1 unrealized lever |
| **P1** | layout_detect | Deformable cross-attention still CPU-scalar 6-nested bilinear grid-sample | Dominates DETR decoder; the one surviving June P0 |
| **P1** | text_sr | ~~Only SR engine still fully scalar (`tsr_conv2d`)~~ — conv now delegates to SIMD `core_cpu::conv2d_cpu` (this branch). Remaining: a full ggml graph for GPU offload | Convs SIMD-accelerated; GPU path still open |
| **P1** | WebGPU embedding tier | `build-embed-wasm.sh` has no `--webgpu` path — text embeddings are CPU-only in browser | Whole embedding browser tier misses the proven GPU path |
| **P2** | scunet_denoise | Swin blocks still scalar; only SR engine without DequantCache (`scunet_denoise.cpp:32`) | Transformer half unaccelerated + repeated dequant |
| **P2** | SR-on-GPU (whole family) | **Correction:** the ENTIRE SR family runs conv on a CPU-only `enc_sched` (`swinir_sr.cpp:447` prints `ggml_conv_2d (CPU sched)`); dat/hat/swinir use `init_best` only to LOAD weights, then copy dequantized weights into a CPU-resident context. esrgan/safmn/restormer/instructir just skip that copy. There is no GPU sibling to match — SR-on-GPU is unsolved research (Metal `ggml_conv_2d` + GPU-resident weight/graph path), not a residency toggle | Reprioritized down |
| DONE | safmn honor `n_threads` | Was hardcoded to a 1-thread conv sched (`safmn_sr.cpp:255`); now honors `-t N` like siblings | **~2.3×** (16.2s→7.1s, 8-core Mac), bit-identical output |
| **P2** | mixtex_ocr | Swin window attention still scalar (`mixtex_ocr.cpp:126`) | Encoder O(N²·D)-bound |
| **P2** | qwen2vl/granite/smoldocling | Decode graph rebuilt per step (KV device-resident, but not the persistent-graph pattern math_ocr uses; deepseek_ocr2 was wrongly listed here — see 2026-08-05 correction). **Measure the overhead fraction before porting:** deepseek's per-step build+alloc was only 1-6% of decode, so its persistent graph won nothing | Per-step build/launch overhead — only where it is actually a large fraction |
| **P2** | deepseek_ocr2 | LLM/enc flash are opt-in default-off (measured slower on CPU); re-benchmark on Metal/CUDA | Backend-dependent |
| **P3** | Build/infra | No LTO/IPO; `GGML_BLAS=OFF` (Accelerate not guaranteed for CPU-fallback matmul); `--gpu-backend` ignored (`crispembed.cpp:81` calls `init_best()` directly); app-level OpenMP possibly unlinked; Metal F16 mul_mm guard in only 5/~40 GPU files | Broad low-effort |
| **P3** | Misc | ocr_orchestrator PNG round-trip + N reloads; gliner DeBERTa rel-pos [H,T²] ~117MB/call; ppformulanet_l decoder scalar; `conv2d_cpu` not GEMM-batched/multithreaded | Localized |

### Highest-ceiling paths forward

1. **Decode-step graph cache** (per-backend gated) — cache the *decode-step*
   graph, not the encoder graph (encoder caching is a measured dud + a GPU
   use-after-free landmine). Templates: the `sched_reserve`+T-bucket pattern in
   the text encoder and lfm2.
2. **ggml-metal ICB (indirect command buffer) replay** — Metal decode is
   per-op-dispatch bound; CUDA-graph capture already solves the CUDA side.
3. **Finish residual scalar kernels** (layout_detect deformable, text_sr, scunet
   Swin, mixtex window attn) and upgrade `conv2d_cpu` per-patch → true
   im2col+GEMM (batch all output channels) + multithread.

---

## VLM OCR Benchmarks (Intel Xeon Skylake, 4 threads, CPU-only)

### Qwen3-VL-2B-Instruct (q4_k, 1.5 GB)

End-to-end OCR on 800×300 invoice image. `QWEN_DBG=1` for per-stage timing.

| Setting | Patches | Vision | Prefill | Decode/step | Quality |
|---------|---------|--------|---------|-------------|---------|
| Default (max_pixels=16M) | 900 (18×50) | 24.5s | 35.3s | 5.0s | 5/5 lines |
| `CRISPEMBED_MAX_PIXELS=65536` | 208 (8×26) | 15.0s | 21.7s | — | 4/5 lines |

**Speedup**: 1.6× faster vision+prefill (60s → 37s) at minor quality loss.

`CRISPEMBED_MAX_PIXELS` reduces input resolution before patch extraction.
Useful for CPU-only deployment where speed matters more than pixel-perfect OCR.
Applies to all VLM OCR engines that use `image_preprocess.cpp`.

## Local M1 Metal OCR engine sweep (2026-07-31)

Command: `python3 tests/ocr_engine_benchmark.py --repeats 1 --timeout 45
--output crispembed-ocr-benchmark.json`.  These are cold end-to-end
process times on the local Apple M1; they include model loading and should not
be read as steady-state service throughput.  Quality is scored only against
the manifest's known fixture text.

| Engine | Status | Cold ms | Quality |
|---|---:|---:|---|
| GOT-OCR2 | ok | 15,662 | exact |
| GLM-OCR | ok | 32,884 | exact |
| InternVL2-1B | ok | 24,908 | CER 0.540 (prompt text included) |
| Qwen2-VL-3B | timeout/error | 70,757 | no transcript before 45 s |
| LightOnOCR | ok | 31,561 | unscored; plausible transcript |
| MixTeX | ok | 7,523 | exact specialist formula |
| Flova | ok | 16,153 | exact specialist LilyPond |
| Pix2TeX | ok | 5,520 | exact specialist formula |
| Texteller-3 | ok | 11,403 | CER 7.293; unusable on this fixture |
| Tesseract-LSTM line-crop pipeline | ok | 7,552 | CER 0.040; 10 DBNet regions, all recognized |
| PARSeq-tiny | ok | 921 | unscored full-page smoke (`Gooducalicanos.com`); scene-line recognizer |

The proper DBNet+TrOCR Q8 pipeline remains the ordinary document baseline:
10/10 regions, 10/10 recognized regions, 8.05 s cold on the same M1 run. The
Tesseract result is now measured through the actual DBNet→line-crop→LSTM
pipeline: 10 regions, all recognized, 7.55 s cold / 8.09 s warm, CER 0.040
(punctuation-only drift). PARSeq remains recognizer-only and still needs a
line-crop orchestrator benchmark.

The manifest contained 51 entries: 8 completed, 1 timed out, and 42 explicit
skips because a sample or local model was unavailable.  This is a coverage
report, not a claim that the skipped engines are unsupported.  The reusable
driver stores all output and stderr tails in JSON for follow-up runs.

### Tesseract reference parity and gated page-segmentation cost (2026-08-01)

This is a same-fixture quality/cost cross-check on `scan_strip.png`, not a
claim that all full-page Tesseract behavior is matched. Official timings are
stock Tesseract CLI TSV wall time; native timings are the instrumented
detector→group→crop→recognizer stage total. The native subprocess elapsed time
also includes test-binary/model setup and is therefore not used as the pure
pipeline comparison.

| Path | Output quality vs official | Official wall ms | Native stage ms | Native result |
|---|---|---:|---:|---|
| Legacy/fallback | Best current native path, but CER/WER `0.0179/0.0841`; confidence `0.895` vs `0.9108` | 315.9–349.9 | 310.7 | 12 regions, 567 chars |
| Component | Worse: CER/WER `0.0322/0.1121` | 315.9–349.9 | 266.8 | 12 regions, 569 chars |
| Baseline | Same CER/WER as legacy, no quality gain; IoU lower | 315.9–349.9 | 282.2 | 12 regions |
| Projection | Worse: CER/WER `0.0250/0.1121`; IoU best but text worse | 315.9–349.9 | 360.1 | 12 regions |

Native recognition dominates the stage (`260.3–353.8 ms`); detector and crop
were approximately `3–4 ms` each. A worker sweep retained identical CER/WER
and measured native stage totals of `690.3 ms` at one worker, `300.7 ms` at four,
and `292.1 ms` at eight. The immediate performance TODO is recognizer batching,
graph/weight reuse, and fair warm-run measurement; the detector is not the
current bottleneck. The immediate quality TODO is full-page crop/spacing/text
parity: native is not yet output-equivalent even where region count matches.

An activation-scratch reuse prototype is gated by
`CRISPEMBED_TESSERACT_REUSE_SCRATCH`; it preserves CER/WER but measured about
`279.1 ms` versus `282.3 ms` in one paired run, while earlier repeated runs
were `329–338 ms` versus the prior `~300 ms` result. The variance is too large
to claim an improvement, so it is disabled by default and remains an
optimization TODO.

Use `tools/benchmark_tesseract_page.py` for repeated, policy-specific runs;
its summary separates official CLI, native subprocess, native stage, and
recognizer timings and retains every per-run quality record.

The German official-print page remains materially worse: native default is 21
regions vs official 25, CER `0.307`, WER `0.404`, and confidence `0.836` vs
`0.866`. Paired warm/cold timing and per-stage reference timing for this page
remain TODOs. The Fraktur line diagnostic is also not a speed claim because its
available input is a full page under PSM7 rather than an identical transcribed
line crop.

Latest normalized-artifact rerun (current Fraktur Q8 artifact) is worse still:
official Tesseract took `9.34 s` for 25 lines/881 chars at confidence `0.8658`,
while native took `38.69 s` of stage time for 23 regions/1,235 chars at
confidence `0.768`, CER `0.5279`, and WER `0.5390`. Native recognition consumed
`38.34 s`; detection was `102 ms` and crop `250 ms`. The earlier Q8/F16
measurement is retained as historical until artifact and control conditions
are pinned identically. This is an explicit speed and quality blocker.

### Fraktur recognizer precision matrix (same German page/control)

| Recognizer artifact | Native stage | Regions/chars | Confidence | CER/WER | Assessment |
|---|---:|---:|---:|---:|---|
| `frk-q8_0` | 38.69 s | 23 / 1,235 | 0.768 | 0.5279 / 0.5390 | Faster, but worse text |
| `frk-f32` | 102.41 s | 23 / 1,164 | 0.767 | 0.4672 / 0.5461 | Better CER, far too slow |
| `frk-int8-source-q8-candidate` | 64.44 s | 23 / 1,164 | 0.767 | 0.4672 / 0.5461 | F32-like output, still too slow |
| `frk-mixed-lstm0hh-f32` | 23.42 s | 23 / 1,146 | 0.765 | 0.4603 / 0.5390 | Best measured CER/speed frontier, still worse than official |

Official Tesseract remained 25 lines/881 chars. Precision therefore changes
output quality as well as speed; optimizing standard Q8 alone cannot achieve
reference quality. Same-artifact warm/cold benchmarks and recognizer
optimization remain required before selecting the production Fraktur tier.

The mixed-precision candidate is generated with
`models/mix-tesseract-gguf.py`: Q8 remains the default base, while explicitly
selected critical tensors are copied from F32. The selected
`lstm.0.weight_hh` profile is not a production default; it remains gated
until repeat benchmarks, page-region parity, and decoded-text quality gates
improve.

Fresh regeneration from the original `frk.traineddata`
now gives exact input parity (`cosine=1.0`, both norms `122.453`). Against
now gives exact input parity (`cosine=1.0`, both norms `122.453`). The old Q8
artifact lacked `sample_iteration`, causing the earlier `0.983119` logits
result and seeded-padding mismatch. A freshly converted F32 model reaches
9/9 stages with logits cosine `0.993819`; a mixed Q8/F32 candidate carrying
the recovered seed reaches 9/9 and `0.994876`. Both still decode differently
from Python, so the mixed candidate is not production-accepted. References are
retained as `tesseract-frk-ref-fresh.gguf`
and `tesseract-frk-ref-int8fc.gguf`.

GGUF metadata audit of the task artifact collection found46
Tesseract model artifacts: 45 lack `tesseract_lstm.sample_iteration`; only
`tesseract-eng-homebrew-intmeta-f32-sample6352704.gguf` carries it. The missing
seed can change every out-of-bounds Convolve padding value, so those artifacts
require regeneration or metadata-preserving reconstruction before parity
acceptance.

After regenerating the Python reference with exact int8 LSTM arithmetic, the
fresh F32 Fraktur GGUF passes all 9 captured stages exactly (final logits max
error `2.09e-7`) and decoded text matches Python. The seed-preserving mixed
Q8/F32 candidate remains below parity (`logits cosine 0.989655`) and decodes
differently; quantization quality is the remaining blocker.

Quantization policy improvement: `models/quantize.py` now supports repeatable
`--keep-pattern` rules, allowing callers to retain critical recurrent or
output tensors at source precision without changing the established default
quantization behavior. The policy is unit-tested and remains opt-in.

The public-domain fixture smoke path (`tests/ocr_fixture_smoke.py`) exercised
seven CC0/public-domain images through Tesseract plus skew/content detection:
all PNG/JPEG paths passed.  The original TIFF receipt correctly exposed a
format gap (`cannot load`); a PNG derivative is now included for the OCR
pipeline while the source TIFF remains available for a future native TIFF
decoder test.

### Tesseract runtime regression and recovery

A remote-main merge temporarily replaced the int-mode/scratch Tesseract
runtime with an older F32-only implementation. On
`tests/regression/images/scan_strip.png` with the same Fraktur Q8 artifact,
recognition measured `50.15 s` in that regression. Restoring the known-good
runtime and adding LUTs for the existing Tesseract nonlinear interpolation
contract measured `34.32 s`, with unchanged output: 12 regions, 566 chars,
CER `0.03375`, and WER `0.15044`. The required int-mode, LUT, and gated
scratch symbols are now protected by a runtime-contract test. The remaining
speed gap to official Tesseract is still an active TODO.

### Full local matrix comparison (M1 Metal, 2026-07-31)

The expanded manifest sweep completed 11 engines, recorded 2 errors, and
reported 41 explicit non-sample/non-model skips. Representative outputs:

| Engine/lane | Cold ms | Result |
|---|---:|---|
| GOT-OCR2 | 22,073 | exact fox transcript |
| GLM-OCR | 38,086 | exact fox transcript |
| InternVL2-1B | 28,523 | transcript plus prompt wrapper; CER 0.54 |
| Qwen2-VL-3B | 90,113 timeout | no output within limit |
| LightOnOCR | 69,289 | plausible transcript; currently unscored |
| Tesseract via DBNet line crops | 32,041 | 10 regions; CER 0.040 |
| PARSeq | 6,252 | `Gooducalicanos.com`; recognizer-only smoke |
| SmolDocling | 16,334 | text present but duplicated DocTags regions; payload CER 0.86 |
| MixTeX | 13,286 | exact specialist LaTeX |
| Flova | 36,293 | exact LilyPond |
| Pix2TeX | 8,980 | exact LaTeX |
| TexTeller | 18,491 | CER 7.293; unusable on fixture |

SmolDocling is therefore supported and live-tested; its next fix is structural
deduplication/DocTags parsing, not model discovery. Unlimited-OCR's Q4_K stacked
artifact is complete at 2,252,419,328 bytes and now has a successful M1 Metal
run when loaded from the system volume: 45,967 ms total (SAM 15,663 ms, CLIP
2,260 ms, projection/assembly 5,835 ms, decoder 22,205 ms), with two correctly
decoded text regions. The external backup-volume no-copy path (`UOCR_MMAP=1`)
also completes: 40,391 ms cold benchmark time and CER 0.010, with the one
character difference being a harmless title-box coordinate drift. Qwen2-VL is
runnable but did not complete this M1 budget.

### Tesseract seeded model rebuild (2026-08-01)

The 45 unseeded model artifacts were not all independently valid: missing
`tesseract_lstm.sample_iteration` changes seeded out-of-bounds convolution
padding. The 12 installed canonical sources were hash-matched to the old
GGUFs, then freshly converted with Miniconda. The backup store now contains 42
readable `*-seeded.gguf` companions: F32/F16 are freshly converted, while Q8_0
and Q4_K retain the old quantized tensor bytes and receive only the verified
source metadata. All 42 carry a nonzero seed. No speed or OCR-quality claim is
made yet for quantized companions; per-language `crispembed-diff` and decoded
output checks remain TODO. One old Fraktur mixed candidate is truncated and
was excluded.

Chinese seeded F32 is the first decoded-output exception: all 9 stages pass
with aligned magnitudes, but the old native decoder returned an empty string
while the Python reference returned `<141>`. This is a harness-blind recoder
mapping defect, not a graph discrepancy. The native fallback now exposes the
unmapped class; no Chinese OCR-quality or quantized-speed claim is accepted
until recode-beam composition is implemented and tested.

German's apparent quality gap was traced to the Python reference, not the
native graph. Upstream Tesseract's `generate_lut.py` computes the 4096 tanh and
logistic table entries with double-precision `math.tanh/exp`, then stores them
as `TFloat`; the reference had evaluated NumPy float32 nonlinearities directly.
Regenerated German references now pass all 9 stages exactly through the LSTM
and finish at max logit error `3.58e-7`; native and Python both decode ` s.`.

The corrected seeded F32 sweep has exact native/Python decoded parity for all
12 languages on the controlled line. The stale Spanish reference was also
regenerated after the LUT correction; its former one-blank decoded mismatch
was a reference artifact. Korean's prior 6/200 argmax differences disappear
when the production native LUT uses the same generated-table values as
upstream Tesseract; the final Korean run has 0/200 mismatches and exits 0.

All 51 corrected canonical F32/F16/Q8_0/Q4_K files are now uploaded to the
intended `cstr/tesseract-lstm-GGUF` and `cstr/tesseract-frk-GGUF` repositories.
Remote metadata spot-checks confirm nonzero `sample_iteration`; no
`mlx-community` upload was made.

### Tesseract cached-int8 recurrent kernel gate

On the same scan-strip input and `tesseract-frk-q8_0.gguf`, cached and
uncached int-mode decoding both returned `SEEEES`. The cached path measured
`35.4 ms` LSTM time versus `1,035.6 ms` with
`CRISPEMBED_TESSERACT_DISABLE_INT_CACHE=1`, a `29.3x` speedup with identical
decoded output. Cached mode is therefore the default; the environment gate is
retained for parity diagnostics and alternate architectures.

Full-page validation on `scan_strip.png` confirmed the same result: cached and
uncached paths both produced 12 regions/566 chars with CER `0.03375` and WER
`0.15044`. Cached native stage time was `22.11 s` versus `157.59 s` uncached,
for a `7.1x` speedup; detect plus crop was only `46.1 ms` cached. The remaining
Fraktur page-quality gap is therefore in recognition/output parity, not DBNet
or crop throughput.

The comparator now stores both normalized decoded strings. The scan-strip
official/native pair is 451/566 chars with CER `0.03375`; representative
differences are `50`→`80`, `ay`→`8ay`, capitalization (`Such`/`such`,
`Scheme`/`scheme`), and punctuation/hyphen spacing. This confirms the next
quality work should inspect crop geometry and decode semantics, not detector
throughput.

### Tesseract crop-border A/B (2026-08-01)

The Fraktur line crop now has an opt-in `CRISPEMBED_TESSERACT_CROP_PAD` gate;
the default remains 2 pixels. On `scan_strip.png`, all candidates produced 12
regions, so this is not a segmentation-count issue:

| Border | Chars | CER | WER | Recognize ms |
|---:|---:|---:|---:|---:|
| 0 px | 570 | 0.07460 | 0.30088 | 7,237.5 |
| 1 px | 567 | 0.04796 | 0.20354 | 6,686.3 |
| 2 px (default) | 566 | 0.03375 | 0.15044 | 9,217.4 |
| 4 px | 571 | 0.03552 | 0.15044 | 10,666.3 |

The 2-pixel crop remains the best measured quality point. The gate is retained
for other scan resolutions and architectures; the next quality TODO is
Tesseract-compatible decode/recoder semantics for the residual substitutions
and punctuation differences.

### Tesseract page-segmentation and beam A/B (2026-08-01)

The existing page-segmentation policies were compared on the same fixture and
official reference. Every policy emitted 12 regions:

| Policy | Chars | CER | WER | Recognize ms | Output result |
|---|---:|---:|---:|---:|---|
| Legacy fallback | 566 | 0.03375 | 0.15044 | 9,217 | baseline native text |
| Projection | 567 | 0.03197 | 0.12389 | 9,661 | best measured WER/CER |
| Baseline matcher | 566 | 0.03375 | 0.15044 | 14,720 | identical quality, slower |
| Projection + beam 8 | 567 | 0.03197 | 0.12389 | 29,748 | text-identical to greedy |

Projection remains opt-in because its CER improvement is small and it does not
reach official output parity; beam width 8 is retained only for diagnostics
because it adds roughly 3x recognition cost without changing text. The next
quality work is line-image/crop geometry and Tesseract decoder semantics.

The line-confidence comparator now accepts `--tessdata-dir` so official TSV
results do not depend on a potentially stale `TESSDATA_PREFIX`. On the valid
German tiny-line fixture with `/opt/homebrew/share/tessdata`, official output
is `1` at word confidence `0.588557`; native greedy is `G` with word confidence
`0.883064`, while beam-8 is `GEIEE` with sequence confidence `0.535476` and
zero fabricated character confidences. The beam contract passes, but text and
greedy confidence calibration are worse than the official reference and remain
TODOs.

With `--require-official-words --require-greedy-text-match`, that same fixture
exits `1`: the official-word gate passes, while the text gate fails. This keeps
the confidence contract from being mistaken for OCR-quality parity.

### Tesseract page-box geometry A/B (2026-08-01)

`CRISPEMBED_TESSERACT_PAGESEG_BOX_PAD` now controls the symmetric expansion of
legacy component rows; the default remains 3 px. On the scan-strip fixture,
both tighter candidates preserved 12 regions and the same decoded text:

| Box pad | Chars | CER | WER | Recognize ms |
|---:|---:|---:|---:|---:|
| 1 px | 566 | 0.03375 | 0.15044 | 17,453 |
| 2 px | 566 | 0.03375 | 0.15044 | 12,155 |
| 3 px (default) | 566 | 0.03375 | 0.15044 | 9,217 |

The box geometry is therefore not the dominant error on this fixture. Keep
the gate for other scan resolutions, but do not change the default or use
tighter boxes as a quality claim.

### Tesseract composed-recorder gate (2026-08-01)

`CRISPEMBED_TESSERACT_RECODE_COMPOSE` now enables exact segmentation of
collapsed CTC classes into serialized multi-code unichar entries. It is
opt-in: the existing single-code fallback remains the production default.
Fraktur default versus opt-in output/confidence is byte-identical on the
controlled line, and a Chinese smoke input passes both modes without a crash;
that smoke did not exercise a multi-code emission, so no quality promotion is
claimed yet.

### Tesseract confidence harness and line calibration (2026-08-01)

The confidence comparator was hardened against non-UTF-8 Tesseract stderr and
stale inherited `TESSDATA_PREFIX` values. On a cropped Fraktur line, official
and native F32 text differed only by one missing space (`1 hey` vs `1hey`).
Official mean word confidence was `0.7060`; native greedy word confidence was
`0.9726`, while beam reported sequence confidence `0.9924` and no character
confidences. This is a calibration/aggregation gap, not evidence for changing
the recognizer weights or beam default.

The page comparator now uses the same explicit tessdata/environment isolation.
The scan-strip baseline is unchanged with that correction: official 12 lines,
113 words, 451 chars versus native 12 regions and 566 chars, CER `0.03375`,
WER `0.15044`.

The page comparator now has an opt-in `--require-text-match` gate and retains
the normalized official/native page strings in its comparison output. The
scan-strip baseline therefore remains explicitly non-green for exact output
parity even though its CER/WER metrics are measurable.

The confidence harness was rerun after rebuilding `test-confidence`, using the
explicit Homebrew tessdata directory and the seeded Fraktur Q8 GGUF. Official
PSM 7 TSV returned `iE` at mean word confidence `0.043433` in `5,881 ms`;
native greedy returned `BEEES` at word confidence `0.884625` in `305 ms`, and
beam-8 returned the same `BEEES` with sequence confidence `0.644788` and zero
per-character confidences in `984 ms`. The official-word check passed, but
decoded text and greedy calibration did not. This is evidence for a remaining
Tesseract decoder/recoder and confidence-aggregation quality TODO, not a
performance acceptance result; the beam path remains diagnostic.

Converter smoke (2026-08-01): Miniconda converted the installed Homebrew
`eng.traineddata` to `crispembed-eng-dawg-smoke.gguf` successfully. The
6.6 MiB GGUF contains the three available LSTM DAWG payloads
(`lstm-punc-dawg`, `lstm-system-dawg`, and `lstm-number-dawg`), each with a
base64 payload and SHA-256 metadata. This verifies preservation only; the
artifact is not a promoted backup model and native dictionary scoring is still
unimplemented.

The regenerated DAWG-bearing smoke GGUF loads successfully in the native
runtime and reports `dawg=3`; the live confidence target passed `35/35` checks
on `scan_strip.png`. The decoded smoke text was `Se`; this validates metadata
acceptance only and is not a page-quality or DAWG-parity result.

The native load path now performs the same structural checks in a standalone
DAWG validator. `test-tesseract-dawg` passes the minimal valid edge fixture and
rejects malformed input; this adds negligible load-time validation and no
runtime OCR scoring cost because DAWG traversal remains disabled.

The opt-in system-DAWG prefix filter was A/B tested on the regenerated English
smoke GGUF with recoder beam width 8. Both unfiltered and filtered runs passed
`37/37`, decoded `Se`, and reported sequence confidence `0.562293`; the filter
did not alter this fixture. This is a safety/observability result, not dictionary
quality parity, and the default remains unchanged.

A seeded-artifact page-gate rerun correction (2026-08-01): the earlier 2-box
report was stale binary evidence. After rebuilding `test-ocr-orchestrator`
following the remote pageseg changes, the canonical Q8 DBNet IC15 detector plus
corrected Fraktur seeded F32 and Q8_0 recognizers both emitted 12 boxes/lines
and passed the pipeline gate. Exact text still fails: both runs measured
CER/WER `0.03922/0.13274`; F32 took 12,373 ms total with confidence delta
`0.01647`, and Q8 took 14,560 ms with confidence delta `0.01447`. The remaining
quality gap is punctuation, spacing, and glyph output from line
recognition/decoding, not detector box count or a precision-only failure. The
stale 2-box result is rejected and should not be used as a performance or
compatibility baseline.

The native crop diagnostic now dumps the exact recognizer inputs on demand via
`CRISPEMBED_TESSERACT_CROP_DUMP_DIR`. The rebuilt Q8 scan-strip run produced
12 grayscale crops, with heights 22–32 px and the final crop 76×25 px. This
confirms valid line geometry, but does not yet establish equivalence with
Tesseract CLI's internal line normalization. A direct single-crop CLI A/B was
not accepted because the installed Homebrew Tesseract/Leptonica could not
reopen a valid dumped PNG; repeat after fixing that environment before drawing
quality conclusions.

The diagnostic also emits `crops.tsv`. A verified Q8 run produced 12 records
plus the header; source boxes map to crop sizes 438×22 through 462×32, with a
final 76×25 crop. The first line begins at page `y=0`, so edge clipping is now
an explicit geometry item for the official-Tesseract comparison.

The opt-in vertical ink-trim A/B is a rejected quality optimization: native
recognition improved from 11,351.6 ms to 10,407.1 ms, but CER/WER degraded
from `0.03922/0.13274` to `0.04278/0.14159` and the character delta grew from
116 to 121. Keep `CRISPEMBED_TESSERACT_CROP_TRIM_INK` diagnostic-only.

The component page-box pad A/B is also neutral for quality: with
`CRISPEMBED_TESSERACT_PAGESEG_BOX_PAD=0`, native output remained byte-identical
to the default and CER/WER stayed `0.03922/0.13274` with 12 regions. Do not
count this as a speed win; the isolated run's timing was not stable enough for
an optimization claim.

The existing component-row segmentation A/B is a quality regression: it kept
12 regions but produced CER/WER `0.10873/0.20354` versus the legacy baseline
`0.03922/0.13274`, including a corrupted first line. Keep the component policy
diagnostic-only and do not use the malformed-path run as benchmark evidence.

`tools/compare_tesseract_crop_geometry.py` now provides a reproducible
geometry-only benchmark. The current 12-line run reports mean native-minus-
official deltas `dx=-2.08`, `dy=+1.83`, `dw=+4.33`, `dh=+1.50`; worst rows are
width `+80`, vertical offset `+14`, and height `+12`. These are row-boundary
quality findings, not a measured runtime regression.

The gated row-blob-bounds A/B fixes the largest local geometry error: CER/WER
improved to `0.03209/0.11504`, mean width delta fell to `+2.42`, and worst
width delta fell from `+80` to `+13`, with 12 regions preserved. This is a
quality improvement on scan-strip, but remains diagnostic-only until validated
on more page fixtures; exact output parity still fails.

The per-line page comparator was corrected to group official TSV words by
page/block/paragraph/line rather than by `word_num`. On the corrected
row-blob-bounds run, both paths emit 12 lines and only 3/12 lines match
exactly. The first differing line is line 0 (`<< 4 ...` official versus
`“< A ...` native); lines 4, 7, and 9 match exactly. Overall CER/WER remains
`0.03209/0.11504`, so this is a recognition/crop or decoder-quality TODO,
not a segmentation-count or ordering failure. Native benchmark was
`detect=89.5 ms`, `crop=258.5 ms`, `recognize=17216.3 ms`, `total=17564.4 ms`;
official Tesseract CLI elapsed `47761.8 ms` in this run, but these timings are
not yet a controlled backend-speed comparison.

The first divergent line was checked at the tensor boundary. Native crop 0
was dumped and a Python reference was regenerated from the installed Fraktur
traineddata. `test-tesseract-lstm-diff` passed every captured stage (input,
convolution, conv-FC, maxpool, four LSTM stages, and logits); the lowest
cosine was `0.997755`, with recurrent mine/ref norms `35.8611/35.8704`, and
the native/Python decoded strings were identical. The official Homebrew CLI
cannot reopen local PNG/PGM/TIFF files in this environment, so direct CLI
single-crop confirmation is blocked; the page-level mismatch is nevertheless
localized to official page segmentation/line normalization rather than GGUF
recognition math. Use the comparator's new `--crop-dump-dir` option for fresh
crop manifests. `tools/compare_tesseract_crop_diff.py` now automates the
per-crop Python-reference regeneration and native `test-tesseract-lstm-diff`
run while refusing to overwrite an existing reference.

On the CC0 German printed-document fixture, official Tesseract emitted 28
lines/153 words/897 characters while native DBNet emitted 23 lines/862
characters. CER/WER was `0.32984/0.67974`; native stages measured
`detect=982.4 ms`, `crop=670.0 ms`, `recognize=19594.7 ms`, and
`total=21247.2 ms`. Since five lines are missing or merged before recognition,
index-paired per-line errors are not a valid recognizer benchmark. The page
comparator now reports `alignment_valid=false` when line counts differ. This
fixture is a detector/line-geometry TODO, separate from the crop-level tensor
parity proven on scan-strip.

The comparator now exposes the native Tesseract-like route explicitly with
`--native-pageseg`. On `scan_strip.png`, this route produced 12/12 lines,
CER/WER `0.03209/0.11504`, and 3/12 exact lines. Its native stage timing was
`detect=12.6 ms`, `crop=644.8 ms`, `recognize=11856.4 ms`,
`total=12513.8 ms`. The route is not using DBNet for box generation; its
quality is identical to the established classical row path, so the remaining
gap is page segmentation/line normalization and decoder semantics.

The repeated benchmark wrapper now accepts `--native-pageseg` and records
`detector_route`, preserving the DBNet-versus-native distinction across
multi-repeat timing runs. Its route flag and comparator selection are covered
by the 10-test focused harness.

On the CC0 German page, the explicit native route emitted the same 23 lines
and 862 characters as the DBNet route, versus 28 official lines and 897
characters. CER/WER stayed `0.32984/0.67974`; native timing was
`detect=1014.9 ms`, `crop=605.7 ms`, `recognize=14263.4 ms`,
`total=15885.6 ms`. This is a shared five-line geometry/coverage gap, not
evidence that either recognizer is worse on aligned crops.

The German native crop manifest has 23 rows versus 28 official TSV rows. The
geometry comparator now marks this as `alignment_valid=false` and reports the
number of index-paired rows; its former mean `dy=257.7` was an alignment
artifact, not a measured crop offset. A merge-aware line matcher remains a
detector/geometry TODO before using per-row geometry deltas on this fixture.

The crop comparator now has `--match-by-geometry`: the German native run
matched 23 rows monotonically and exposed five unmatched official rows
(`0,2,3,4,26`). It still exits 1 for the count mismatch, and the resulting
matched deltas remain diagnostic until one-to-many merged-row matching is
implemented.

Source inspection indicates several official rows are nested decorative marks
inside larger text boxes, so the merge report now labels a primary official
box and nested rows. This prevents a speculative production split based only
on TSV row count. On German, native row 0 has primary official index 1 and
nested indices 2 and 4; native row 9 has primary index 13 and nested index 12;
native row 22 has primary index 26 with no fully-contained nested row.

The geometry report now exposes `merged_official_groups` when one native row
covers at least half the vertical extent of multiple official rows. This
separates merge candidates from genuinely missing rows without changing the
production native pageseg policy.

On the German fixture, the report finds merge candidates native `0` →
official `1..4`, native `9` → official `12..13`, and native `22` → official
`26..27`; official row `0` remains unmatched. These are concrete geometry
targets for row-splitting work, not recognizer timing or tensor-parity data.

## AdaIR F16 runtime audit (2026-08-02)

The AdaIR F32 reference path remains valid on the 64×64 diff fixture: ggml
convolution measured cosine `0.999382`, max absolute error `0.027892`, and
about `2.65 s` inference. The scalar-gated F32 path also passed at cosine
`0.999379`, but measured about `16.8 s`, so it remains a correctness fallback,
not a performance path.

The original `adair-5d-f16.gguf` reproduced the backend assertion in the
per-kernel CPU convolution cache. Allocation guards now prevent the process
abort and disable the ggml convolution route for that context, preserving the
existing scalar fallback. The completed F16 fallback runs returned cosine
`0.729509` and max absolute error `0.707725`; therefore crash-freedom must not
be confused with output parity. Timings ranged from roughly `7.3 s` to
`180.5 s` while other large builds were contending for the host, so they are
not suitable as a stable benchmark.

The F32→F16 rebuild made with the repository quantizer was also tested and
produced the same F16 cosine failure. Tensor inspection found representative
metadata changes from `[3,3,3,48]` to `[27,48]` and `[1,1,48,144]` to
`[48,144]`, with a mixture of F32 and F16 tensor types. Raw values for the
sampled weights were close to the F32 source, but the runtime still reported
an allocation size of zero for the F16 kernel descriptor. Explicit CPU buffer
selection and manual buffer allocation did not change the outcome and were
reverted.

Current status: F32 is the only AdaIR precision cleared for release. F16
requires a loader/converter descriptor audit, tensor-level dequant parity
checks, and an end-to-end cosine gate before it can be uploaded or registered.

## AdaIR F16 — root-caused and fixed (2026-08-02, `feat/ocr-followups`)

The audit above closed on the right observation — a zero-size F16 kernel
descriptor — but attributed it to the buffer allocator. It was neither an
allocator nor a converter defect. Two facts the audit had already collected
point at the real cause once they are read together: the header shapes change
(`[1,1,IC,OC]` → `[IC,OC]`) while the *values* do not.

`tools/quantize.cpp` (~line 167) flattens every 4-D F32 conv weight to 2-D
`[IC*KH*KW, OC]` so the output header is valid for a quantized tensor. That is
deliberate and other engines depend on it. But `src/adair.cpp` inferred three
hidden widths from `->ne[3]`, which is `1` on any flattened tensor:
`gdfn_forward`'s hidden width, and the FreModule `rate_conv` and `ChannelGate`
MLP widths. `hidden = 1` makes `half = hidden / 2` zero, so the next 1×1 conv is
built with `ic == 0` — a kernel with zero elements. That is the descriptor the
allocator refused, and with the guards in place it degraded to cos `0.729509`
instead of aborting.

Independent check that the artifacts were never at fault: across 60 randomly
sampled tensors, `adair-5d-f16.gguf` versus `adair-5d-f32.gguf` gives worst
cosine `0.999998` and worst max_abs `1.22e-4` — pure F16 rounding.

Fix: `conv1x1_out_channels()` derives OC from `ggml_nelements(t) / ic`, correct
under both layouts, with fail-loud guards at all three sites.
`ADAIR_LEGACY_NE3_DIMS=1` restores the old `ne[3]` read so both arms live in one
binary.

Measured on the 64×64 `adair-ref.gguf` fixture, same binary, ggml conv path:

| artifact | arm | cos | max_abs |
|---|---|--:|--:|
| `adair-5d-f32.gguf` | default | `0.999382` | `0.027892` |
| `adair-5d-f16.gguf` | default (fixed) | **`0.999383`** | `0.027871` |
| `adair-5d-f16.gguf` | `ADAIR_LEGACY_NE3_DIMS=1` | `0.729509` | `0.707725` |

The f32 number reproduces the audit's `0.999382` exactly, so it is the
regression control, not a re-measurement. **No timings are quoted here**: the
box carried load average 55–127 from parallel agent builds throughout, and the
same 64×64 fixture took `312 s` at f32 against a quiet-box reference of
`2.65 s`. Re-time on a quiet machine before any performance claim.

Remaining before the f16 can ship: upload it to `cstr/adair-GGUF`, add its
SHA-256 to `examples/cli/model_hashes.h`, and repoint the `adair-5d` registry
entry. The runtime no longer blocks it.

End-to-end through the real CLI, not just the diff harness (HARD RULE #3):
`crispembed --adair-model <f16|f32> --adair <96x96 crop of tests/regression/images/fox.png>`
returns rc=0 for both at the same 27,661-byte PPM, and the two restored images
agree at cosine `1.0`, max_abs `1/255`, mean_abs `7e-5`. Output mean/std is
`242.821 / 35.92` for both — real image content, not a blank or saturated frame.

### Exactly which artifacts the flatten touches (measured, 2026-08-02)

The flatten condition is `ggml_n_dims(t) == 4 && t->type == GGML_TYPE_F32` — 4-D
**F32** only. Verified by running `crispembed-quantize … q8_0` over
`surya-det-f16.gguf`, whose conv weights are 4-D **F16**: the output still reports
`stem.in_conv.weight` as `[3,3,3,32]`, all 79 4-D tensors intact. `adair-5d-f16.gguf`,
quantized from an F32 source, has none left.

So the exposure rule is: **a GGUF is affected iff its conv weights are stored 4-D
F32 and it is then run through `crispembed-quantize`.** Neither the precision
label nor the file name tells you — the *source dtype plus the producer* does.

### Follow-up resolved: one of the two suspect sites was a real bug

The first version of this entry listed `src/surya_det.cpp:700` and
`src/tps_locnet.cpp:219` together as "same bug class, latent". Checking them
properly split them apart:

- **`src/surya_det.cpp:700` is NOT a bug.** `g_conv` normalises the layout before
  that read — `if (ggml_n_dims(w) == 2) { OC = w->ne[1]; w = ggml_reshape_4d(...); }`
  runs first, so `w->ne[3]` is already 4-D by the time the grouped-pointwise
  branch reads it. No change made.
- **`src/tps_locnet.cpp:219` WAS a real, reachable bug — now fixed.** It reads
  `ne[3]` at load time with no such normalisation, and
  `models/convert-tps-loc-to-gguf.py` **defaults to F32** (`--fp16` is opt-in), so
  a quantized tps-loc GGUF is precisely the affected shape. Instrumented proof
  before the fix: all four layers loaded as `ne=[27,16,1,1] … [576,128,1,1]`,
  `ndims=2`, `channels=1` — against `16/32/64/128` from the 4-D build. `channels`
  is not cosmetic: it feeds the fc1 input width (line 243) and the per-layer
  output channels (line 300). Fixed with the `src/cnn_embed.cpp:148` convention,
  `ggml_n_dims(w) == 2 ? ne[1] : ne[3]`.

Guarded by a new hermetic case in `tests/test_tps_locnet.cpp` (no model file
needed): it builds the same synthetic network twice, once 4-D and once flattened
to 2-D from a fixed seed so the bytes are identical, and requires the predicted
control points to match exactly. Written before the fix and watched fail —
worst deviation `0.026871 px` before, `0.000000 px` after, suite 14/15 → 15/15.

### Sweeping the SR/denoise engines: two more quantized models were unusable

Having a cheap repro (quantize a local artifact, run the CLI, compare to the
source) made it worth checking the rest. **Nobody had ever run a quantized
esrgan or scunet** — both aborted on the first try. Neither is the `ne[3]`
bug; they are two distinct defects that only a quantized artifact reaches.

| engine | source | quantized | verdict |
|---|---|---|---|
| esrgan | `esrgan-x4-f32.gguf` | **aborted** | graph node budget — fixed |
| scunet | `scunet-color-f32.gguf` | **aborted** | flattened kernel in cache — fixed |
| pan | `pan-x4-f16.gguf` | ok | clean both ways |
| swinir | `swinir-light-x4-f16.gguf` | ok | clean both ways |
| tbsrn | `tbsrn-telescope-f16.gguf` | ok | clean both ways |

**esrgan — `GGML_ASSERT(cgraph->n_nodes < cgraph->size)`.** `esrgan_prep_conv`
already reshapes a flattened weight correctly, so the layout was never the
issue; the graph budget was. Measured on the 18-conv x4 model at 64×32: f32
builds **283** nodes against a `n_convs*12+100 = 316` budget (33 to spare),
but a quantized GGUF builds **335** — the dequant cast plus `ggml_cont` per conv
add ~3 nodes each — overflowing by 19. Budget is now `n_convs*16+128`
(~24 % headroom over the quantized measurement); it is graph metadata only, so
over-reserving costs nothing. q8_0 now matches f32 at cosine `0.999998`,
PSNR `51.89 dB`. **q4_k runs but degrades sharply — PSNR `29.55 dB`,
max_abs `91/255`** on a 2 MB network; treat q8_0 as the usable quant here.

**scunet — `GGML_ASSERT(a->ne[2] == b->ne[2])`.** This one *is* the flatten. The
persistent kernel cache in `scunet_init` copies the source `ne` verbatim
(`{t->ne[0], t->ne[1], t->ne[2], t->ne[3]}`, commented "ggml-native, as-is"), so
a flattened weight is cached as `[K*K*IC, OC, 1, 1]` and `ggml_conv_2d` sees
`ne[2]==1` instead of IC. The bytes are still in ggml kernel order, so
`scunet_run_conv` now restores the shape from the call-site dims. Conventions
were *measured* on the working f32 path rather than assumed — plain conv is
`[kw,kh,ic,oc]`, `conv_transpose_2d_p0` is `[kw,kh,oc,ic]` (ic=128 oc=64 →
`[2,2,64,128]`). q8_0 now matches f32 at cosine `0.999999`, PSNR `60.54 dB`,
max_abs `1/255`.

Regression control for both: the f32 output is **byte-identical** before and
after each patch, so neither touches the working path.

**The first version of that guard was worthless and it is worth recording why.**
It passed against the unfixed code. The synthetic model's `loc.fc2.weight` was
all zeros ("bias will provide the initial grid"), so the predicted points were
`fc2.bias` alone and did not depend on the conv stack at all — every assertion
downstream was blind to the channel count. The instrumented `channels=1` print is
what exposed it, not the green result. `fc2.weight` now carries small non-zero
random values so the conv stack actually reaches the output. A test that cannot
see the defect is not a test, and a passing new guard should be distrusted until
it has been observed failing.


## h2ovl-mississippi-2b — the degenerate output is NOT a graph bug (2026-08-02)

Two Kaggle runs under the full harness regime settled where this model actually
breaks. Recorded because the three standing suspects in PLAN were all
graph-level, and the evidence rules the graph out.

**`${KAGGLE_ACCOUNT}/h2ovl-2b-convert` failed on purpose.** Its decoded-output gate fired —
`rc=0` but **29 characters for a full page** — and it exited rather than publish.
No repo was created. A conversion that produces a loadable, structurally valid
GGUF (565 tensors, `use_msac` preserved, no missing LLM matrices) is not a
cleared model, and this is the gate doing its job.

**MSAC is eliminated as the cause.** The same run logs
`internvl2_ocr: MSAC two-scale tiling` and `606x1000 → 19 tiles (3x2 grid,
448px)`, so the two-scale tiling added in `45dfc704` demonstrably runs — and the
output is still degenerate. That was one of the three recorded suspects.

**`${KAGGLE_ACCOUNT}/h2ovl-2b-parity` then baked the reference and ran the diff:**

| stage set | result |
|---|--:|
| f16 vs `-ref.gguf`, **27 stages** | **cos_min `0.999972`** |

So vision encoder, projector, `llm_embed` and the first LLM decoder layers all
reproduce the Python blueprint to ~1e-5. **Scope, stated precisely so this is not
over-read:** the harness runs a synthetic gradient image and a 5-token synthetic
sequence with `--max-llm-layers 4`. It therefore does NOT cover the full 24-layer
stack, the real prompt tokens, sliding-window attention (never engages at T=5),
sampling, EOS handling, or detokenisation.

Within that scope the ported compute is correct, which relocates the bug to the
harness-blind zone (dev guide HARD RULE #3b) and matches the recorded rule
*"cos=1.0 but greedy diverges ⇒ the bug is the sampling loop, not the graph"*.
Remaining suspects, reordered by this evidence:

1. the Danube-1.8B chat/prompt template (most likely — it is the one thing the
   diff harness cannot see and the one thing H2OVL changes vs InternVL2)
2. EOS / stop-token id
3. the greedy/sampling loop and detokenisation

Dropped: Mistral sliding-window attention and the 32H/8KV GQA ratio — the
attention math is inside those 27 passing stages.

Artifacts: the reference is checkpointed unconditionally (it costs a full run to
produce) at **`cstr/crispembed-regression-fixtures`**, path
`internvl2/h2ovl-mississippi-2b/ref.gguf` (107 MB) — a new fixtures dataset
mirroring CrispASR's convention. Model artifacts stay unpublished: f16 4421 MB,
q8_0 2186 MB, q4_k 1391 MB all exist in-kernel but none may ship until the
decoded-output gate passes.


## h2ovl-2b — two independent defects, and a corrected metric (2026-08-02, local)

### Correction to the "27 stages" figure

`test-internvl2-diff` printed a row for **every** LLM layer even when the
reference held fewer. A reference dumped `--max-llm-layers 4` therefore produced
20 rows of `cos=1.000000 max_abs=0.000000 FAIL` — comparisons against an absent
tensor. That is why the parity kernel reported "27 stages": 7 real, 20 fabricated.
Fixed (`ref.has(name)` guard); the same diff now reports 7.

The f16 verdict survives the correction: the fakes report exactly `1.000000`, so
a `cos_min` of `0.999972` must have come from a real stage, i.e. all 7 real f16
stages passed. But the count was wrong and any future automated gate reading that
output would have been diluted by 20 free passes.

### q4_k destroys this LLM; f16 does not

Same reference, same binary, `h2ovl-mississippi-2b`:

| stage | f16 (Kaggle) | q4_k (local) |
|---|--:|--:|
| vis_patch_embed | — | `0.999999` PASS |
| vis_proj_output | — | `0.998630` FAIL |
| llm_embed | — | `0.999361` PASS |
| **llm_layer_0** | — | **`0.594995`** FAIL |
| llm_layer_1 | — | `0.217947` FAIL |
| llm_layer_2 | — | `-0.268615` FAIL |
| llm_layer_3 | — | `-0.279113` FAIL |
| **min over the 7 real stages** | **`0.999972`** | **`-0.279113`** |

Vision survives quantization and the token embedding is fine, then the decoder
collapses from the very first layer and goes anti-correlated by layer 2. That is
not quantization drift — f16 is clean at 1e-5 through the same stages — so the
q4_k recipe is wrong for this architecture (2560d, 32H/8KV ⇒ head_dim 80,
vocab 32010). The per-backend quant rules in `tools/quantize.cpp` are the place
to look; **do not ship a q4_k for this model.**

### The template fix is confirmed at the plumbing level, not yet at the output

With `5f617351`, the h2ogpt2 template is selected correctly on the published
q4_k (`no <|im_start|>/<|im_end|> in vocab but <|end|>=32009 present`) and MSAC
runs (`19 tiles (3x2 grid, 448px)`). Decoded output changed character: from a
single repeated token to **"The text is in English."** — a coherent, well-formed
reply. The model is now answering a prompt instead of emitting noise, which is
what the fix was supposed to achieve.

It is still not OCR, and there are two live explanations that this run cannot
separate, because the only artifact small enough to fit locally is the one with
the broken decoder:

1. the q4_k decoder collapse above, and
2. the instruction: we send `"OCR this image."`, while the model card drives it
   as `<image>\n{question}` with prose instructions ("Please describe the image
   in detail"). The image block placement already matches the card.

Next: run the gates at q8_0/f16, where the decoder is intact. Blocked locally on
disk (1.5 GB free, q8_0 is 2.3 GB); the parity kernel is computing both.


## h2ovl-2b — resolved, and the quant ladder (2026-08-03)

### Invocation: three defects, all required

Nothing here was a graph bug — `test-internvl2-diff` was clean at f16 the whole
time. The failures were all in the harness-blind zone:

1. **Wrong chat template** (`5f617351`, mine). The checkpoint declares
   `template: h2ogpt2` (`<|prompt|>…<|end|><|answer|>`); `build_prompt()` emitted
   InternVL2 ChatML. This vocab has no `<|im_start|>`/`<|im_end|>`, so
   `add_special(-1)` dropped every role marker silently.
2. **Spurious BOS + terse instruction** (`fcebf561`, parallel session).
   `add_bos_token: false` upstream; and `"OCR this image."` is too weak. Their
   2×2 A/B showed neither fix works alone.
3. **BOS default evaluated before vocab inference** (`98c2ae21`, mine). (2) only
   took effect for GGUFs carrying `internvl2.chat_template`. Without the key,
   `h2ogpt2` is unknown until `build_reverse_map()` scans the vocab — which runs
   *after* the default — so BOS stayed on. **Every published artifact is in that
   state.** Measured on the published q8_0: defaults → EMPTY output;
   `CRISPEMBED_INTERNVL2_ADD_BOS=0` → full transcription. After reordering,
   defaults transcribe.

Corroborating evidence that vision was never at fault: with only fix (1), the
same build reads `fox.png` as `The quick brown fox jumps over the lazy dog. 12345`
— exactly right. The full-page "serene landscape with a winding river" output was
confabulation on a hard page with a weak instruction, not a blind model.

### Quant ladder — Q8_0 is the floor for THIS checkpoint

Same reference, same binary, 7 real stages:

| precision | size | llm_layer_0 | llm_layer_2 | verdict |
|---|--:|--:|--:|---|
| f16 | 4421 MB | 0.999972 | 0.999972 | transcribes |
| **q8_0** | **2186 MB** | **0.998033** | **0.995498** | **transcribes** |
| q4_k + attn held Q8_0 | 1578 MB | 0.922039 | 0.543576 | still wrong |
| q4_k | 1391 MB | 0.594995 | −0.268615 | anti-correlated |
| q6_k | 1792 MB | — | — | **fails to load** |

Not a shape problem: every `ne[0]` involved (2560, 6912) is 256-divisible, so
Q4_K applies cleanly and still wrecks the decoder. Holding attention at Q8_0
recovers about half — kept, since it is cheap — but is not sufficient.

**It does not generalise.** A first version of this guard refused sub-Q8 for the
whole `internvl2` arch; that was wrong and would have broken two working models —
`internvl2-1b` ships q4_k in the registry and OCRs correctly, and `h2ovl-800m` is
recorded verified at q4_k. One measured checkpoint does not license blocking
others, so `tools/quantize.cpp` now **warns** and names the decoded-output gate
instead of refusing.

`vis_proj_output` sits at 0.998630 in every quant and 0.999972 at f16 — the
vision tower is Q8_0 in all of them, which is why the quants are bit-identical
there. Left alone deliberately: q8_0 transcribes correctly, and tuning a
synthetic-gradient cosine when the decoded output already passes is chasing the
wrong gate.


### Corroboration and the sibling regression (2026-08-03)

**Pre-fix baseline, from the parity kernel** (it cloned before the template fix,
so it captured the old behaviour at all three precisions on the same page):

| precision | pre-fix decoded output |
|---|---|
| f16 | `within.` (7 chars) |
| q8_0 | `withinself.` (11) |
| q4_k | `.assistant.assist.ass.assass.` (29) |

Two things fall out. f16 was degenerate too, so this was never a precision
problem. And the q4_k output is leaking the literal token **`assistant`** — the
ChatML role word being fed to a model that never saw it, which is the root cause
printing itself.

⚠ One number does not reconcile: that run reports q8_0 `cos_min 0.905481` where
the same comparison locally gives `0.988750`. Different backend (Kaggle CPU vs
Metal) and its count still included the 20 fabricated rows. The ladder's shape
agrees across both; neither figure should be quoted as exact until re-run on one
backend.

**Sibling regression check.** The BOS-ordering change alters the default for
every h2ogpt2 checkpoint, so `h2ovl-800m` (q4_k, in the registry) was re-run:

- `fox.png` → `The quick brown fox jumps over the lazy dog. 12345` — exact
- full page → **1748 chars**, opening `These two girls had been above an hour in
  the place…`, hyphenation preserved

So the 800m is unaffected and still correct **at q4_k** — which is the concrete
evidence that refusing sub-Q8 arch-wide would have been wrong, and that the
2b's collapse is checkpoint-specific rather than a property of the family.


### The q8_0 cosine gap: reconciled, and it is the harness input, not a CPU defect (2026-08-03)

The unreconciled figure above is explained. Same binary, same files, only the
backend varies:

| stage | Metal | CPU (`INTERNVL2_OCR_FORCE_CPU=1`) |
|---|--:|--:|
| vis_patch_embed | 0.999999 | 1.000000 |
| **vis_proj_output** | **0.998630** | **0.912992** |
| llm_layer_0 | 0.998033 | 0.982747 |
| llm_layer_3 | 0.988750 | 0.962142 |

CPU min is `0.912992` against the parity kernel's `0.905481` — also CPU, on a
different box. Hypothesis confirmed: the gap was backend, and the residual is
CPU-implementation/threading variation between machines. Neither number was
wrong; they measured different things.

**It does not reach the output, and that is the part that matters.** The same
CPU path on `h2ovl-800m` transcribes the full page at **1749 chars** against
Metal's **1748**, same text. So the divergence is confined to the diff harness,
whose vision input is a *synthetic gradient* — an out-of-distribution image that
amplifies numerical differences far more than a real page does. That also
explains why `vis_proj_output` reads FAIL against the 0.999 threshold on every
quant while every one of them reads real pages correctly.

Two consequences worth carrying forward:

- **Quote a vision-stage cosine with its backend, or not at all.** A single
  number here is meaningless — the same artifact spans 0.913 to 0.999 depending
  only on where it ran.
- **The 0.999 gate on `vis_proj_output` is mis-calibrated for a synthetic
  gradient.** It fails artifacts that decode correctly, which is a gate that
  cries wolf. Not changed here (a threshold tuned against one model is how
  gates rot); recorded so the FAIL is read as expected rather than chased.

### Registry health after the day's churn

All green, verified rather than assumed:

| check | result |
|---|---|
| SHA-256 pins | 242 pinned, 0 unpinned, `model_hashes.h` current |
| URL reachability | 242 distinct download URLs, **0 non-200** |
| Licence chains | `tests/check_registry_licenses.py` rc=0 |


## Vision-stage parity raised to the f16 ceiling (2026-08-03)

### The bisection that settles it: there is no code defect

The reference had carried `vis_layer_0..23` and `vis_pixel_unshuffle` since it
was baked, and nothing ever compared them — so a divergence between
`vis_patch_embed` (1.000000) and `vis_proj_output` (0.912992 on CPU) had 24
unbisected layers to hide in. The graph already names and `set_output`s every
one; the harness now reads them.

**At f16 every stage passes**: `vis_layer_*` 1.000000 → 0.999902,
`vis_pixel_unshuffle` 0.999691, `vis_proj_output` 0.999974, `llm_layer_*`
1.000000. The port is exact. Two things previously read as bugs are not:

- the "discontinuity" at `vis_layer_12` (0.90 → 0.64, max_abs 5.85 → 26.65) is
  quantization, not a code path — f16 is smooth through it;
- `vis_pixel_unshuffle` at 0.380 was **not** a layout/reshape mismatch, which
  was the obvious reading. It is 0.999691 at f16.

Everything measured was Q8_0 error compounding through 24 residual blocks.

### So the lever is vision precision, and it works

| stage | vision Q8_0 | vision F16 |
|---|--:|--:|
| vis_layer_11 | 0.900823 | **0.999994** |
| vis_layer_23 | 0.924021 | **0.999982** |
| vis_pixel_unshuffle | 0.380373 | **0.999691** |
| vis_proj_output | 0.912992 | **0.999974** |

Every vision stage now PASSes on CPU, the backend that was worst. 2186 → 2471 MiB
(+13%), and the page still transcribes. The decoder stays Q8_0: its stages are
0.98/0.96 and the output is right, while F16 there means the 4.4 GB file.

### Scoped to the Q8_0 target, because the first version was wrong

Applied to the whole arch, this rule took **`internvl2-1b` from 758 MB to
1135 MB** — the quantize step *inflating* the edge/WASM model 1.5×, defeating
the only reason that artifact exists. Now gated on `ftype == Q8_0`: the quality
tier buys parity, Q4_K stays the size tier. Verified both ways — edge q4_k gets
0 vision→F16 conversions, h2ovl q8_0 gets all 98. `CRISPEMBED_QUANTIZE_NO_VISION_F16=1`
bisects it without a rebuild.

That is the second rule this session that had to be narrowed after measuring a
sibling; the pattern to watch is a rule derived from one checkpoint being
applied to a family whose members have different goals.

### Shipped

`cstr/h2ovl-mississippi-2b-crispembed-GGUF` q8_0 replaced in place
(2591566112 bytes, sha `497cd047…`, verified byte-identical to the local file),
pin regenerated, 242 pinned / 0 unpinned.


## h2ovl-800m brought up to the same standard (2026-08-03)

The 800m shipped as q4_k only, with **no reference at all** — so its parity had
never been measured, only its decoded output eyeballed. Ran the full regime
locally (it is small enough: f16 is 1853 MB): convert → bake reference → quantize
→ per-stage diff → decoded output.

**f16 — the port is exact here too.** `llm_embed` and `llm_layer_0..3` are all
1.000000; `vis_proj_output` 0.999701. Two stages sit just under the gate —
`vis_layer_23` 0.998665 and `vis_pixel_unshuffle` 0.998199 — which is f16-vs-f32
rounding against a float32 numpy reference, the same class as the 2b, not a
defect.

**q8_0 with the vision tower at F16** reproduces the f16 vision numbers exactly
(0.998665 / 0.998199 / 0.999701), confirming the new rule does what it claims on
a second checkpoint.

### The finding worth carrying: the synthetic probe does not track decoded quality

| model / precision | llm_layer_2 | decoded page |
|---|--:|---|
| h2ovl-2b q4_k | **−0.268615** | fluent but wrong |
| h2ovl-800m q8_0 | **+0.494781** | **transcribes, 1764 chars** |

Two comparable-looking cosines, opposite verdicts. The 800m q8_0 shows
`llm_layer_1..3` at 0.70 / 0.49 / 0.66 with max_abs ~22 and still transcribes the
page correctly; the 2b q4_k at a numerically similar magnitude produces
confident nonsense.

The distinction that survives is **sign**: the 2b q4_k is *anti-correlated*
(−0.27), meaning the signal inverted, while the 800m is *degraded but aligned*
(+0.49). A per-stage threshold alone would have rejected a good artifact and,
at a slightly different cut, accepted a bad one. This is the concrete case for
why the decoded-output roundtrip is the gate and the cosine is the bisection
tool — exactly what HARD RULE #3 says, now with a counterexample in-repo.

**Registry unchanged for the 800m: it stays on q4_k.** That artifact transcribes
(1749 chars, fox exact) at 676 MB against the q8_0's 1175 MB, and this is the
edge/WASM model. The q8_0 is published as a quality tier, not promoted.


## CORRECTION: I was reading a per-row worst case as tensor parity (2026-08-03)

`Report::cos_min` is the **minimum cosine over rows**. On the diff harness's
5-token synthetic probe, one fragile token position sinks it while the tensor as
a whole matches. I quoted it as if it were the stage's parity for most of this
session, and built a conclusion on it that was wrong.

`Report` has always carried `cos_global`, `mine_norm` and `ref_norm`; **no print
site ever showed them** — so HARD RULE #2b ("cosine is scale-blind, always read
`|mine|` vs `|ref|`") was being violated by the tool itself. Every internvl2
print site now emits `cos_min`, `cos_glob`, `max_abs`, `|mine|`, `|ref|`.

### What the missing columns were hiding

| artifact / stage | cos_min | cos_glob | \|mine\| vs \|ref\| |
|---|--:|--:|---|
| 800m q8_0 llm_layer_2 | 0.494781 | **0.999975** | 2762.7 / 2779.2 |
| 2b q8_0 llm_layer_3 | 0.962142 | **0.999300** | 20.62 / 20.69 |
| 2b q4_k llm_layer_3 | −0.270306 | **0.968178** | 21.24 / 20.69 |

The magnitudes also explain the "max_abs 22" that looked catastrophic: the
activation norm legitimately jumps **18.85 → 2510** between LLM layers 0 and 1 —
**in the reference too**. This model has massive activations; an absolute error
of 22 on a norm-2510 tensor is 0.9%, entirely proportionate. Without the `|ref|`
column that was unreadable.

### Two verdicts corrected

**h2ovl-800m q8_0 is NOT degraded.** I recorded its LLM as "cratering" at 0.49.
Globally it is 0.999975 — as clean as anything here. The artifact was always
fine; the metric was wrong.

**The "sign is what survives" finding is WITHDRAWN.** I wrote that a positive
0.49 transcribes while a negative −0.27 fails, and that sign was the durable
discriminator. That was pattern-matching on two per-row worst cases. The honest
discriminator is the **global** cosine: 0.999975 (800m q8_0, correct output) vs
0.968178 (2b q4_k, wrong output). Sign had nothing to do with it.

**The q4_k withdrawal still stands, for a properly stated reason.** Not
"anti-correlated by layer 2" — that was `cos_min`. It is `cos_glob` decaying
0.994215 → 0.968178 across just 4 of 24 layers, ~45x the shipped q8_0's error at
the same depth, compounding over the remaining 20, with a decoded output that
was wrong. The decision was right; my justification for it was not.

### Gate note

`is_pass()` is keyed on `cos_min` at 0.999, so on this probe nearly every stage
prints FAIL while being globally excellent — a gate that always cries wolf
teaches people to ignore it. Not changed here: `crispembed_diff.h` is shared by
every engine and re-keying it on one model's evidence is the exact mistake this
session already made twice. Recorded so the FAILs are read correctly, with the
columns now present to do that.


## Full 54-stage trace to the logits (2026-08-03)

The reference had only ever been dumped with `--max-llm-layers 4`, which also
silently skips `llm_output_norm` and `llm_logits` — two stages
`test_internvl2_diff.cpp` already knew how to compare and had never been given
data for. So the harness stopped 20 layers short of the decision boundary. Re-dumped
without the cap: **54 stages** (27 vision + 24 LLM + embed + output_norm + logits),
108 MB, at `internvl2/h2ovl-mississippi-2b/ref-full.gguf`.

Shipped q8_0 (vision F16), CPU, against all 54:

| stage | cos_min | cos_glob | \|mine\| / \|ref\| |
|---|--:|--:|---|
| vis_patch_embed | 1.000000 | 1.000000 | 124.51 / 124.51 |
| vis_pixel_unshuffle | 0.999695 | 1.000000 | 1739.23 / 1739.25 |
| vis_proj_output | 0.999974 | 1.000000 | 183.15 / 183.15 |
| llm_layer_0 | 0.982747 | 0.999863 | 7.77 / 7.79 |
| llm_layer_11 | 0.967229 | 0.999066 | 86.62 / 86.52 |
| llm_layer_23 | 0.525327 | 0.998276 | 980.20 / 961.45 |
| llm_output_norm | 0.629808 | 0.997297 | 323.44 / 331.49 |
| **llm_logits** | 0.613839 | **0.998919** | **1602.46 / 1604.54** |

**The logits — the actual decision boundary — reproduce the blueprint at
cos_glob 0.998919 with magnitudes 0.13 % apart.** That is the first time this
model has been measured there at all, and it is the number that matters: token
selection happens on this tensor.

The `cos_glob` curve declines smoothly and monotonically from 0.999863 to
0.998276 across 24 layers with **no discontinuity anywhere** — the signature of
accumulating quantization error, not a defective op. Every earlier "jump" I
chased (`vis_layer_12`, `llm_layer_1`) was an artifact of reading `cos_min`.

Two things the trace does flag, neither load-bearing today:

- `llm_output_norm` is the weakest global stage (0.997297) and the only one whose
  magnitude is off by more than ~1 % (323.44 vs 331.49, −2.4 % low). The logits
  recover to 0.998919 immediately after, so it is not propagating, but it is the
  one stage worth a second look if this model ever misbehaves again.
- `|mine|` runs 1.9 % high at `llm_layer_23` (980.20 vs 961.45) — the massive-
  activation dimensions amplifying q8_0 rounding. Bounded and self-correcting
  through the final norm.


### f16 ceiling: the port is exact to the logits

Same 54-stage reference, f16, CPU:

| stage | cos_min | cos_glob | max_abs | \|mine\| / \|ref\| |
|---|--:|--:|--:|---|
| vis_proj_output | 0.999974 | 1.000000 | 0.003354 | 183.1485 / 183.1475 |
| llm_layer_0 | 1.000000 | 1.000000 | 0.000004 | 7.7938 / 7.7938 |
| llm_layer_11 | 1.000000 | 1.000000 | 0.000033 | 86.5238 / 86.5239 |
| llm_layer_23 | 1.000000 | 1.000000 | 0.001282 | 961.4495 / 961.4499 |
| llm_output_norm | 1.000000 | 1.000000 | 0.000217 | 331.4937 / 331.4938 |
| **llm_logits** | **1.000000** | **1.000000** | **0.000069** | **1604.5433 / 1604.5439** |

**Every stage passes, `cos_min` included.** The h2ovl-2b port reproduces the
Python blueprint exactly, all the way to the tensor token selection reads. There
is no code defect anywhere in this engine for this model.

That also settles the `cos_min` question directly rather than by argument: at f16
the per-row minimum is 1.000000, so the low `cos_min` values at q8_0 are
quantization landing on numerically fragile rows — not a structural mismatch and
not a harness artifact. And `llm_output_norm`, flagged above as the weakest
global stage at q8_0 (0.997297, −2.4 % magnitude), is exact at f16
(331.4937 vs 331.4938), so that too is quantization, not the norm implementation.

Complete verdict for h2ovl-mississippi-2b:

| precision | logits cos_glob | decoded page |
|---|--:|---|
| f16 | 1.000000 | transcribes |
| q8_0 (shipped, vision F16) | 0.998919 | transcribes |
| q4_k | — (withdrawn) | fluent but wrong |


## Diff-gate regime, and full references for both checkpoints (2026-08-03)

### The gate was right; the regime was unstated

`is_pass()` keys on `cos_min`, and the f16 trace proves that is the **correct**
gate for port correctness: h2ovl-2b at f16 scores `cos_min` 1.000000 on all 54
stages including the logits, so a single mishandled token position would still
fail loudly — which is what this harness is for.

It is the wrong gate for judging a *quantized* artifact, where the question is
"is the damage acceptable", not "is the port correct". The same model at q8_0
reads `cos_min` 0.61 on the logits while `cos_global` is 0.998919 and it
transcribes a page correctly.

So rather than weaken a header shared by every engine on one model's evidence:

- **default unchanged** — 0.999 on `cos_min`; verified f16 still scores 55 PASS
  / 0 FAIL after the change;
- `CRISPEMBED_DIFF_COS_THRESHOLD` overrides the threshold per run, for quantized
  sweeps;
- `is_pass_global()` added for callers whose question is the aggregate.

Additive: no existing engine's verdict moves.

### Both references now reach the logits

Both had been dumped `--max-llm-layers 4`, which also silently drops
`llm_output_norm` and `llm_logits`. Re-dumped and republished to
`cstr/crispembed-regression-fixtures`:

| checkpoint | stages | covers |
|---|--:|---|
| h2ovl-mississippi-2b | **54** | 24 vision + 24 LLM + embed + output_norm + logits |
| h2ovl-mississippi-800m | **46** | 24 vision + 16 LLM + embed + output_norm + logits |

The 2b model repo's copy was replaced too, so neither location hands out a
reference that stops short of the decision boundary.

## CPU baseline of shipped binaries (2026-08-04)

`-DGGML_NATIVE=OFF` is now pinned on every release/wheel leg (#41 — a runner
with AVX-512 shipped a Windows cpu artifact that took SIGILL on Raptor Lake).
This is a **portability** change, not a perf change, and the distinction
matters for every number in this file:

- **ggml-cpu** on x86_64 goes from the runner's `/arch:AVX2` or `/arch:AVX512`
  lottery to a fixed SSE4.2+AVX+AVX2+FMA+F16C+BMI2. Where the lottery had
  landed on AVX2 — which is what the AMD runners give, and what all the
  measurements below were taken on — the emitted code is unchanged.
- **`core/cpu_ops.h`** keeps its SIMD paths. `CRISPEMBED_NATIVE` now follows
  `GGML_NATIVE`, and with native off the crispembed targets are compiled
  `-mavx2 -mfma -mf16c` instead of dropping to scalar, so the `dot_product()` /
  `linear_cpu` AVX2+FMA work recorded above is still in the shipped binaries.
- **linux-arm64** pins `armv8.2-a+fp16+dotprod`, which is what `-mcpu=native`
  was already resolving to on the Neoverse-N1 runners — the dotprod quant
  kernels are retained.

So release timings remain comparable to the AVX2 numbers in this file. What is
gone is the possibility of a release built with AVX-512 kernels: nobody should
benchmark a release artifact and attribute a delta to an ISA the artifact is
no longer allowed to use. Benchmark *local* builds (`-march=native`, the
default) when the question is peak CPU throughput, and say which of the two
you measured.

## SmolDocling DocTags contract fix — stage split after the tiling port (2026-08-04, M1, CPU-only build)

The T15 output-contract fix (added-token vocab restore, reference tiling
preprocessing, max-tokens wiring — PLAN T15) changes the engine's cost
shape: vision now runs N tiles + 1 global view per page instead of one
squashed 512x512, so vision dominates end-to-end time. Measured with
`CRISPEMBED_SMOLDOCLING_BENCH=1`, q8_0, warm, CPU backend (build had
GGML_METAL=OFF; the engine is CPU-hardcoded regardless — see the backend
matrix row):

| fixture | grid (tiles+global) | vision+connector | prefill | decode | total |
|---|---|--:|--:|--:|--:|
| fox.png 800x200 | 1x4 + 1 = 5 | 31,744 ms | 3,760 ms (347 tok) | 1,332 ms (44 tok) | 37,296 ms |

Per-512px-tile SigLIP forward is ~6.3 s CPU — the single dominant cost.
Full pages (12 tiles + global, e.g. 606x1000 scan_page_pd) measured
71-103 s wall end-to-end in the same configuration. Quality on the same
run: fox payload CER 0.86 -> 0.0 (payload exact vs ground truth), prompt
ids byte-identical to the reference processor (347/347). The obvious next
perf lever is the backend port of the SigLIP graph (matrix row TODO):
per-tile vision is compute-bound, exactly the shape that wins on GPU,
while the 135M-LLM per-token decode is the shape recorded as CPU-favored
(see the persistent-decode LEARNINGS entry) — split residency, don't move
the decode blindly.

## SmolDocling vision split residency (G1/F4, 2026-08-05, M1, Metal)

The split-residency port landed: `vis.*` weights go to the GPU backend via
`core_gguf::load_weights_split`, the SigLIP graphs run there, and the
connector + 135M decode + LM head + KV stay CPU. `SMOLDOCLING_FORCE_CPU=1`
/ `--gpu-backend cpu` restore all-CPU. Same-binary interleaved (metal,cpu)
pairs, loadavg-gated, pair 0 discarded, median of 3
(`tests/results/g1/SUMMARY.md` has the full gates):

| fixture | stage | metal | cpu | speedup |
|---|---|--:|--:|--:|
| fox.png (5 tiles) | vision+connector | 1,241 ms | 3,562 ms | 2.9x |
| fox.png | total | 1,876 ms | 4,216 ms | 2.25x |
| scan_page_pd (13 tiles) | vision+connector | 3,163 ms | 14,500 ms | 4.6x |
| scan_page_pd | total | 11,021 ms | 22,681 ms | 2.06x |

Decode step time is unchanged (~12-19 ms both arms — decode never moved).
NOTE the 31.7 s fox vision row above came from a DIFFERENT (CPU-only,
2026-08-04) build; the same-binary CPU baseline today is 3.6 s, so the only
apples-to-apples claim is this table's interleaved pairs. Decoded output:
CPU arm byte-identical to the T15 recorded outputs 5/5; Metal arm
matches/beats the reference implementation on every GT-labelled page, with
one documented CPU-vs-Metal trajectory divergence (receipt_historical,
stripped CER 0.238 CPU vs 0.372 Metal, both better than the reference's
0.493 — Metal F16 activation rounding, same class as deepseek T14/G2).

## Qwen3.5 OCR native recurrence correctness — 2026-10-13

LightOnOCR-3-0.8B native foundation at `63b46720`, actual original Transformers
5.5.4 reference, all work hosted. [ARM checkpoint](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38463754247)
and [Mac CPU multi-batch/chunk boundary](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38464514789) pass.
Reported minimum cosine 1.000000000; actual-checkpoint recurrence output max abs
7.45e-8, native-carried state max abs 1.61e-6, gated norm max abs 7.15e-7;
convolution history exact. Mac synthetic batch-2/65-token state max abs 6.26e-7.
Official cached/full-prefix logits max abs 2.3365e-5 and same argmax after the
reference harness uses actual generation position preparation. No native model
transcript, quantization quality, latency, throughput or GPU claim. Scope and
[stage errors/magnitudes](tests/results/qwen35-ocr/native-core-parity.json) are
recorded in [the port blueprint](docs/qwen35-ocr.md); all trained projection
weights and depth/frontend composition remain subsequent checks.

### Qwen3.5 all 18 trained linear-attention blocks — 2026-10-13

[ARM 38468659301](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38468659301),
source `25169f68`: all **288** comparisons pass using actual GGUF F16/F32
checkpoint weights with F32 projection arithmetic. Each block gets official
normalized input, then computes its projections/core/output and carries **native**
convolution and recurrent states into its cached step. Reported cos_min
1.000000000; max abs 5.3406e-5 (QKV), gated norm 1.5259e-5, output projection
5.2452e-6, convolution history 2.8610e-5, recurrent state 5.0068e-6.
[Per-stage errors and magnitudes](tests/results/qwen35-ocr/trained-linear-parity.json)
preserve the actual limits. This is component parity: full-attention,
residual/FFN depth composition, native vision/frontend, logits and decoded
transcription remain open. No latency, GPU, Q4 quality or whole-model claim.

Supplementary [Mac original-module weighted batch-2 check 38469337004](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38469337004)
passes 288 additional comparisons: 65-token prefill plus cached continuation,
synthetic original HF GatedDeltaNet weights. Reported cos_min1.000000000,
max abs2.5034e-6. [Full evidence](tests/results/qwen35-ocr/synthetic-linear-parity.json).
This checks projection/core/cache batching, not OCR accuracy or timing.

### Qwen3.5 six trained full-attention blocks — 2026-10-14

[ARM 38514712654](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38514712654),
source `771f0bfa`: **150 comparisons** pass against original Transformers 5.5.4,
using experimental F16/F32 GGUF weights and F32 projection arithmetic. All six
blocks cover prefill, native KV-carried continuation and fresh full-prefix;
official normalized inputs are supplied per block. Reported cos_min1.000000000,
output max abs3.5763e-6, gated pooling9.6560e-6, key cache2.2888e-5,
value cache1.9074e-5. [Complete errors/magnitudes](tests/results/qwen35-ocr/trained-attention-parity.json).
Partial 64/256 interleaved RoPE, zero-centered Q/K RMSNorm and per-head query
sigmoid gating are exercised. Component parity alone does not prove native
vision/frontend, decoded transcription, Q4 quality or performance.

### Qwen3.5 composed native decoder — 2026-10-14

[ARM 38514911908](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38514911908),
source `0d33acaa`: **183 comparisons** pass, all 24 composed decoder layers in
prefill/cached/fresh-full-prefix arms, final norms/logits, all native-carried
cache fields and nine generation score vectors. Worst layer-output abs2.0266e-5,
final norm2.0791e-4, vocabulary logits/scores4.8637e-5, cache8.5831e-5.
Reported cosine1.000000000 for hidden/norm/logits, cache minimum0.999999940.
Free-running native-selected IDs match Python **9/9 through EOS248046**;
the official tokenizer decodes these IDs as `Hello OCR  \n12345`.
[Complete evidence](tests/results/qwen35-ocr/composed-decoder-parity.json).
Official merged image/text embeddings and position coordinates remain supplied;
native vision/frontend/tokenizer, image-to-text, quantization and speed remain
unverified. This is a structural F16-weight/F32-arithmetic CPU baseline.

Supplementary [Mac 38515525129](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38515525129)
passes 150 original-module synthetic full-attention comparisons with B2/T65,
different multimodal axes and batch offsets, cached continuation and fresh
full-prefix. Reported cos_min1.000000000, max abs2.3842e-6.
[Complete evidence](tests/results/qwen35-ocr/synthetic-attention-parity.json).
This is batching/causality/rotary correctness, not trained OCR accuracy or timing.

### Qwen3.5 native vision + connected decoder — 2026-10-14

[ARM 38535674747](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38535674747),
source `0902229d`: **37 vision boundaries + 186 connected decoder comparisons**
pass the documented calibrated numerical gates. Native 12-layer vision/merger,
text embeddings, 24-layer decoder, native caches and free-running greedy IDs;
**9/9 IDs through EOS** match Python, vocabulary-score max abs9.2268e-5,
reported cosine1.000000000. Official packed pixels/IDs/positions still supplied;
native image frontend and corpus accuracy/timing remain unverified.

Raw vision max abs0.167755 and final-norm max abs0.006836 are retained, not
called bit equality. An independent original-model F32 CPU backend change gives
raw vision0.193451 / final norm0.005831 with unchanged IDs. Vision gates use
absolute0.002 + twice the named-stage reference variation plus per-patch cosine;
final norms use per-element reference variation. Decoder hidden/cache/logit
absolute0.002 and exact IDs/EOS remain unchanged. Full
[vision](tests/results/qwen35-ocr/trained-vision-calibrated-parity.json),
[connected](tests/results/qwen35-ocr/trained-connected-calibrated-parity.json) and
[independent self-control](tests/results/qwen35-ocr/official-cpu-self-parity.json)
evidence records both strict and calibrated outcomes. Source-weight F32 retention
and precise reductions do not remove the old raw gaps; neither alternative is
promoted. Original experimental file remains1,717,205,376 bytes.

[Mac 38534221704](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38534221704)
passes21 synthetic non-square/multi-frame checks with the original absolute gate
(no calibration data): mincos1.000000000, max abs7.1526e-7.
[Control evidence](tests/results/qwen35-ocr/synthetic-vision-calibrated-comparator-parity.json).
No throughput, latency, GPU or Q4-quality claim.


### Qwen3.5 native multimodal/cached coordinates — 2026-10-14

[ARM 38538187682](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38538187682),
source `ba44114c`, passes188 connected-stage comparisons plus11 exact coordinate
checks using native prefill/full-prefix positions and native cache-length
continuation offsets. The fixture's offset is−56; native greedy IDs remain9/9
through EOS248046. Logit/score cosine is reported1.000000000 and max absolute
error9.22679901e-5, unchanged from the original-coordinate connected baseline.
All-stage cos_min0.999999881, worst absolute0.0068359375 at the final norm; the
existing official F32 self-backend calibration applies there, with strict
absolute0.002 unchanged for other decoder/cache/logit stages.
[Full errors, norms and IDs](tests/results/qwen35-ocr/native-positions-connected-parity.json)
are retained. This is correctness evidence, with no speed/quantization claim.
Official packed pixels, prompt IDs and modality IDs remain; raw-image frontend,
native decoded-text processing and production integration are still pending.

The independent [weight-free Linux run38541059168](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38541059168),
source `9d7b3dee`, passes18/18 original-method position cases with max error0,
including non-square grids, multiple images, negative deltas and cached blocks
of1–4 tokens. Bounds/reset/disabled and malformed-input controls pass.
[Case report](tests/results/qwen35-ocr/independent-positions-parity.json) contains
exact offsets and assertion lines; no multiple-image OCR or speed claim follows.


### Qwen3.5 native RGB/tokenizer boundary — 2026-10-14

[Frontend CI38551847357](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38551847357)
passes nine owned RGB layouts, eleven text cases,5102 original Rust NFC cases and
285 legacy pretokenizer checks. Resized bytes, packed normalized patches, grids,
prompt/token IDs and modality labels match exactly. The initial Unicode16-table
failure is preserved; the serialized tokenizer uses Unicode9.

[Connected CI38547814421](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38547814421)
produces exact9/9 greedy IDs/EOS and decoded text on both owned RGB fixtures.
The resized fixture still fails a strict numeric boundary: layer7 cache keys
max abs0.00201964378 exceeds0.002. Vocabulary-score cosine1 and max abs8.41617584e-5
do not override this failure. Retaining six key matrices at F32 gives0.00202131271,
with no improvement. Original F32 CPU backend variation in the same keys is
0.00162005424, below the gate. The [F32 vision trial38554130487](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38554130487)
passes both fixtures, reducing resized keys to0.00183296204; worst vocabulary-score
error8.17775726e-5, reported cosine1, exact9/9 IDs/EOS and decoded text. Storage is
1,918,139,328 bytes, extra200,933,376 bytes over the metadata-bearing F16 baseline.
The F64 RMS reduction control still fails at0.00202226639; it remains default-off.
Existing vision/final-norm self-backend budgets are unchanged.
[Detailed evidence and limits](docs/qwen35-ocr.md#native-rgbbpe-frontend-lane--2026-10-14).
No API, corpus accuracy, Q4, GPU or latency claim follows from these fixtures.


[Current-source ARM rerun38597484044](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38597484044)
at `937ab2a0` confirms the shared named52-tensor recipe with RMS precision control
explicitly off:189 comparisons per fixture pass, all9 IDs/EOS and decoded text
match, resized keys0.00183296204 and score max abs8.17775726e-5. The numeric gates
are unchanged. [Full repeated evidence](tests/results/qwen35-ocr/frontend-current-source-parity.json).
This completes the experimental frontend lane, with production contexts and
API integration still open.


### Qwen3.5 owning engine context — 2026-10-14

[Hosted ARM38600487132](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38600487132),
source0a5efdc6, passes eight native context cases: raw/file, repeated calls,
interleaved independent contexts and survivor after freeing another, truncation,
grayscale/RGBA and error recovery. Full requests match9/9 IDs/EOS and17 decoded
bytes. Confidence maximum error2.66547188e-7 under the unchanged1e-6 gate; token
probabilities/means include EOS. C header compilation, invalid metadata/weights,
settings/input/reset/master=0 controls pass. [Full evidence](tests/results/qwen35-ocr/context-lifecycle-parity.json).
The explicit F32 vision/F16 text export remains1,918,139,328 bytes. Context-limit
exhaustion, arbitrary-file/corpus coverage, parallel calls, GPU, quantization and
production integration remain unverified; no latency or accuracy claim.

### Qwen3.5 public OCR integration — 2026-10-14

[Hosted ARM38610331501](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38610331501),
source815234d5, passes unified C API, orchestrator ID20, Python/Rust/Dart,
CLI single/stage and HTTP pipeline. An original custom-prompt capture passes189
native stage comparisons, exact9/9 IDs/EOS and17 decoded bytes. Generated-score
reported minimum cosine1.0/max absolute error8.63075256e-5; cache-key maximum
0.00198709965 under unchanged0.002. This narrow margin still needs broader inputs.
Unified C confidence max error2.64690611e-7; custom prompt6.83976417e-8 under1e-6.
C/Python/Dart agree on stage168/cleanup60/params136 bytes; incomplete initial
mirrors were corrected. [Complete prompt errors/norms and public consumer evidence](tests/results/qwen35-ocr/public-integration-parity.json).
The1,918,139,328-byte F32 vision/F16 text export and1024-patch bound remain.
No corpus accuracy, latency, GPU or quantization claim; native Q8/Q4 loading and
mixed precision, broader page validation and publication remain TODO.

### Qwen3.5 Q8/Q4 mixed-precision calibration — 2026-10-14

[Hosted ARM38614951999](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38614951999),
source6b970ea8, passes eight exports including the F16 baseline,32 native cases,
2792 diagnostic vectors and473-tensor type/shape/critical-byte audits per export.
All seven quant recipes preserve41 IDs/EOS/text over original/resized/custom-prompt
and invoice fixtures; paired CER/WER0, all teacher-forced argmaxes equal.
Both new fixtures also pass unchanged strict F16 numerical gates.

| F32-vision recipe | Actual bytes | Min score cosine | Max score absolute error |
|---|---:|---:|---:|
| Q8 text/head | 1,213,238,272 | 0.999463260 | 0.379626036 |
| Q4 text + Q8 tied head | 964,430,848 | 0.949601591 | 4.31327391 |
| Q4 text + F16 tied head | 1,202,818,048 | 0.949943483 | 4.32938337 |
| Q4 text + F16 head/A/B | 1,203,665,920 | 0.949801862 | 4.36433363 |
| Q4 FFN + Q8 attention/F16 head/A/B | 1,320,057,856 | 0.977389455 | 3.2203207 |
| Q4 FFN + F16 attention/head/A/B | 1,538,292,736 | 0.977991045 | 3.21585512 |

Q8 + F16 head is1,451,625,472 bytes/min scorecos0.999561191. Head restoration
adds238,387,200 bytes with little Q4 score gain. A/B adds847,872 bytes without
an improvement here. Attention helps but the tested recipes cost more than Q8.
Q4 FFN error remains even with all attention/head/controls at baseline F16.
[All types/shapes, per-layer/cache errors/norms, scores, IDs/text and raw/paired CER/WER](tests/results/qwen35-ocr/quant-calibration-parity.json)
are retained. Quantized scores exceed F16 tolerance; exact synthetic text is a
bounded result. No latency/corpus claim; weights still materialize as F32.
Next: FFN precision/importance, broader page coverage and row-wise matmul A/B.


### Qwen3.5 native FFN precision/importance calibration — 2026-10-14

[Hosted ARM38627759408](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38627759408),
source af8a7967, passes ten exports/40 native cases/3490 stage vectors and473
logical-shape/type/critical-byte audits per export. All41 generated IDs/EOS/text
match the pinned Python reference per recipe; paired CER/WER0, no teacher-forced
argmax mismatch. Both new fixtures pass unchanged strict F16 numerical gates.
The native observer collects72 FFN vectors over511 activation rows each from six
separate owned calibration images; no Python activation or teacher forcing.
Literal0 registration/runtime bypass and first-image off/on output controls pass.

| F32-vision/Q8-head recipe | Actual bytes | Min score cosine | Max score absolute error |
|---|---:|---:|---:|
| Q8 control | 1,213,238,272 | 0.999463260 | 0.379626036 |
| Q4 control | 964,430,848 | 0.949601591 | 4.31327391 |
| Q4 + FFN down Q8 | 1,008,471,040 | 0.954575598 | 4.49197674 |
| Q4 + FFNs Q6 | 1,032,555,520 | 0.962701976 | 3.45168352 |
| Q4 + FFNs Q8 | 1,096,551,424 | 0.962654233 | 3.33866954 |
| Q4 FFNs + Q8 attention/F16 A/B | 1,081,670,656 | 0.977639556 | 3.25204706 |
| Q6 FFNs + Q8 attention/F16 A/B | 1,149,795,328 | 0.998158216 | 0.887068987 |
| Q4 + native FFN importance | 964,430,848 | 0.949486971 | 5.22058201 |
| Q4 FFNs + Q8 attention/F16 A/B + native FFN importance | 1,081,670,656 | 0.980404854 | 3.0016253 |

Q8 attention/Q6 FFNs saves63,442,944 bytes (5.23%) relative to Q8, with less score
fidelity. Its effective stored types contain no Q4:79 Q8_0,72 Q6_K,36 F16 A/B
controls,286 F32 tensors. Plain Q4 calibration worsens both metrics here;
importance helps the Q8-attention arm at unchanged size. Six calibration and four
evaluation cases share a synthetic renderer family; this is no corpus result.
[All recipes, export hashes, calibration provenance and full stage/output metrics](tests/results/qwen35-ocr/ffn-calibration-parity.json)
are retained. Q8 remains the stronger score control. Next: independent page/corpus
validation for Q8/Q6 and Q8, then memory/performance A/B. Weights still materialize
as F32, native images are bounded to1024 patches, and latency/RAM are unmeasured.


### Qwen3.5 external-document panel — 2026-10-15

[Hosted ARM38674281196](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38674281196),
source d6c89416:90 shared compact/full original anchor arrays exact, three exports,
12 native cases/2586 diagnostic vectors,554 teacher scores per export and473
shape/type/critical-byte audits each. Export hashes equal the preceding sweep.

| F32-vision recipe | Exact IDs/text/stop cases | Exact completed cases of3 | Min score cosine | Max score absolute error |
|---|---:|---:|---:|---:|
| F16 text | 4/4 | 3/3 | 1.000000000 | 0.00144529343 |
| Q8 text | 3/4 | 2/3 | 0.998763442 | 0.680236816 |
| Q8 attention/Q6 FFNs | 2/4 | 1/3 | 0.994996905 | 1.93534493 |

Receipt384-token outputs all truncate inside HTML, despite exact prefix matches.
Q8 form diverges at step75 (paired CER/WER0.117431/0.133333); mixed Q8/Q6 form at10
(0.526606/0.733333), German at8 (0.068966/0.166667). Arabic reaches EOS identically
in all arms. Q8 has two teacher argmax mismatches; Q8/Q6 has six. These fail
reference-output parity; no quantized default or publication is selected.
F16 cache keys exceed the prior0.002 error budget on form0.00295281,
receipt0.00264263 and German0.00622153; some cached values also exceed it.
Final norm error reaches0.0147171 without new official-backend controls for its
qualified budget. Strict original anchor gates remain unchanged. Output equality
does not establish new strict numerical parity; retain these failures.

| Input | Python generate seconds | F16 native seconds | Q8 native seconds | Q8/Q6 native seconds |
|---|---:|---:|---:|---:|
| Arabic line | 1.326 | 9.998 | 7.095 | 7.996 |
| Form | 12.201 | 225.124 | 124.466 | 172.131 |
| Receipt prefix | 31.092 | 578.030 | 351.114 | 411.234 |
| German header | 3.816 | 37.505 | 27.872 | 29.841 |

Single-run observations only: Python generate excludes processor/model load and
collects scores; native recognize_file includes image decode/preprocess, excludes
context load and teacher probes. Form/German generated counts differ. No speed
ratio or peak-RAM improvement is claimed; native latency remains materially high.
Q8/Q6 is smaller but slower here and preserves fewer outputs than Q8.
Default upstream form output describes a figure; receipt emits truncated HTML.
Raw plain-text annotation CER/WER can exceed1 from insertions and output format;
these are not corpus/benchmark scores or proof that every reference difference
worsens annotation accuracy. [Every transcript, annotation, stop, confidence,
error/norm and timing](tests/results/qwen35-ocr/page-parity.json) is retained.
Next: unrounded-text/official-backend controls, complete receipt decoding at an
adequate explicit cap, and profiling before gated graph/materialization changes.


## Qwen3.5 larger-input operator audit — 15 October 2026

[Hosted38719205543](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38719205543)
at `8418621b`, same1,918,139,328-byte F16-text/F32-vision file and three fixed
form/receipt/German derivatives. These are numerical prefill measurements; no
new timing, memory, full-output or corpus result.

| Existing gate arm | Qualified prefill failures (form/receipt/German) | Worst cache-key error | Minimum reported prefill cosine |
|---|---:|---:|---:|
| Baseline | 5 / 7 / 8 | 0.00622153 | 0.999998808 |
| Precise norm | 1 / 7 / 5 | 0.00534558 | 0.999999106 |
| Precise attention | 1 / 16 / 6 | 0.00410581 | 0.999997556 |
| Both | 0 / 7 / 4 | 0.00408316 | 0.999999344 |

All12 first argmaxes match, but no arm passes all three inputs. Both gates improve
the form while receipt's worst key error worsens from0.00264263 to0.00281432.
Attention alone introduces six late receipt hidden-state failures. Lower maximum
key error across the panel is not sufficient promotion evidence.

All1212 same-input operator comparisons report cosine1.000000000; four repeat
the form block11 FFN-down raw error0.00219727, while the remaining1208 meet0.002.
All2136 vision comparisons pass the existing backend-qualified gate, while raw
composed violations remain39–44 per arm. Precise norm reduces worst same-input
norm error from0.000183105 to0.0000305176 without eliminating composed cache
failures. Baseline scalar results exactly reproduce all231 previous measurements;
expanded reference anchors and observer-off native outputs are exact. The
workflow remains failed with all67 qualified prefill failures retained, and
runtime defaults stay unchanged. [Full errors, norms, controls and verdicts](tests/results/qwen35-ocr/vision-operators.json).


## Qwen3.5 conditional native block replay — 15 October 2026

[Hosted38726666455](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38726666455)
at `7437aed1`; same weights and document derivatives. All678 exact native/identity/
residual controls pass. These are conditional numerical measurements, not new
end-to-end recognition or timing results.

| Input | Baseline composed layer11 max error | Layer11 with original block input | Merger after original block10 suffix input | Ordinary baseline merger |
|---|---:|---:|---:|---:|
| Form | 0.136475 | 0.007202 | 0.000013590 | 0.000139356 |
| Receipt | 0.441040 | 0.005859 | 0.000028491 | 0.000193000 |
| German header | 0.954773 | 0.006104 | 0.000028849 | 0.000095248 |

The combined-precision arm's isolated layer11 errors are0.006714/0.005615/
0.004700. Across both arms, all66 independent blocks0–10 outputs meet raw0.002,
while all six block11 outputs fail it. Block-input cosine reports1.000000000;
that does not remove the absolute failures.

Resets are not uniformly beneficial. Baseline receipt reset4 produces layer11
error1.116821 versus its ordinary0.441040; German reset0 gives1.288086 versus
0.954773. Both exceed existing qualified vision budgets. All31 ordinary prefill
failures (20 baseline,11 combined) remain exactly unchanged; all six first
argmaxes match. The audit exits nonzero after retaining all33 qualified failures.
Native rotary values remain in these experiments, so exact original-geometry
isolation and a usable runtime correction remain pending.
[All2058 stage vectors,678 controls and negative results](tests/results/qwen35-ocr/vision-blocks.json).

## Qwen3.5 original-statistics candidates — 15 October 2026

[Hosted38739442000](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38739442000)
at `c55832bc`, unchanged weights and original references. These conditional
component results do not establish composed OCR parity.

| Candidate | Exact original norm outputs | Largest output error |
|---|---:|---:|
| Four-lane Welford | 75/75 | 0 |
| Eight-lane Welford | 0/75 | 0.0000457764 |
| Sixteen-lane Welford | 0/75 | 0.0000610352 |
| Original moments + fused affine (test-only) | 75/75 | 0 |
| Original moments + split affine (test-only) | 0/75 | 0.00000762939 |

Four-lane means/rstds also match 75/75 each. Reported output cosine is
1.000000000 for all candidates, including non-exact ones. All 75 F64 native
reconstruction controls pass; all 75 F32 controls fail by up to 0.0000305176.
F32 candidate measurements cannot be represented as validated native baseline
statistics. Ordinary prefill reproduces its 20 failures exactly.
Original Python/native-rotary block errors reach 0.00109863/0.000732422/
0.000732422 for form/receipt/German. No timing or full decoding improvement.
[Raw results, failed controls and unchanged budgets](tests/results/qwen35-ocr/norm-statistics.json).

## Qwen3.5 gated cascade runtime — initial 15 October 2026

[Hosted38759613908](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38759613908)
at `16e3399d`. Same original references and weights; no budget change.

| Arm | Form failures | Receipt failures | German failures | Worst cache-key error |
|---|---:|---:|---:|---:|
| Literal0 baseline | 5 | 7 | 8 | 0.00622153 |
| Cascade | 0 | 6 | 5 | 0.00549555 |
| Cascade + precise attention | 3 | 7 | 4 | 0.00423408 |

All nine first argmaxes match. All75 actual cascade norm outputs on original
inputs are exact, cosine1.000000000/max error0. All three small-document arms
match original IDs/text/EOS, with17 UTF-8 bytes. All231 prior baseline records
remain exact. The earlier combined F64 precision arm had0/7/4 failures and worst
key0.00408316; the new path is not uniformly better. All75 F32 reconstruction
controls still fail despite explicit fused variance accumulation. These failures
remain invalidating controls and are retained separately from candidate/native
agreement. No large-document decode, speed, peak-memory or default promotion.
[All2,979 vectors and negative results](tests/results/qwen35-ocr/cascade-norm-initial.json).

The cascade merger maximum errors are0.000208378/0.000286222/0.0000984641
for form/receipt/German, versus baseline0.000139356/0.000193000/0.0000952482.
All three are larger despite fewer strict prefill failures. Receipt logit max
error also rises from0.000143051 to0.000219464. These non-monotonic results are
part of the candidate's limits, not evidence for an overall quality promotion.

## Qwen3.5 verified native norm controls — 15 October 2026

[Hosted 38764189561](https://github.com/CrispStrobe/CrispEmbed/actions/runs/38764189561)
at `65c859b2` repeats all 693 earlier prefill measurements exactly. Failure counts
and merger/logit trade-offs in the preceding table are unchanged. All 225 native
norm-output controls now pass, including 75 F32 controls after explicit split
variance multiplication/addition. All 75 fused contrasts retain nonzero errors
(up to 0.0000305176) and exactly reproduce the previous fused measurements.
[GCC 13.3 AArch64 disassembly](tests/results/qwen35-ocr/norm-codegen.json) confirms
split variance vector products at width 768 and fused affine.

Actual cascade norm outputs on original inputs remain 75/75 exact, cosine1.0 and
max error 0. Three actual small-document arms again match all IDs/text/EOS. All
3,204 vectors are retained; the job exits1 for 45 known prefill comparisons, with
zero failed native controls. No thresholds, defaults, large-document quality or
performance claims change. [Final measurements](tests/results/qwen35-ocr/cascade-norm.json).

## Ovis native numerical baseline — 24 October 2026

[40041958521](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40041958521) at `cc038b0041e6ace09cf413dc18aafccdd1b31c35`
retains all871 prior NPY members byte-identically and adds exactly72 cache
states, completing943 frozen fields. Native12/14 arms pass: delta, all four
decoder input paths and context controls in both F32/F16. Each fully composed
decoder compares189 stages; maximum absolute errors are0.00180101395 F32 and
0.00139713287 F16. Both produce the original nine IDs/EOS and
`Hello OCR\n\n12345`. The two vision arms fail unchanged calibrated budgets:
first actual failing operations are F32 block11 up projection (0.018119812)
and F16 block11 norm2 (0.00448036194). Final block maxima are0.0943603516 and
0.114868164 against a reference norm46262.3. Printed cosine1.0 does not waive
these failures; merger errors below4.1e-5 and decoded agreement remain scoped.
[Initial numerical evidence](tests/results/qwen35-ocr/initial-ovisocr2-model-vision-failure.json)
records raw budget flags, original self-variation, all14 outcomes and remote
artifact identities. Preserve the complete reference; subsequent native work
reuses it without HF recapture. No model alias, weights publication or full-model
qualification follows.

## Ovis existing precision A/B — 24 October 2026

[40047163838](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40047163838)
atdf65e911 completes all twelve F32/F16 vision arms with37 raw vectors each and
byte-integrity controls. Both baseline arms reproduce every original metric and
failure exactly. `both` (precise norm and attention) and `cascade_precise_attn`
pass all37 unchanged backend-calibrated comparisons in each precision; other
presets fail and remain retained. Independent review checks the full small ZIP,
all twelve logs/manifests,444 vector declarations and live artifact metadata.
Large vectors remain remote and were not independently downloaded.
[All arm metrics, raw flags, artifacts and review](tests/results/qwen35-ocr/ovisocr2-vision-ab.json).

`both` is selected for full replay: its merger maximum errors1.80006027e-5 F32
and2.36034393e-5 F16 are the lowest in the panel; cascade/precise attention has
lower block11 up errors but higher merger errors and remains available. Four
strict0.002 exceedances (block11 up, activation, down and layer output) remain
in every passing arm; existing original-backend variation budgets pass without
any changed threshold or comparator. This is component evidence, not decoded
quality. Baseline/two-forward test wall times33.98/34.33 seconds versus selected
60.67/60.77 include loading, dumps and controls; one case is not production latency.


## Ovis full native and public audit — 24 October 2026

[Native40049244654](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40049244654)
at a2a17735 passes all fourteen F32/F16 arms against the unchanged943-field
reference: delta state/reset, vision, prepared decoder, native vision/positions,
full frontend and owning-context lifecycle. Each full frontend has189 comparisons;
minimum printed cosine0.99999994 and maximum absolute errors0.0016772747 F32 /
0.00183558464 F16. Actual nine IDs end at EOS248046 and decode exactly to
`Hello OCR\n\n12345`. Context confidence maximum error is2.62314e-7. Existing
vision backend budgets pass; the four raw strict0.002 exceedances remain visible.
[Reviewed producer and limits](tests/results/qwen35-ocr/ovisocr2-model-audit.json).

The F32/F16 frontend command walls60.87/64.23 seconds include loads, raw dumps
and controls. Context walls238.48/364.38 seconds include repeated initialization,
multiple contexts and recovery. These are audit-command costs, not production
OCR latency. This replay does not record its own CPU fingerprint; do not infer
cross-hardware speed from its original reference CPU metadata.

[Public40053283383](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40053283383)
at b33c5bad passes27 arms across C/Python/CLI/HTTP/Rust/Dart. Actual text is exact;
C mean confidence0.9953882694244385 and printed CLI0.995 differ0.0003882694,
within the pre-existing0.0006 formatting allowance. The six interfaces establish
one-image reachability, gate/profile/prompt rejection, ABI layout and model-cache
recovery. They do not establish eleven-case task quality or expose public token
IDs/stops. [Full public evidence](tests/results/qwen35-ocr/ovisocr2-public-surfaces.json).

## Ovis frozen original HF quality — 24 October 2026

[Original40054043629](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40054043629)
at a0784b19 completes all eleven cases on the frozen pixels, before native
candidate task outputs. All reach EOS248046 without caps; all eight synthetic
cases have WER0. The three realistic documents remain a bounded evaluation.

| Original HF document | Actual tokens | Raw CER / WER | Parsed content CER / WER | Generation wall seconds |
| --- | --- | --- | --- | --- |
| Historical receipt | 882 | 1.34114583 /0.74305556 | 0.05338542 /0.22222222 | 149.6715 |
| Two-column page | 697 | 0.13518953 /0.18705036 | 0.11070111 /0.18525180 | 117.7048 |
| Inventory table | 174 | 1.27272727 /0.625 | 0 /0 | 32.2243 |

Inventory has15/15 exact controlled cells. Raw errors retain actual Markdown/HTML;
the separately frozen Ovis integer-border presentation view parses tables while
preserving the strict-v1 receipt/inventory parse failures and raw metrics.
Actual CPU is AMD EPYC9V74, four logical/affinity CPUs with two OMP/MKL/OpenBLAS
threads. Process high-water RSS5601852KiB includes the loaded original model
and is a per-case upper bound. Generation timing includes confidence extraction
and decoding, excludes processor preparation; it is not directly comparable to
GPU engine or native initialization/audit-command timings. No native task or
quantized quality claim follows from these original-only scores.
[Full original outputs, source hashes and independent review](tests/results/qwen35-ocr/ovisocr2-original-quality.json).


## Ovis first native F16 task quality — 24 October 2026

[40056641800](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40056641800)
at638380f6 matches every original HF token ID/raw/processed text on all eleven
frozen inputs:1841 generated IDs, eleven EOS248046 completions, no caps, eight
synthetic WER0 cases and15/15 inventory cells. All raw/content CER/WER values
match the original table above, including its recognition errors. Selected-token
probability maximum absolute difference is0.00012046128 and per-case mean maximum
is0.00001599052; score objects retain these actual confidence differences.
The original comparators and raw vision exceedances are unchanged.
[Full frozen first F16 outputs and review](tests/results/qwen35-ocr/ovisocr2-f16-quality.json).

| Native F16 case | Recognition wall seconds | Initialization seconds | Actual tokens |
| --- | ---: | ---: | ---: |
| Hello OCR | 51.1448 | 0.4217 | 9 |
| Historical receipt | 1375.8779 | 0.4082 | 882 |
| Two-column page | 1110.8849 | 0.4151 | 697 |
| Inventory table | 293.4648 | 0.4036 | 174 |

All eight synthetic recognition walls range46.94–62.16 seconds. Actual CPU is
AMD EPYC7763, four logical/affinity CPUs with two OMP/MKL/OpenBLAS threads;
child-process high-water RSS3533312KiB (3.37GiB) is a per-case upper bound,
not a fresh per-case peak. Recognition walls include native preprocessing,
vision, decoding and confidence, exclude initialization. The HF EPYC9V74 run
and its processor-excluding boundary differ: do not claim a same-host speed
ratio. Native latency is substantial despite decoded parity. Profile separately
and measure gated unchanged-output alternatives before optimization/default
changes; do not repeat this qualified first F16/reference panel merely for timing.

Quant short host controls reuse this first eleven-case F16 evidence and still
run every candidate on all eleven inputs. One same-run control cannot establish
all-case cross-host F16 equivalence or causal document speed. Keep explicit full
host controls available and preserve all candidate timings/CPU/RSS separately.


## Ovis protected Q8 — complete negative result, 24 October 2026

[40061433357](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40061433357)
at8b421ba5 measures1251261952-byte Q8 against1717222848-byte F16. All473 tensor
names/shapes match;150 eligible F16 matrices become Q8_0, all323 other records
retain their types/hashes. Vision, embedding, norms and recurrent A/B gates are
protected. First captured decoder error0.00376427174 with min cosine0.999920726
fails the unchanged0.002/0.99999 gates;183/189 metric verdicts fail. Numerical
image IDs/text remain exact, but the full two-column output regresses.

All11 candidate cases reach EOS without caps. Ten match first F16 IDs/raw text;
two-column changes697→700 tokens, including `Ipsum`→`Ispum`. Raw CER/WER rise
0.13518953/0.18705036→0.13619591/0.19064748; parsed content CER/WER rise
0.11070111/0.18525180→0.11170748/0.18884892. Eight synthetic WER0 and15 correct
inventory cells do not qualify this candidate. It is rejected for both numeric
and document nonregression. [Full scores/operands/source proof](tests/results/qwen35-ocr/ovisocr2-q8-quality.json).

Native Q8 recognition walls: Hello48.4166 seconds, receipt917.0298,
two-column755.8296, inventory207.7254. CPU model EPYC7763/four logical and affinity
CPUs/two inference threads matches the earlier F16 model name, but these are
separate sessions and document boundaries are cross-run. Only the single same-run
F16 owned-image control is paired. Retain actual per-case values; no general or
causal document speed ratio follows. Original raw vector dumps were not saved;
the separate candidate-only replay will preserve operation-level diagnostics
without replacing these initial quality/numerical observations.


## Ovis Q8 first projection diagnostic — 24 October 2026

[Candidate-only replay40066576197](tests/results/qwen35-ocr/ovisocr2-q8-raw-diff.json)
uses the exact rejected1251261952-byte Q8 candidate. Source-fed first-block inputs
have max absolute0; first QKV max/mean error0.0564889908/0.00313537405 with minimum
cosine0.999990225 and norms1710.70459/1710.69543. The cosine alone passes0.99999,
but the unchanged absolute0.002 gate fails. Local12/18 and full183/189 metrics
fail; first composed hidden error remains0.00376427174. The single readable-image
nine-ID match does not override the earlier two-column quality regression.
All243 raw vectors are retained remotely with verified manifest shapes/byte
counts; local review used small reports and service metadata only. Four-thread
numerical tests on EPYC9V45 are diagnostic, not production latency measurements.


## Ovis calibrated Q4 — mixed quality, rejected, 24 October 2026

[Actual40066574754](tests/results/qwen35-ocr/ovisocr2-q4-calibrated-quality.json)
measures1119141376 bytes (1.119GB), with72 FFN Q4_K matrices and78 attention
Q8_0 matrices. Four development-only images produce72 importance vectors;
independent GGUF/statistics proof passes. First source-fed QKV max0.0564889908
is unchanged from Q8; first composed hidden error0.021024704/cosine0.998080194
fails unchanged thresholds. The same-run F16 local control passes18/18.

| Document | First F16 content CER/WER | Calibrated Q4 content CER/WER | F16 → candidate tokens |
| --- | --- | --- | --- |
| Receipt | 0.0533854 /0.222222 | 0.0703125 /0.319444 | 882 →468 |
| Two-column | 0.1107011 /0.185252 | 0.0959410 /0.165468 | 697 →699 |
| Inventory | 0 /0,15 exact cells | 0 /0,15 exact cells | 174 →174 |

Inventory raw CER/WER worsens1.272727/0.625→1.278788/0.65625. All11 cases reach
EOS/no caps, eight synthetic IDs/text remain exact. Both original/F16 document
screens fail; improved two-column quality cannot compensate for regressions.

Native recognition walls on EPYC9V45/four logical CPUs/two inference threads:
Hello26.0617s, receipt324.0875s, two-column478.9670s, inventory130.3026s. Collector
145.8085s and quantizer23.9241s are separate command timings. Maximum cumulative
child RSS4342928KiB is an upper bound, including earlier child commands, not a
fresh per-case peak. F16's first panel used EPYC7763; no paired document speed
ratio follows. First-F16 one-case host control is29.2631s. Numerical probes use
four native threads, separately from two-thread quality inference.


## Ovis plain Q4 and completed selection — 24 October 2026

[Plain40066573198](tests/results/qwen35-ocr/ovisocr2-q4-quality.json) measures
1119141376 bytes, same tensor types/size as calibrated Q4 but different bytes.
First QKV max0.0564889908 is unchanged; first composed hidden error is
0.0316588879/cosine0.997843027. F16 local18/18 passes; Q4 local12/18 and composed
183/189 fail unchanged gates. All11 cases reach EOS; nine match first F16 IDs/text.
Receipt content CER/WER worsens0.0533854/0.222222→0.0703125/0.319444; two-column
raw WER0.1870504→0.1942446/content WER0.1852518→0.1924460. Inventory stays15/15.
Native walls on EPYC9V74/two inference threads: Hello33.8184s, receipt404.1246s,
two-column583.3674s, inventory161.5264s; cumulative child RSS upper4343776KiB.
The first F16/calibrated runs used different CPUs; no causal paired speed claim.

| Actual candidate | File bytes | Numerical/task qualification |
| --- | ---: | --- |
| First F16 | 1717222848 | Qualified on the bounded frozen panel; selected |
| Protected Q8 | 1251261952 | Rejected; numerical and two-column regression |
| Attention-Q8 /FFN-Q4 | 1119141376 | Rejected; numerical, receipt and two-column regression |
| Development-calibrated same Q4 recipe | 1119141376 | Rejected; numerical, receipt and inventory raw regression |

[Exact three-attempt selection](tests/results/qwen35-ocr/ovisocr2-quant-attempts.json)
retains every smaller failed candidate; calibration provenance alone is positive.


## Ovis immutable distribution — 24 October 2026

[Published/readback40074370335](tests/results/qwen35-ocr/ovisocr2-publication.json)
serves exactly the already-qualified1717222848-byte F16 at immutable Hub commit
b7229e46f31bcf342d0999966bae8a03bf02bb07. Hosted forced empty-cache download
matches SHA d3a733a5…; independent anonymous small-file/LFS metadata checks pass.
Publication changes delivery, not model arithmetic or the measured CPU latency.
All three smaller candidates stay rejected. Actual alias consumer results follow;
first-F16 recognition errors/latency and1024-patch scope remain as above.


## Ovis published CLI/HTTP consumer — 24 October 2026

[Actual40080458492](tests/results/qwen35-ocr/ovisocr2-published-consumer.json)
at5296e955 builds portable CPU CLI/server in188.843s on AMD EPYC7763,
four logical/affinity CPUs and two inference threads. Two genuinely fresh caches
independently verify all1717222848 model bytes/SHA d3a733a5…. Each API returns
`Hello OCR\n\n12345` with one region. Online/offline CLI mean0.995 differs
from frozen native0.995388269 by0.000388269 (budget0.0006); HTTP0.9954 differs
by0.000011731 (budget0.00006). Offline emits only its single result JSON and
reuses the verified cache. Public APIs expose no token IDs or stop reason.

| Actual arm | Wall seconds | Boundary |
| --- | ---: | --- |
| Fresh CLI alias | 85.692 | Download, initialization and recognition |
| Offline CLI | 54.246 | Initialization and recognition, cached model |
| Fresh HTTP alias | 75.892 | Download, server startup and request |

CLI child RSS upper bounds3477792/3478432KiB are cumulative process-child
high-water values, not isolated inference peaks. HTTP has no equivalent isolated
RSS measurement. The one-image delivery audit is not an eleven-case rerun,
Apple qualification, broad OCR benchmark or recognition-only speed comparison.
All25 native source hashes match the frozen first-F16 quality source. Two
independent reviews verify the small report, all six log hashes, source closure,
binary declarations and unchanged output/confidence gates. Large payload checks
occurred on hosted CI; only small reports/logs were downloaded for review.


## Ovis paired profiling — 25 October 2026

[Actual40171223309](tests/results/qwen35-ocr/ovisocr2-profiling.json), Intel Xeon
Platinum8573C, four logical/affinity CPUs, two inference threads, portable CPU/no
BLAS. Three alternating pairs use fresh processes/contexts and the exact frozen
448×448 image, nine IDs/EOS and selected probabilities. All six outputs/scores
are exact; profiling remains default-off and inference math is unchanged.

| Measurement | Profile off | Profile on |
| --- | ---: | ---: |
| Median recognition | 38.1084s | 38.0580s |
| Range | 38.0379–38.1433s | 38.0431–38.2676s |
| Maximum per-process GNU time RSS | 3474956KiB | 3476856KiB |

Median paired on/off ratio1.000528 is diagnostic overhead, not an optimization
speedup. Model initialization is separate; RSS includes load and recognition.
Median active phase times: vision20.4462s, prefill5.6662s, decode12.0015s.
Vision projection is only about1.31s of its phase; do not attribute its remaining
time to a specific operator without additional counters. Decoder materialization
is about11.1617s versus0.5691s projection compute; eight cached steps materialize
24060624896 F32 bytes (about22.41GiB) including repeated vocabulary-head reads.
Prefill materializes3007578112 bytes and vision394788864. Counters are nested;
source/projection/phase levels must not be summed as independent totals.
No document, Apple/GPU, throughput, paired cross-host or maximum-input claim.

## MI-GAN fixed256 CPU/F32 prototype —26 October2026

[Corrected40344396533](tests/results/migan/native-parity.json), portable CPU,
AMD EPYC9V74 hosted four logical CPUs/two inference threads, passes494 original
float comparisons/eight authored image fixtures. Intermediate max1.77096e-5,
minimum row cosine0.99999998399; worst final max1.40667e-5. Known pixels exact;
filled RGB max1, worst MAE7.12077e-5 and minimum nonexact PSNR89.6055dB.
Recorded ordinary generator time ranges1.03036–1.04097s across these fixtures.
Observed full-case processes take3.93–4.25s with peak RSS2,264,284KiB; this
includes ordinary plus retained-observer graphs/reference comparison. These are
diagnostic measurements, not a paired speedup or a production memory budget.
The original uses four threads; no cross-backend/representative/video claim.

## UltraBERT local RoPE attribution,26 October2026

Actual40336758177/b689f871 uses seven frozen inputs and original functions,
with no checkpoint/full-model forward. All1,344 comparisons/336 bit controls
pass. Worst ordinary coefficient absolute error3.05157e-5; Q1.37925e-4;
K1.61648e-4 (RMS8.86829e-6, original max21.2058); minimum Q/K row cosine
0.999999999867789. All336 frozen/current table fields and source-fed native
Q/K fields are exact. These are local numerical measurements, not a speed,
full-stage parity or task-quality result. Empty rotation is exact, excluding it
as the cause of the earliest empty pre-RoPE Q drift. Preserve historical gates
and prioritize the separately declared complete SciFact audit. See the
[receipt](tests/results/ultrabert/rope-attribution.json).

###26 October — retained successor Linux desktop cross-check

Independent reanalysis of the original40354251257 packaged MiniLM vectors gives
Linux ARM versus x86 max absolute0.00011958926916122437, RMS0.0000396754409811665,
cosine0.9999996977649903 and norms1.00000004334/0.99999986954.
Both use the same pinned model/text; no inference or timing run was repeated.
[ZIP/member identities and limits](tests/results/packaging/successor-desktop-vector-review-repair.json).
The repaired aggregator now applies the unchanged0.002/0.99999 gate across all
four desktops. This two-platform comparison does not close the original negative
batch, qualify a model portfolio or establish final successor release compatibility.

## Actual conditional WASM rounding A/B —26 October2026

[40391544739](tests/results/packaging/wasm-rounding-ab-v1.json) completes all ten
owned cases and unchanged0.002/0.99999 comparisons against frozen native1/2.
The experimental gate remains off. Eight of ten literal1 finals are rejected;
legacy, observer and context controls remain exact. These are numerical controls,
not representative retrieval quality or speed qualification.

| First-sentence stage | Candidate max absolute error |
| --- | ---: |
| Embedding norm | 0 |
| Attention0 | 1.1920929e-7 |
| Layer0 | 9.5367432e-7 |
| Layer1/2 | 5.9604645e-7 |
| Layer3 | 0.00291892886 |
| Layer4 | 0.01997250877 |
| Encoder output | 0.02850568295 |

First-sentence final max0.00156465832/cos0.9999548495 still fails cosine.
Worst final is mixed scripts max0.003993667895/cos0.9997236224. Native recomputed
versus actual captured WASM pre-L2 mean max0.00808028661, norms5.16390589456 versus
5.16081933513. Record this provenance distinction; no captured native mean claim.
Layer3's first differing operator needs same-input attribution before a new fix.

## Initial immutable Mac compatibility —26 October2026

[Mac-only40399358753](tests/results/packaging/successor-mac-only.json), initial40
archive versus released17.12: all50 default/1 IDs/text/EOS/confidences are exact;
legacy0 is retained. The unchanged recognition score is7/50, not a quality gain.
An audit-tool unit bug labeled Darwin ru_maxrss/1024 as MiB; those historical
producer fields are preserved. Correctly normalizing the underlying byte counter
gives per-process peaks118.453125MiB released,119.40625MiB candidate unset,
119.078125MiB literal1 and117.296875MiB legacy0. These include each full50-case
process. No paired timing/memory improvement, portfolio, mobile-device, final
integrated-source or successor-release qualification follows from this diagnostic.

## MiniCPM completed scalar benchmark — 28 October 2026

The unchanged [v3 producer](tests/results/minicpm-ocr/bench-v3.json) at `c9718788`
and [independent source/receipt review](tests/results/minicpm-ocr/bench-review.json)
retain all five cases per arm. Both Q8 thread arms fail patch-shape loading before
inference; this is a format failure and gives no Q8 quality or speed result.
The subsequent quantizer repair and graph replay remain separate.

| Case | F16 vision seconds | F32 vision seconds | F16/F32 vision ratio |
| --- | ---: | ---: | ---: |
| line | 27.700 | 14.051 | 1.97 |
| paragraph | 137.854 | 65.875 | 2.09 |
| table | 140.186 | 66.850 | 2.10 |
| tall page | 260.325 | 130.493 | 1.99 |
| tiny | 29.149 | 14.101 | 2.07 |

Whole CLI totals are2,781.378s F16/no decoder cache and2,309.681s F32 at four
threads; timing-off F16 totals2,791.370s. These are sequential same-job panels,
not repeated alternating trials. F32/F16 timed outputs have ten producer-asserted
exact ID/text flags; actual ID vectors were discarded by that old driver.
Timing-off has five exact text flags and no observed ID proof. Prefill has no
broad F32 advantage: the paragraph/tall/tiny F32 times are slightly higher.

This supports a bounded future cache that promotes the *same* F16 vision values
to F32 once, with explicit memory accounting and decoded/intermediate A/B.
It does not establish that cache's speed or justify a default change. In the
separate initial v2 F16 panel, cached decoding is63.4% of aggregate wall time,
vision21.67% and prefill14.18%; the tiny case's roughly half-time vision share
must not be generalized to the full panel. The stored-type decoder graph remains
the first optimization to qualify.

## Full original MoEdern SciFact baselines — 28 October 2026

The new original-first captures use all300 queries/5,183 documents and exact
float32-dot/float64-sum MaxSim. Source/runtime/weight authentication and13
ordinary/observer/public-slice controls precede each full corpus. Large arrays
remain remote and require hosted rehashing before native replay.

| Original model | NDCG@10 | MRR@10 | Recall@100 |
| --- | ---: | ---: | ---: |
| [1.5M](tests/results/moedern-colbert/scifact-original-1p5m-review.json) | 0.6973488925 | 0.6663637566 | 0.9110000000 |
| [27M](tests/results/moedern-colbert/scifact-original-27m-review.json) | 0.7273556949 | 0.6967632275 | 0.9353333333 |

The1.5M aggregates exactly equal the earlier native quality-only measurement;
this does not establish all-vector/token/ranking parity on the integrated source.
The115M original and full native/Q4 comparisons remain separate pending work.
Six author-score checks per completed model differ from the ranking reduction
by at most4.918e-7. No quantized or cross-client retrieval verdict follows yet.

### Bounded28 October portfolio measurements

WASM F32 same-input operator replay40771950208 passes48/48 comparisons at
0.002 maximum absolute/0.99999 minimum row cosine, after64 exact own-output
byte checks.38/48 comparisons are bit exact; worst absolute error1.9073486e-6
and minimum row cosine0.9999999999999738. Natural layer3 down-projection
still reaches0.003311038 and the old whole-model candidate remains rejected.
Do not turn local positive controls into a composed parity or speed claim;
see [the complete bounded receipt](tests/results/packaging/wasm-f32-operators-v1.json).

Josev's original new20 authored panel scores56/60 fields (English29/30,
German27/30, NOUL20/20, choice18/20, score18/20), request accuracy0.85.
All four misses belong to the ordering stratum. These20 correlated requests
represent10 translated scenario pairs, not60 independent benchmark samples.
Native/Q4 task parity and broad quality remain pending. Independent scalar
softmax reconstruction of retained logits differs by at most1.1437108e-7.
See [the original review](tests/results/josev2b/task-quality-original-review.json).

Josev's first Q4_K four-request replay uses2.94452GB against published F32's
7.65918GB. Plain child wall113.662s/F32 versus95.741s/Q4 and peak RSS6.09090GB
versus1.53205GB include fresh context/model load and the same four requests;
these are bounded diagnostics, not a warm-service benchmark. Quality rejects
the candidate: five discrete decisions match but ordinal errors0.0472567 and
0.0110667 exceed0.001, with203 strict stage negatives. See
[the complete result](tests/results/josev2b/q4k-v4-review.json) before using size
or latency as a reason to promote it. A/B/C sizes remain predictions until
actual quantizer readback and task review.

MiniCPM's completed real-scan nativev2 reports median1,209.31s/page and summed
31,724.57s across20 pages; original comparisons median204.2s. The median paired
wall ratio5.73764 is descriptive across different CPU models (EPYC7B12 versus
Xeon) and different residency (fresh native CLI/context per page versus a
resident original model). It is not a controlled backend speed ratio. Native
per-child RSS is5,049.1–5,145.4MiB; original RSS is cumulative and cannot support
a memory-win claim. Native mean CER0.05147 versus original0.051485, with19/20
ID sequences exact. See [all scopes and limits](tests/results/ocr-real-scans/minicpm-initial-native-v2-review.json).
A controlled plain graph/scalar benchmark remains pending after the seven-arm
continuation; exclude dumps/projection-capture overhead and match model hashes,
threads, hardware and residency before judging production speed.

MoEdern1.5M full source93 corpus replay: all5,483 tokenizations match, but six
of10,966 matrices fail strict F32 parity (worst absolute0.055745665,
minimum row cosine0.974025100). NDCG@10=0.697348892463,
MRR@10=0.666363756614, recall@100=0.911 and top-one agreement1.0 match the frozen
original. No Q4 execution or publication qualification follows from that quality
agreement. See [the authenticated rejection](tests/results/moedern-colbert/scifact-native-1p5m-v3-review.json).
Unlimited mixed-Q4 v3 completes four F16 original ID/full-text controls
(146/138/306/164 IDs;754 total) and16 native forwards with observed/repeat stage
and vision identity. First conversion protection rejects before Q4 inference;
there is no Q4 quality or speed result. The retained first candidate is
6,481,651,840 bytes. [Exact source and rejection](tests/results/unlimited-ocr2/mixed-q4-v3-review.json).

The targeted Unlimited form has934 exact original IDs/full text, CER0.0202,
WER0.0025 and word recall1.0. Fresh native CLI wall307.91s/RSS12821MiB is a
single hosted measurement with different original/native hardware and residency;
no controlled speed or memory comparison is claimed.
[Source and scope](tests/results/ocr-real-scans/unlimited-form-native-review.json).
## Josev protected-precision development result (29 October)

Actual40787077302 preserves a passing227-stage F32 control. A/B/C sizes are
3.613774304 /4.651864544 /5.375381984 GB, with203/201/118 strict stage
failures. C retains316 F32 +118 F16 +8 Q4 tensors; all292 critical tensors
are byte-exact F32. Its first case first fails at layer20: cosine0.99826210,
max error0.110197, RMS0.010144 and original magnitude17.50167. Its ordinal
errors0.001585498/0.000765428 retain the fixed0.001 threshold, leaving the
first negative. All five discrete choices alone do not qualify probability or
ordinal behavior. See the [review](tests/results/josev2b/mixed-recipes-v1-review.json).
No speed claim or published precision follows from these role ablations.

## MiniCPM retained vision limits (29 October)

The [complete138-comparison review](docs/minicpm-retained-analysis-v2-result.md)
retains99 pass/39 strict failures at0.002/0.99999. F32/F16/Q4 first fail at
vision layer26; F32 maxima there are0.01654–0.03345. Q8 first fails at layer0,
max0.09980–0.12817; its worst layer26 error639.711914/cosine0.93838806 is
reported against original magnitude2037.914429. Structural completion and all23
prior decoded-exact arms remain distinct from these failures. No speed or
production-quality improvement follows from this compare-only analysis.

## Ultra retained F32 retrieval boundary (29 October)

[Zero-forward freeze40834743025](docs/ultrabert-retained-freeze-result.md) retains
5483 positive F32 vectors: worst raw absolute0.00109803677/cosine0.999999996825,
normalized max1.09114e-5 and reported300 ranking metrics exact/top1=1. No new
F32 timing, Q4 quality or speed claim follows; the first conservative Q4 model
conversion and686-row shard0 require separate immutable source/model pins.

## MoEdern first strict mismatch after retained comparison (29 October)

The [18-matrix diagnostic](docs/moedern-three-doc-compare-v2-result.md) leaves
12 strict negatives. Fresh original versus retained native agrees for two
documents;24726600 differs in one eligible token, input58/token29084, selected
row57/component19: original0.02338916995 versus native0.00055977370, absolute
0.02282939624/cosine0.9957477159. Capture actual intermediate/selection values
under ordinary-anchor and byte-neutral observation gates before inferring cause.

### 29 October — Josev protected storage versus final task error

[Actual protected recipes](docs/josev2b-protected-recipes-v1-result.md) occupy
3,630,289,376 /4,517,384,672 /5,483,909,600 /4,879,929,824 bytes. Last-pair Q4
with F16 down first fails at layer23 (first-case max0.820132, RMS0.0195813,
cosine0.99865779, original magnitude16.7336); minimum first-failure cosine
across cases0.99848469. Both ordinal errors pass0.001, but probabilities
0.000145704/0.000179201 fail0.0001. Keeping24 down projections F32 changes
these probability errors only~1e-7 on the oldfour. No qualified quantized model
or whole-task/held-out quality improvement is established.

### 29 October — connected norm component recovery does not close full WASM parity

[Actual full norm A/B](docs/wasm-native-order-norm-full-result.md) recovers12
component norms byte-exact and preserves20 native/16 stage anchors and old OFF
bytes, yet16/20 finals and6/16 stages fail. Earliest budget failure layer3:
max0.00291892886/RMS0.00023248944/cos0.999999184331/original magnitude10.50798.
Encoder max0.02850568295/RMS0.00623421436/cos0.999848220828/magnitude5.83756.
First normalized final max0.00156465905/cos0.999954849513 fails cosine. All ten
cases and both native thread targets retain their fixed budgets; no whole-model
accuracy or performance improvement is established by the component recovery.

### 29 October — Josev final-projection storage/quality ablation

[Three actual recipes](docs/josev2b-last-projection-v1-result.md) occupy
4,898,017,760 bytes for either single-Q4/F16-rest model and4,892,512,736 for the
two-Q8/F16-rest model; all292 critical tensors stay F32. Q4 probability maxima
0.000347853/0.000383541 fail the fixed0.0001 screen. Q8-pair worst0.0000433922
passes that limited screen, but75 strict stages and complete JSON/logits remain
negative. First Q8 failure layer23 max0.05596924/RMS0.00155646/cos0.99999103278
against original magnitude16.73357. Only four development cases; no task holdout,
precision selection or publication qualification follows.

### 29 October — Ultra conservative Q4 shard0 numerical boundary

[First686-row result](docs/ultrabert-first-q4-shard0-result.md): raw CLS max2.76205,
RMS0.62445053/cos0.98075227 against maximum magnitude22.56587; normalized
max0.02581254/RMS0.00612673/cos0.98075227 against magnitude0.228689. Both strict
F32 budgets fail.905.04 seconds covers1,372 public calls in one process only;
no paired performance claim. All5483 rows/300 task rankings remain required.

##29 October: MiniCPM completed numerical coverage

[Seven-arm completion](docs/minicpm-seven-arm-v3-result.md) retains exact30-case
decoded outputs. F32/F16 each50/60, Q4_K25/30 and Q8_0 5/30 vision checks pass
unchanged gates; combined130/180. Tiny F32 layer26 max0.0137939453 versus original
absolute magnitude1629.5715 despite cosine0.999999999982 is still negative.
These are quality/error measurements, not a paired speed or RSS improvement.

##29 October: MoEdern real-input stage magnitudes

[Actual one-document capture](docs/moedern-first-row-actual-v4-result.md): first
bit difference embedding projection8.9406967e-8; first strict difference integer
expert identity at row58. Layer1 FFN max0.57834816/RMS0.01056687/cosine0.99660470
versus original magnitude141.67180; final normalized max0.02282943/cosine0.99574771.
Selected top-k weights remain bit-identical despite a different second expert.
No performance improvement or higher-precision correction is established.

##29 October: typed Gemma CPU baseline capture discrepancy

[Initial CPUv1 evidence](docs/gemma-first-q4-cpu-v1-initial-result.md) retains
case0 pooled max2.55182385e-7/cosine0.999999999997759 while its saved post_embed
max1929.546924/cosine-0.074559955 versus original magnitude11.844038 fails.
All145 saved-stage flags remain20 pass/125 fail. This is a capture-attribution
problem to investigate, not a model speed/precision improvement or a confirmed
buffer-lifetime diagnosis.

## MinerU2.5-Pro-2604 — measurement pending (31 October 2026)

The new native profile and optional 256-slot-bucket decode graph have no
full-model latency, throughput or decoded-quality measurement in this delivery.
The paired driver separates cold and resident warm runs, records identical
request/source/host/thread controls, and requires native/Python warm median
≤1.0 together with exact IDs/text/EOS before its request-level speed gate passes.
This is an acceptance protocol, not a result. See [the guide](docs/mineru25-pro.md)
and [actual implementation checks](tests/results/mineru25/implementation-validation.json).
The reuse graph stays default-off; vLLM batching and GPU performance remain
separate unmeasured targets.


## OXR-1.0 and D-FINE on Apple M1 Metal (1 November 2026)

Shared host (8 GPU cores, 16 GiB; load average 8-50, swap in use, 3-4 min model loads from a
contended external disk): timings are indicative and comparable only within one window.

**ggml-metal matmul, F32 operands (`tools/metal/mm_bench.cpp`):** half-tile `mul_mm`
1500-1780 GFLOP/s; `GGML_PREC_F32` via `mul_mv_ext` 82-93 GFLOP/s; via `_hp mul_mm`
(`GGML_METAL_PREC_F32_MM=1`) 1130-1590 GFLOP/s.

**OXR F16, warm request (s), 1024-token cap** — receipts `tests/results/oxr/metal-m1/f16-batch/`:

| case (tokens) | CPU 4 threads | Metal default (dense F32 attention + `_hp`) | Metal + native flash |
| --- | ---: | ---: | ---: |
| formula (22) | 28.2 | 2.8 | 2.3 |
| japanese (38) | 27.9 | 3.4 | 3.1 |
| table (261) | 34.0 | 13.9 | 11.3 |
| receipt (202) | 55.4 | 12.6 | 11.4 |
| german (401, 3536 patches) | 149.7 | 44.8 | 24.2 |

All arms token-exact against the original. Formula stage split on the default arm: vision +
visual vocabulary 1.7-1.8 s, prefill 0.23 s, decode ~42 ms/token. Before the fixes the Metal
F16 German request took 62 s (CPU-routed flash) / 77 s (dense on mat-vec kernels).

**D-FINE F32 (960x960), encoder graph ms** — receipts `tests/results/oxr-dfine/metal-m1/`:
receipt page in one interleaved window: `_hp` + direct depthwise 1134, `_hp` 1564, PREC_F32 via
mul_mv_ext 3090, half-tile mul_mm 690 (wrong regions). CPU (earlier, quieter window) 1194.
Profile of the mul_mv_ext route: MUL_MAT 71% (~120 GFLOP of conv GEMM), IM2COL 11%, CONT 10%.
Same-window verification with no gates set (Apple default after this change): Metal
0.65-0.68 s total vs CPU 1.36-1.47 s on all five pages (2.1-2.2x), regions equal.

## OXR-1.0 — model measurements pending (31 October 2026)

No native/Python latency, throughput, full-model error or representative document
quality number is available from this implementation. The 31 profile checks,
44 Python controls and 30 mocked C API checks do not establish those properties.

The proposed primary speed gate compares ordinary resident F32 CPU inference on
the same host/thread configuration, after exact prompt/input/completion IDs,
raw/processed text, geometry, EOS/cap and repeated-context checks. Native median
warm latency must be no greater than the original HF median for the same request.
Different weight recipes cannot silently pass this same-precision gate. Model
stages separately require all 66 observations and unchanged absolute/cosine budgets.
The original HF cache/observer controls and native observer neutrality are required.

The public default uses the original vLLM plugin's processor/history policy, but
this native path has serial requests and does not reproduce vLLM continuous
batching. Original vLLM BF16 quality/throughput and D-FINE service performance
remain separate, unmeasured scopes. The optional 256-slot decode graph, GPU path,
mixed-F16 quality/performance and Q8/Q4 recipes remain unqualified. See
[the guide](docs/oxr.md) and [actual checks](tests/results/oxr/implementation-validation.json).

Actual full native Q842001328483 spends3553.092370462 seconds and peaks at
6,334,291,968 bytes for177 teacher scores plus160 independently generated
IDs/EOS. Q442001333207 spends3099.35016714 seconds and peaks at4,538,085,376
bytes for177 teacher scores plus256 independently generated IDs/cap/noEOS.
These include different workloads/hosts from original BF16's177-token free
capture; they are diagnostic resource measurements, not precision speedups.
Both final texts differ from original; exact receipts/limits are in
[the qualification umbrella](docs/lighton4b-qualification-consolidation.md).

Complete actual BF16-versus-native teacher score replays42012564139/42012559942
compare177 finite full-vocabulary rows each, with0 strict passes. Q8maxabs
2.93674088 atposition119/mincos0.958800077 at123; Q4maxabs11.067977/mincos
0.666163504 both at5. Q8 worst-error reference/native norms1213.35876/1152.56775;
Q4 norms1030.22205/1185.22864. Averaging producer scalar rows gives Q8meanabs
0.084779906/RMS0.125963946 andQ4meanabs0.338252101/RMS0.471901953; raw per-row
metrics remain authoritative. Final output-fidelity CER/WER versus frozen BF16
is0.2134146/0.3888889 forQ8 and0.8277439/0.9888889 forQ4, not human OCR accuracy.
Both numerical and decoded parity are negative; see exact source/limit/report
links in [the qualification evidence](docs/lighton4b-qualification-consolidation.md).

Completed mixed calibration42013855293 uses one hosted worker, with sequential
case processes and the same4.683GB candidate: table222 teacher positions plus218
free IDs/EOS takes4809.06s (user2504.59s/system3055.81s), peakRSS5,185,613,824B;
Arabic6 teacher/free IDs/EOS takes186.42s (user114.72s/system112.47s), peak
RSS5,141,336,064B. Neither case times out. These are workload/resource observations,
not precision speedups or a same-case plain-Q4 comparison. Table text differs;
Arabic's exact text coexists with failed numerical gates. See the
[mixed review](tests/results/qwen35-ocr/lightonocr3-4b-mixed-calibration/review.json)
for exact source/weight/artifact hashes and qualification limits.

### LightOn4B BF16 vision norm — measured component improvement, decoded negative

All rows below use the same immutable Q4 GGUF/image and original AVX2 BF16
reference. Ordinary native runs use portable compilation; only the normalization
alternative changes. Values are maximum absolute error / RMS error.

| Vision normalization | Layer0 | Merged vision | First full logit vector | Independent two-token text |
| --- | --- | --- | --- | --- |
| BF16 candidate, norm gates off |0.03125 /0.000781620 |2.46484 /0.0223861 |2.61007 /0.545670 |`<table>` |
| Separate-affine norm (rejected42024288946) |0.03125 /0.000744555 |2.58984 /0.0199821 |2.67622 /0.591688 |`<table>` |
| Contracted norm (42028668863) |0.03125 /0.000691054 |1.21094 /0.00973525 |2.38528 /0.560135 |`<table>` |

Original merged/first-logit absolute maxima are5.4375/22.875. Both source-fed
contracted norms match573,440 original values each and all mean/rstd records
exactly, including producer raw SHA controls. Merged RMS improves beyond the
earlier shared-F32 RMS0.0112389; final first-logit RMS still regresses relative
to the BF16 baseline, and source begins`<figure`. These bounded two-token runs
do not test full completion/EOS/confidence/document quality. No speed, model
quality, cross-platform, release or default promotion follows. Initial AVX512
original-control failure remains retained; source dispatch is explicitly AVX2.

### LightOn4B bounded decoder BF16 diagnostics — 5 November2026

These are one-layer numerical limits, not speed or OCR qualification. Exact
source-order RMS closes394,240 input norm values and630,784 GDN pre-weight norm
values. Composed42032626361 then first fails QKV at0.015625 official/
0.03125 Q8-Q4. Final hidden errors vs the corresponding activation oracle improve
from0.03125→0.00390625 official,0.03125→0.0078125 Q8 and0.015625→0.00390625 Q4;
all remain above0.002. All112 legacy same-weight stages and same-process/cache
controls pass. Defaults remain unchanged; full decoder/decoded/platform gates are
open. [Complete raw reports and comparison limits](docs/lighton4b-layer0-attribution-results.md)
separate same-weight implementation error, precision and quantization loss.

Real Q8 dot attribution42036721968/f62b28879 measures pre-round maximum
2.67029e-5/RMS7.38513e-7 versus source magnitude24.29785, then BF16 maximum0.03125/
RMS7.53585e-5 with841 differences. All1,261,568 native values match eight-lane FMA;
64-lane fused/unfused and F64 alternatives still differ at564/568/502 BF16 values,
all maximum0.03125. These are bounded arithmetic measurements, not speed/decoded
quality claims; [all route/operand controls and limits](docs/lighton4b-layer0-attribution-results.md)
remain independently recorded and defaults unchanged.

The genuine BF16 quant-weight oracle at `048fd683f` completed three fresh
one-position prefills in106.66–107.70s each; this is a diagnostic, not a
throughput benchmark. ProcessHWM16,292,564,992 bytes and cgroup peak31,310,606,336
of32,212,254,720 bytes include streaming/cache overhead. Q8/Q4 score error
maxima0.47265625/2.546875 and RMS0.07158037/0.59156984 reject unchanged budgets;
Q4's first-token flip exists in original BF16 inference.
[Full precision, memory and decoded limits](docs/lighton4b-bf16-quant-first-score-results.md)
preclude speed, model-quality or release promotion.

The fixed mixed BF16 original mechanism worker `50307be7f` completes exactly
one original and one mixed prefill in90.55/93.85s. ProcessHWM13,867,794,432 bytes,
cgroup peak29,645,406,208 of32,212,254,720 bytes; reduced chunks and clean-cache
advice pass predeclared capacity guards. This differs from the three-arm workload
and is not a memory/throughput benchmark. FirstID27 is retained, but full score
max1.578125/RMS0.28579991/cosine0.99251625 rejects. No native decoding or held-out
quality qualification. [Full precision, resource and scope limits](docs/lighton4b-bf16-mixed-first-score-results.md).

Corrected mixed full form source189fc91bb/run42109519607 measures2896.15s wall,
1697.34s user/1760.77s systemCPU, peakRSS5,198,012,416 bytes for177 teacher rows
and independent156-token EOS generation. This single diagnostic is not throughput
qualification. Read-only Ref42118693149/957eb9513 rejects all177 rows (first
max1.48261547/RMS0.284899443; worst max10.1740723/RMS1.51052773). Full decoded
agreement rejects:156 versus177 tokens, divergence25, raw CER30.03049%/WER44.44444%
against BF16 output. [Exact metrics, texts, controls and limits](docs/lighton4b-corrected-mixed-full-results.md).
No speed or decoded-quality promotion; artifacts remain remotely preserved90days.

Genuine BF16 mixed source89eda20c6 generates178tokens/EOS in596.86s, processHWM
13,883,699,200bytes and cgrouppeak27,614,916,608of32,212,254,720bytes. One baseline
plus178mixed rootcalls, noOOM/retry. This is not a throughput benchmark. Native
156-token output differs at33 and hasCER19.85185%/WER31.57895% against this
genuineBF16mixed reference. [Exact sources, metrics and precision caveats](docs/lighton4b-bf16-mixed-freegen-results.md).
No speed/quality/default/release promotion.

### LightOn4B verified vision norm/NN/Conv — final Q4 smoke remains negative

[42041219151](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42041219151)
uses decoder legacy explicitly, same immutable Q4/image and all30 fixed baseline
hashes. Patch/position/embedded match original raw SHA values exactly.

| Metric against original BF16 | Fixed norm-only baseline | Norm+NN+Conv candidate |
| --- | --- | --- |
| Layer0 RMS / differing values |0.000691054 /35,896 |0.000141771 /1,466 |
| Merged RMS / max absolute |0.00973525 /1.21094 |0.00866825 /1.67969 |
| First-logit RMS / max absolute |0.560135 /2.38528 |0.568348 /2.45592 |
| Independent two-token output |`<table>` |`<table>` |

Original prefix is`<figure`. Intermediate improvement does not qualify decoded
quality; first-score RMS regresses. All gates remain default-off, with no speed,
EOS/full-document, release or model-publication claim. Source-fed attention
pooling65 differences and tiny GELU tails remain the next operator boundaries.

Balanced [42165624595](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42165624595)
passes atbf10b06d2: serial/parallel/parallel/serial wall111.21/82.38/84.06/116.36s,
with all76 emitted stage/score/ID/text files byte-identical across all4 arms.
Warm reverse pair116.36/84.06 yields1.38425 ratio; mean ratio1.36728. RSS remains
about5.18GB, while parallel user/systemCPU increase. This supports the opt-in
conversion scheduling on this worker; no full-document/general speed or quality
qualification. Only1 teacher row and2 IDs per arm; original numerical failure
is unchanged. The source-pin amendment preserves all historical receipt bytes,
and the nonpthreadWASM path explicitly excludes thread launch. Default stays off.
[Full balanced receipt](tests/results/qwen35-ocr/lightonocr3-4b-parallel-dequant/balanced-ab.json).

Mixed decoder head-BF16 correction42168142185/b988 restores exact178 genuine
quantized-BF16 IDs/text/EOS from156-tokenOFF baseline, CER/WER19.85185%/31.57895%
→0/0 against that reference on this observed form. It is not official-unquantized
model qualification. ActualpairedRef42174566100 completes96stage checks and26
causal triples; inputnorm max0.0165167, headON max0.125/RMS0.0302963 remain strict
numeric rejects. Same-input-context official→mixed row5 max10.578125/RMS1.54315937,
mixed→native max0.656324/RMS0.0785952 distinguish quant-model and runtime/precision
residual magnitudes without subtracting scalar errors.
[Complete metrics and source/retention limits](docs/lighton4b-mixed-step33-results.md).
All178 source score rows and pairedarrays retained90days; no speed/default claim.

### Full mixed runtime head-output dtype A/B

[42168142185](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42168142185)
completes atb98883abe. Optional HEAD_BF16 output rounding reproduces all178
original-BF16 **mixed-recipe** IDs, EOS and686-byte text exactly (SHA c9075ce2…).
Gate-off reproduces prior156-ID EOS output, divergence33, and229 shared
stage/score hashes. All5 prepared inputs/29 vision stages remain exact;
66 prefill artifacts and47 selectedstep33 hidden/operator arrays are unchanged
across arms. RNE/NaN/Inf/lowest-ID/source-tie and explicit-off controls pass
before model acquisition. Full raw report and hashes are retained in
[the receipt](tests/results/qwen35-ocr/lightonocr3-4b-head-bf16/native-ab.json).

This establishes decoded runtime fidelity for the observed mixed form, not
unquantized-original or heldout quality. All178 score hashes still differ
from the BF16 mixed source; actual row33 max0.125/RMS0.0302963/cosine0.999949698
fails the unchanged strict budget. Against the unquantized BF16 original,
firstID difference25 persists, raw CER improves197/656→180/656 (30.03→27.44%),
and WER remains40/90 (44.44%). No full178 numerical acceptance claim.

OFF156tokens takes1388.25s/RSS5,185,196,032B; ON178tokens1561.55s/5,185,175,552B.
Different completion lengths prevent a speed interpretation. Gate stays
default-off, no release/default/model alias change. Existing historical
source-pin amendments and15git-verified frozen receipt pins remain intact.

### Corrected plain Q4 remains capped and unqualified

[Native42183620520](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42183620520)
completes execution at444386169 using the immutable plainQ4f873eb3d… payload,
all verified vision gates and BF16 head output (mixed gate0). Five prepared
inputs and29 vision arrays match the frozen original exactly; head RNE/gate
controls pass. The independent generation still hits256 tokens without EOS,
ending in incomplete HTML `<td`. All256 IDs and581-byte text (SHA9b2b5352…)
are identical to historical native42001333207/fd150b98, before vision/head fixes.
This is a preserved quality failure, not a fixed plainQ4 result.

The authenticated **same-weight BF16 first row** (048fd683f/03119ea4…/e59d6054…)
already selects20353 `<table`, matching native and differing from unquantized
original27 `<figure`. Original figure/table margin+2.125 becomes−1.0 under Q4
in the genuine original code: the first layout regression is weight-induced.
Corrected native versus same-Q4 BF16 firstrow max0.15625/RMS0.0267200/
cosine0.999943264 still fails strict tolerance. Versus unquantized original,
max2.453125/RMS0.587978416/cosine0.976136772 fail; decoded rawCER543/656
(82.774%) andWER89/90(98.889%) remain unchanged.

Native time2618.62s, peakRSS4,526,112,768B. One teacher row and all256 independent
greedy rows are retained remotely, with complete hashes in
[the native receipt](tests/results/qwen35-ocr/lightonocr3-4b-corrected-plain-q4/native-report.json).
New full same-weight BF16 source attempts rejected an originala4→02ca baseline
drift before quantization despite exact723 original tensors/five inputs;
dual-vendor CPU-profile diagnostics are separate and never replace the frozen
a4/e59 anchors. No full same-weight reference admission, EOS/document, heldout,
strict score, default or release qualification follows.

### BF16 dequantized text-weight isolation

Checkpoint-free [42196101066](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42196101066)
passes16 projection/embedding/head/gate/storage checks and353 decoder controls,
including valid cached-mode toggle rejection. The separate synthetic original
numerical rejection remains preserved atprefill.cache.21.recurrent; no waiver.
Actual source-fed [42198497821](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42198497821)
atbe9eb625b verifies all249 raw quantized and BF16 weight hashes against the
authenticated original oracle, in≤65536-element chunks, including tied embedding/
head. Source-fed ON embedding/up/down arrays are byte-exact; gate differs1/9216
(max0.0004883), head24/248320 (max0.03125/RMS0.00007093, still strict failure).
OFF-repeat raw bytes are identical. Time38.49s/peakRSS2,928,726,016B. These fixed
source inputs isolate weight dtype; no generation, speed or quality claim.
[Full receipts and hash proof](tests/results/qwen35-ocr/lightonocr3-4b-bf16-weight-precision/source-operators.json).

Next one real same-Q4 image OFF/ON smoke uses BF16 head and verified vision,
1 teacher score plus independent16-token cap per arm. OFF must reproduce all
shared frozen correctedQ4 stage/score bytes and16IDs; prepared/vision/positions
stay exact across arms, ON embedding must equal independent BF16 RNE of OFF.
The new native-only weight option stays off on WASM; a standalone simulated
preprocessor guard runs before model staging, explicitly not a WASM runtime test.
Existing source pin chain and cache controls remain intact. No full Q4 quality
claim follows from this bounded smoke; integration waits for its checks.

### Real plainQ4 weight-dtype smoke: partial negative

[42200784414](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42200784414)
completes at4bd327394 with BF16_QUANT_WEIGHTS OFF/ON. OFF reproduces87 frozen
correctedQ4 shared stage/score hashes;34 prepared/vision/position artifacts
remain identical across arms, and ON embedding equals independent BF16 RNE.
Both produce the same16 IDs, matching the genuine same-Q4 source prefix,
ending in partial `<table>…<th` without EOS. No full-document test. The
standalone simulatedWASM preprocessor guard passes and disables this native
oracle option there; no actualWASM runtime qualification.

Same-weight BF16 firstscore RMS changes0.0267200→0.0257732, but max error
worsens0.15625→0.1796875; both fail unchanged strict tolerance. Against the
unquantized original, ON RMS0.5882684/max2.46875 also fail. This option is not
a plainQ4 quality fix. OFF takes195.46s, ON417.00s (observed cost, not a speed
benchmark; serial-first/cachewarmth uncontrolled), peakRSS4.525/4.522GB.
The gate stays default-off, with immutable quant storage, bounded transient
weight/row/tile conversion and cached-mode toggle rejection. All historical
source pins/negative evidence remain unchanged.
[Full measured receipt](tests/results/qwen35-ocr/lightonocr3-4b-bf16-weight-precision/native-smoke.json).

ActualRef first-position Q8_0/Q4_K comparisons42001979476/42001983230 fail
unchanged0.002/0.99999: max absolute0.568259001/2.49422884, mean
0.108710214/0.466762543, RMS0.130495042/0.571912766, cosine
0.998469710/0.976987541. Reference norm1103.18604; native1078.98657/1238.58728.
All248,320 scores are finite. Q8 matches original two-ID prefix `<figure`;
plain Q4_K starts `<table>`. Two-token cap/noEOS is not final decoded parity.
Full177-row independent-generation panels and original internal attribution
remain separate; see [exact protocol and receipts](docs/lighton4b-bf16-quant.md).

Gated direct-quant firstscore42004610956/42004615158 is worse versus original
BF16: Q8/Q4 max0.647666931/2.65851498, RMS0.170557052/0.606224835,
cosine0.997532368/0.974644244. BF16-vision42006393935/42006480602 yields
max1.09219897/2.61007118, RMS0.200536951/0.545669734 and
cosine0.996400595/0.978054762. All fail unchanged strict gates and retain
Q8 `<figure`/Q4 `<table>` two-token prefixes. These source-pinned smoke paths
are not full decoded parity or model qualification; both gates remain off.

### 12 November 2026 — second-image FFN operator attribution

The [closed replay](docs/lighton4b-book-second-swiglu-quant.md) measures scalar/fused
activation RMS2.67390736e-9/max1.19209290e-7, amplified through public Q8_K rounding
to actual Q6 down RMS4.21739905e-6/max8.72015953e-5 (source RMS0.05260878).
Image23 down RMS is1.68695903e-5, source RMS0.05555850. Hosted157.733 seconds
include two builds and bounded transport; no inference-speed or decoded-quality
claim follows. All actual activation/down and12 forced-output closures pass.

## Fixed SwiGLU partial diagnostic (12 November 2026)

The [preserved partial audit](docs/lighton4b-swiglu-fixed-partial.md) checks4,340 rows without model execution in119.609 seconds; this is artifact-audit time, not inference performance. Receipt content CER/WER changes .0325520833/.1319444444→.03125/.125 with468→465 EOS tokens and source-floor false→true. Book CER/WER changes1.2465615565/1.7176258993→1.2089902717/1.75; both arms remain1536/noEOS and fail their source floor. Inventory is unmeasured. No panel completion, speed or broad decoded-quality claim is supported.

- 12 November2026 [fixed SwiGLU inventory continuation](docs/lighton4b-swiglu-fixed-inventory.md): same tested CPU bundle/threads4, OFF258.47s versus ON254.25s with identical248EOS IDs/text/all15cells. One sequential pair is diagnostic, not a speed qualification. First-score RMS0.175423626→0.114570998 improves while max0.801771879→0.930949211 worsens; first paired native layer0 RMS8.32628e-7/max3.86611e-5 at magnitude~0.152612. Fresh unchanged admission telemetry passes; original failed guard cause remains unclassified. Book remains capped/floor-negative, aggregate2/3 provisional floors does not qualify shipping.
## Physical RoPE observed output limits (12 November 2026)

The [independent small audit](docs/lighton4b-physical-rope-observed-audit.md) verifies ON source token/text equality for table282, form170 and Arabic6 tokens. Against original BF16 outputs, table edits worsen20→348 characters/6→97 words and form175→189/45→46; Arabic0/0 remains exact. ON first-score RMS falls to6.068e-7/6.549e-7/5.779e-7, but this is source-fidelity evidence, not decoded-quality or speed qualification. All six arms reach EOS; full raw-inventory rehash remains outside this small audit.
## Physical RoPE fixed decoded limits (12 November 2026)

The [raw-audited fixed panel](docs/lighton4b-physical-rope-fixed-audit.md) changes book1536/noEOS→654/EOS, content CER/WER1.2089902717/1.75→.1764508554/.2625899281. Receipt465→468/EOS worsens .03125/.125→.0325520833/.1319444444 and loses its source floor; inventory248/EOS remains content0/0. All ON arms complete with2/3 provisional floors. Receipt first-score RMS worsens .1221114823→.2213878489 while book/inventory ON RMS falls to6.633e-7/3.431e-7. All paired native first differences are layer3. The296.518-second audit time is artifact analysis, not inference speed; no broad decoded-quality qualification.


## Native spaCy F32 numerical baseline — 17 November 2026

[The prepared-feature development comparison](docs/validation/native-spacy-20261117/native-summary.json)
compares 1,406,553 values over 1,201 stages / 16 cases / 113 tokens. Maximum absolute
error is 3.814697265625e-5; weighted mean absolute error is 1.2902550612e-6.
All 339 classifier choices and 244 legal choices on reference-supplied parser
states match exactly. The unchanged elementwise budget is 2e-4 plus 2e-5 times
the reference magnitude. Fifteen nonempty embedding concatenations are bit-exact;
affine reduction order introduces small scalar-versus-BLIS differences.

This is scalar C++ F32 arithmetic with ggml loading/ownership, not an optimized
ggml graph. Linux x86-64 instrumented timings remain diagnostic in the raw
receipts; they are not full-analysis latency, mobile budgets, or speedup claims.
Native tokenization, transition decoding, lemma application, complete annotations
and independent acceptance still need qualification. No quantized/GPU path or
production default is selected by this baseline.


## Native spaCy raw-text development candidate — 17 November 2026

[The composed summary](docs/validation/native-spacy-20261117/text-summary.json)
records exact annotations for 113 tokens and 22 sentences, 244 native actions and
339 classifier choices from original UTF-8. All 1,201 numerical stages and
1,406,553 elements satisfy
the original 2e-4+2e-5*abs(reference) budget; maximum absolute error remains
3.814697265625e-5. These are 16 development documents, reused across stage and
composed gates, not extra unique cases. Timings include trace copying in one
Linux process on these small inputs and are diagnostic only. The 1 MiB/2,048-token
limits are engineering admission bounds, not measured device latency/RSS budgets.
PCRE2 adds a native dependency. Mobile/performance/grammar qualification remains
open; no default or release promotion follows from development parity.

## Native spaCy frozen held-out parity — 17 November 2026

[The first held-out result](docs/validation/native-spacy-20261117/acceptance-summary.json)
at `2176c89` covers eight cases, 98 tokens and 13 sentences. All 201 native
parser transitions and 294 classifier choices match; all 851 numerical stages /
1,068,891 F32 elements pass the unchanged `2e-4 + 2e-5*abs(reference)` budget,
with zero violating elements and maximum absolute error `5.340576171875e-5`.
Original-source spans and all retained linguistic annotations match exactly.

This is one frozen Linux x86-64/AVX2 CPU/F32 execution with PCRE2 10.46. The
subsequent artifact audit reuses the saved report and is not an additional
qualification run. Instrumented times include trace copying and do not establish
worker/editor latency, mobile RSS budgets, a speedup or grammar benefit. Those
measurements and platform qualification remain separate from model parity.

## Native spaCy W6 bounded grammar benefit — 17 November 2026

The [first sealed grammar result](https://github.com/CrispStrobe/quds_office_suite/blob/3a8bca4f8f8744bbb0fbd6809a700b5768d5ceba/docs/validation/native-spacy-w6-20261117/qualification-first.json)
uses the unchanged accepted Linux x86-64/AVX2 CPU/F32 native/model bytes and
Quds main `6245a695` as its updated deterministic baseline. Exact error
corrections are **5/30 baseline, 22/30 native and 22/30 combined**, adding
**17**. The native/combined groups are **11/12 prepositional-phrase, 6/12
inversion and 5/6 overlap**. All 42 valid and ten guard inputs have zero
findings; four unsupported locales report explicit status. Eight errors
remain missed and preserved in the original report.

All 22 corrected rechecks produce no further finding. Eighteen retain a
compatible lexical reading; four conservatively abstain (three finite-analysis,
one clause/reference). This assistant-authored finite panel is a bounded
benefit result, not a population estimate or proof that every corrected parse
was affirmatively accepted. Rechecks and repeated editor controls add no
independent linguistic cases. No latency, RSS, mobile or speedup qualification
follows. The [W6 handoff](docs/validation/native-spacy-w6-20261117/README.md)
retains the unchanged panel/thresholds, pre-execution baseline amendment and
source seal. The manual API stays default off; W7 packaging, device behavior
and distribution remain open. No native acceptance rerun or CI query/wait.


## PCS numerical boundary — 18 November 2026

[Actual frozen reports](tests/results/pcs/original-graph-stored-weight-blocker-20261118.json)
retain the same immutable default artifact and unchanged six-case reference.

| Execution | Row37 `o` logit | Casing | Decoded |
| --- | ---: | ---: | ---: |
| Original uncompressed ONNX | +1.083245516 |67/67|6/6 reference |
| Intel native Release control | +0.039054506 |67/67|6/6 |
| AVX2 Release reproduction | −0.098158233 |66/67|5/6 |
| Same-weight F32 matrix control | −0.238311455 |66/67|5/6 |
| Original graph/collector with all214 stored tensors | −0.238312081 |66/67|5/6 |

Post/pre/segmentation remain67/67. Native IDs/chunks and row37 conditioning
match. Dense same-weight native versus original-graph stage max≤7.63e−6;
all16 row37 casing logits max≤3.64e−6. The earliest compared difference from
original uncompressed weights is embedding normalization max0.269159, while
same-weight embeddings match within2.39e−7. All F32 bits/margins and source/model/
compiler/ISA identities remain in the linked receipts and remote artifacts.
These are bounded quality/numerical measurements, with no speed or release
qualification. Exact offending tensor/conversion commit and artifact repair
remain outside the demonstrated result; production and acceptance are unchanged.
