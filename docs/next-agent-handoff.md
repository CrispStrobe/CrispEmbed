# Executable next-agent handoff

For OCR, use the [22 December work lanes](../PLAN.md#ocr-work-lanes),
[shared protocol](ocr-agent-protocol.md) and [evidence archive](../HISTORY.md#ocr-evidence-through-22-december-2026).
Check the [claims](../PLAN.md#ocr-claims) before resuming an older task.

## Classical Arabic ranking — 2 January 2027

The [frame replay](../HISTORY.md#classical-arabic-frame-replay) compares
native selections with and without Ichkil. Keep the existing opt-in mode.
A change to the chosen lemma leaves the neural tag and dependency head
unchanged. Check independent examples before broadening these rules or
refreshing downstream runtime pins. The browser test covers the ranking
ABI with supplied analyses. Full browser inference needs its own check.

## Language models — 27 December 2026

Keep Ichkil preferred for Arabic and treat [Crisp Tashkeel](validation/nlp/vowels/README.md) as experimental. The [POS report](validation/nlp/context/README.md) records rejected continuations and the remaining error counts. The new review passages need independent annotation before evaluation. Measure both POS and span agreement before proposing a default change.

The paired Tafsir grammar fit raises pointed six-group agreement by more than 12 points on both seeds and loses about two points on the original nominal and finite-verb categories. Preserve the sealed surahs for verification. The development fold can test stronger retention of nominal labels and see whether the added supervision helps on unseen spellings. Independent, fully annotated clitic and sentence examples are needed to measure UPOS coverage beyond the six groups. [Tafsir grammar experiment](validation/nlp/tafsir-grammar/README.md)

Shared teacher predictions across spelling views bring pointed agreement to 9,438 of 10,264 labels in the better seed. Reaching 95% on that panel requires 313 more correct decisions. Agreement with vowels removed stays near the prior 90.68%, and both fits lose accuracy on bare forms absent from the Tafsir training fold and on independent passages. The additional F16 character table recovers exact development parity in both seeds for 8,320 bytes. [Matched continuation and precision sweep](validation/nlp/tafsir-retention/README.md)

Targeted unpointed replay recovers 75 and 81 decisions on test spellings without a label in the Tafsir training fold. The best bare score is 9,547 of 10,264, leaving 204 decisions to reach 95%. The three permissive CrispFolio works yield 4,488 candidate sentences. Review main-text boundaries and annotate whole-work partitions before using that source material for POS. [Rare-word experiment and source screen](validation/nlp/tafsir-rare-forms/README.md)

The subsequent two-work CrispFolio fit uses 12,616 automatic labels and reaches 93.04% pointed agreement. Its matched Tafsir control reaches 93.25% without vowels. The new source improves pointed and passage transfer counts against the matched controls and loses unpointed agreement in both seeds. Cheikho remains reserved as a whole work for independent annotation. [Classical prose experiment](validation/nlp/tafsir-classical-replay/README.md)

The Cheikho packet freezes 215 target words in 27 passages. Two model-assisted reviewers agree on 86 of 87 jointly labelled targets in the 11-passage pilot. The contextual Arabic release matches 56 of 86 exact UPOS labels without vowels. All pilot byte spans match. Preserve the 16 human-review passages and record clitic-component conventions before adjudicating the labels. [Review packet, tools and scores](validation/nlp/cheikho-pos-review/README.md)

The clitic trace finds the reference tag on another literal component in ten of the 30 unpointed contextual pilot errors. The fixed projection recovers those ten and loses 474 PADT decisions with the general release. Record both component POS and the word-level convention on human-reviewed passages. The six remaining literal split errors need component labels or boundary corrections. The 14 single-component errors need contextual or segmentation labels. [Component trace and cross-checks](validation/nlp/cheikho-clitic-projection/README.md)

Two fitted selectors reach 94.82% on PADT and lose tags on the reserved Hindawi works. On PUD the proposal ceiling is 86.34%, with the reference tag missing on enough words to require at least 1,798 additional candidate matches for 95%. Improve candidate generation with independent modern POS labels. QuranMorph's bundled terms need clarification before use as a permissive training source. [Selector scores and corpus intake evidence](validation/nlp/arabic-pos-evidence/README.md)

The proper-name model adds 955 PUD reference tags to that proposal set and raises its ceiling to 90.94%. At least 843 additional candidate matches are needed for 95%. A direct override gains 915 PUD tags and loses 1,197 PADT tags. Use the evaluation-only reviewed IAHLT morphology panel to measure transfer. It adds 23 correct tags with the override after overlap screening, with uncertainty across five articles. [Arabic name candidate fit and checks](validation/nlp/arabic-name-candidates/README.md)

The reproduced splitter chooser and a guarded logit stage give simultaneous gains on PADT and PUD. The selector reaches 94.94% and 79.26%, adding 36 and 15 correct tags over the released Q8. Its extra stage preserves name and unknown tags. Keep the 95% target open and use the separate name candidates when studying missing alternatives. [Joint benchmark](validation/nlp/arabic-dual-pos/README.md)

The decimal and spelling stage adds two PADT tags to that selector, reaching 22,348 of 23,537. It leaves PUD at 16,445 of 20,747. The nearby-word and strict splitter gates abstain on the three development folds. [Lexical fit and reproduction](validation/nlp/arabic-lexical-pos/README.md) · [Context fit and raw scores](validation/nlp/arabic-context-prior/README.md)

The guarded name rule recognizes four entity tokens at the 0.95 cutoff, with two losses on the modern POS replay. The manually labelled QCRI dialects yield 65 supported spellings but no calibration gains. Both gates abstain. Independent modern POS labels for names, ambiguous content words and the use of X are still the priority. [Guarded names](validation/nlp/arabic-name-repair/README.md) · [QCRI dialect results](validation/nlp/arabic-dialect-prior/README.md)

The MAQAM release supplies 28,417 projected training-pool labels after alignment to the Tafsir Center edition. Its logit and component selectors improve Qurʾanic development and regress on all three modern and literary calibration folds. Use this aligned source for Qurʾanic experiments with the reserved surahs intact. The modern lane needs approved, independently reviewed POS data so its calibration can distinguish genuine name and unknown-word repairs from the teacher's convention. [MAQAM experiment and added sources](validation/nlp/arabic-maqam-pos/README.md) · [Modern source access](nlp-source-priorities.md)

The contrastive heads gain 31 and 33 tags on authored held-out forms. The real-text calibration keeps that gate off and accepts the ChainBank gate. The combined lexical selectors score 22,348 correct PADT and 16,448 correct PUD tags. The Tatoeba packet has 191 training targets and 68 development targets in natural sentences, pending independent annotation. [Trained heads and paired scores](validation/nlp/arabic-contrast-pos/README.md) · [Contributor-separated review](validation/nlp/arabic-tatoeba-review/README.md)

Generated inflections recover one classical passage tag. The natural-context and token-shape gates abstain. The Tatoeba diagnostic finds 49 correct choices among 68 provisional labels, with all 68 available in the released top three. Use the new blind CoNLL-U round-trip to get contributor-disjoint human labels through CrispFolio, then extend the modern sample to contextual name, unknown-word, and clitic-boundary decisions. [Natural and lexical comparison](validation/nlp/arabic-natural-pos/README.md) · [Token-shape comparison](validation/nlp/arabic-shape-pos/README.md) · [CrispFolio review workflow](validation/nlp/arabic-tatoeba-review/README.md#independent-review-in-crispfolio)

The pinned Arabic Gazetteer and Entity Atlas offer 16 further correct PUD name candidates. The 18,883-tag candidate ceiling leaves 827 missing matches for 95%. Every catalog override loses at least 20 decisions on modern replay. NoorGhateh provides 261 byte-aligned words for independent evaluation of historical splits and shares 51 normalized five-word windows with the CrispFolio OpenITI reading. The OpenITI witness stays outside training. [Catalog receipts and reproduction](validation/nlp/arabic-catalog-pos/README.md) · [NoorGhateh evidence](validation/nlp/arabic-noorghateh/README.md)

The evaluation-only QCRI WikiNews panel confirms the clitic coverage gap in modern text. Each model predicts 2,528 split words across the retained 15,913-word sample, which contains 6,809 annotated split words. Keep the 18,300-word source as an independent diagnostic and review split boundaries in the permissive modern and literary annotation pools. [WikiNews comparison and reproduction](validation/nlp/arabic-wikinews/README.md)

The literal clitic chooser raises boundary and tag F1 on both treebanks and both independent panels. It loses four supplied PUD tags when used alone. Composing its traces with the stronger archived written tagger retains 22,348 PADT and 16,448 PUD correct written tags and improves literal span and POS F1 on both treebanks. The paired evaluation uses independent model passes for its candidates. For UD-style training, keep the definite article attached to its nominal and reserve the finer WikiNews and NoorGhateh annotations for their own projections. After attaching only annotated articles, screened WikiNews has 3,209 split words and NoorGhateh has 92. [Calibration, native results and article projection](validation/nlp/arabic-literal-selection/README.md)

One-pass distillation recovers about half the treebank clitic F1 gains of the archived consensus. It loses two PADT and seven PUD written POS decisions against the published Q8. The replay fit changes only the splitter and the quantization panel preserves all literal traces. PUD written tags remain the larger release gap. [Training, native accuracy and timing receipts](validation/nlp/arabic-single-pass/README.md)

Native classifier adaptation on 67,999 replay words recovers four PADT written tags and loses three PUD tags against the frozen distilled splitter. The untrained F32 export alone recovers two PADT and one PUD tags. Only 37 of the modern replay words carry a proper-name label. Use independent modern annotations for the next candidate-generation fit, and measure written POS alongside clitic span and tag F1. [Native activation, precision and held-out results](validation/nlp/arabic-native-pos/README.md)

Exact grammatical cue gates abstain after learning conditional support across registers. Adding the archived local ranker to the stronger selector ties both treebanks. The audited Arabic Parallel Global Voices archive supplies provenance for sampling modern news for independent review. [Grammar comparison](validation/nlp/arabic-grammar-pos/README.md) · [Local ranker comparison](validation/nlp/arabic-local-compose/README.md) · [Source priorities](nlp-source-priorities.md)

The Arabic runtime now exposes literal clitic POS through the existing JSON fields. A shared fixture passed native, desktop and browser verification. The balanced joint-fit pilot has 18 modern PROPN targets and falls below the prior research selector on both benchmark treebanks. Start the next model fit with independently reviewed source rights and labels from the 128-passage news packet. Keep its dev and test authors separate and measure candidate coverage before selecting a precision or changing app model defaults. [Runtime, corpus and pilot](validation/nlp/arabic-joint-review/README.md)

The 128-passage Arabic news packet now round-trips through CrispFolio as separate blank contributor partitions with a clitic sidecar. Two model-assisted drafts on ten training passages agree on 116 of 117 jointly labelled words. The new comparison exposes the remaining NOUN and PROPN dispute. Get human source review and adjudication before training. Amazon MASSIVE supplies a separate permissive contextual slot candidate pool with a Saudi command register and no gold POS. [News review and verification](validation/nlp/arabic-joint-review/README.md#written-pos-review-in-crispfolio) · [Source candidates](nlp-source-priorities.md)

The MASSIVE comparison adds 27 correct PUD name candidates beyond the archived IAHLT pool, with one from matched IAHLT resampling. The resulting ceiling is 18,894 of 20,747. Every tested override cutoff regresses on modern replay. Keep the extra proposals available for review and collect independent written POS for resolving them. [Positive-only fit and scores](validation/nlp/arabic-massive-names/README.md)

The adjacent proper-name guard exposes only two words across 26,956 written calibration tokens and none in PUD. All three profiles abstain. The new 96-passage packet enriches the review with exact matches to attested name phrases and keeps contributors, articles and matched names separated. Get human source and language review on the focused packet before fitting a written name rule. [Candidate diagnostics and review exports](validation/nlp/arabic-name-phrase-guard/README.md)

Training the native PROPN row on 857 IAHLT or MASSIVE positive contexts recovers two or one PUD tags relative to the distilled head. Both lose one PADT tag and retain clitic F1. Both Q8 exports preserve all 988 F32 precision decisions. Independent name and common-noun labels from the focused news review are needed to measure name disambiguation away from teacher-derived replay. [Matched native fits](validation/nlp/arabic-native-name-head/README.md)

The paired Arabic evaluator reproduces both original traces with 30.6% less wall time than exhaustive pairing on the same Kaggle CPU panel. Preserving released written tags gains clitic F1 on PADT, PUD and WikiNews and loses 0.26 points on NoorGhateh. The sealed written selector gains three PADT tags and loses 14 PUD tags. Use the paired traces to inspect disagreements against independently reviewed modern and historical labels. [Paired calibration, quality and timing](validation/nlp/arabic-paired-pos/README.md)

The follow-up split rule accepts a different distilled partition while keeping the released written POS. On unchanged partitions it retains the released component tags. This raises component F1 over the first paired composition on both treebanks. On PUD, 3,943 correctly bounded components still need a different tag and 1,448 reference spans are absent. Expand reviewed named and non-name contexts for POS, and measure boundary recall under the published PUD convention before considering a release. [Calibrated routing and error counts](validation/nlp/arabic-span-budget/README.md)

The Arabic rule audit finds 1,382 of 1,448 missing PUD component spans are individually reachable with the current inventory. Sixty-four additional permitted replay patterns add 12 possibilities. Masking incompatible rules alone barely changes clitic F1 and loses two written PADT tags against distilled Q8. Prioritize a matched fit with competing compatible partitions and intact-word controls on reviewed Arabic text. Retain the supplied and raw written metrics and the screened news and Wikipedia slices. [Arabic splitter audit](validation/nlp/arabic-split-reach/README.md)

Matched dense and applicable-rule Arabic splitter fits improve clitic F1 on PADT and PUD, but every seed loses written tags. The same literary calibration fold also loses written POS at all twelve checkpoints. With the fixed released-tag router, all four fits improve both full and screened clitic panels over the prior route. Use these as component candidates with the released written tags when checking the next independently reviewed name and common-noun supervision. The 95% written POS target remains open. [Matched training and composition](validation/nlp/arabic-compatible-training/README.md)

For Biblical Hebrew, use the [clitic benchmarks](validation/nlp/hebrew-clitics/README.md#spelling-backoff-and-morphology-supervision). The paired auxiliary morphology fit regressed on pointed text, and the backoff with a training-form prior fell short of 95% on both held-out spellings. Keep the published Q8 artifact in the apps and demo while testing bare-form generalization. The [vowel supervision experiment](validation/nlp/hebrew-clitics/README.md#vowel-supervision-for-bare-word-pos) screens 51 public-domain Kaufmann Mishnah tractates against the existing Hebrew POS panels. It adds seven correct bare tags over the matched fit, including one on an unseen form, and finishes six tags behind the published model on the five held-out books. The [post-Rabbinic replay](validation/nlp/hebrew-clitics/README.md#manually-annotated-post-rabbinic-hebrew) recovers 28 POS tags on Rashi and Maharil and loses 30 bare tags on the five Biblical books. Keep separate evaluation for historical Hebrew and Biblical Hebrew when adding annotated contexts for rare verbs, nouns and proper names.

The [historical specialization experiment](validation/nlp/hebrew-clitics/README.md#historical-hebrew-specialist-and-splitter-ablation) establishes 77.84% for the published general Hebrew model on Rashi and Maharil. Tagger fine-tuning regresses on those works. The splitter-only export adds five correct decisions with an interval spanning zero. The Kitzur label gate fell below 95% on Sefer HaChinuch. Preserve the work split when collecting more manually annotated historical passages.

The [historical transfer comparison](validation/nlp/hebrew-clitics/README.md#held-out-historical-transfer-and-sequence-decoding) adds the PostRab miscellaneous passages and paired pointed and bare versions of a frozen *Sha’arei Teshuvah* audit. Sequence decoding ties the matched standard fit on the bare transfer panels. The current general Hebrew runtime recovers the bare logits on pointed input and preserves original text offsets. For future training, keep the two transfer panels sealed and obtain independent annotation for a separate historical development work.

## Current entry — 3 December 2026

See the [actual-results and resumption handoff](validation/qualification-20261203/STATUS.md)
for current qualified scopes, exact PR integration states and hosted queue blockers.

This entry supersedes the older dated status sections below; their source-bound
results and negative gates remain historical evidence. Baseline main is
`bb0e7a7eb5d1315c9baa4941bd5e5a09415653b3`. Published
[v0.17.21](https://github.com/CrispStrobe/CrispEmbed/releases/tag/v0.17.21)
uses tag source `e93b58b89dfcf1919097360812c3e40a42b5fe81` and lists16 assets.
A release listing is not independent consumer qualification.

- **PCS:** resolved by mixed-precision artifact selection inPR266, shipped in
  v0.17.20. Current `pcs` and q8_0 are strictly gated at67/67 across all four
  heads and6/6 decoded. The old q4_k-imatrix artifact retains its recorded,
  SHA-bound loss. [Root cause](pcs-quality-root-cause.md),
  [selection](../tests/results/pcs/mixed-q4-selection-20261120.json).
  The earlier "missing payload/unresolved PCS" handoffs are dated history.
- **PP-OCRv6:** corrected tiny horizontal strides and ordered Vulkan graphs
  shipped in v0.17.21. Recognition crops pass the recorded Windows hardware
  panel. The [bounded CPU qualification](validation/ppocrv6-qualification-20261203/README.md)
  now passes corrected tiny stage/actual graph references, exact line decoding
  and two production-default pages. Receipt CER0.022113/WER0.171429 and all
  decoded errors are retained. Production recognition confidence remains-1;
  diagnostic original CTC comparisons do not establish calibration. Independent
  Paddle-backbone and broader corpus/platform qualification remain separate.
- **Integrated default-off PP-OCR confidence:** [PR281](https://github.com/CrispStrobe/CrispEmbed/pull/281)
  adds default-off original CTC mean probability. Six native cases pass exact
  original/OFF/ON output/logit/decision neutrality and same-logit score comparison
  (max2.97601e-7, fixed1e-6 budget). Its original capture remains failed at a
  trailing harness image-load control. The authenticated
  [retained-binary continuation47045893823](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47045893823)
  now passes its mandatory gate and all three remaining controls, without
  rebuild or six-case replay. PR281 passed65 exact-head states after settling
  and merged normally as `3296b68c72e3b61740fb3fce88f791d3a583568f` with the
  exact qualified source tree. The actual main push PCS/fullstop job passes;
  all62 original main states across14 push workflows are green after settling.
  [CI-only PR282](https://github.com/CrispStrobe/CrispEmbed/pull/282) merged as
  `d53e496d3bc6072fe583bb36ba7eb93a65de64aa`, adds main-push CTC unit coverage
  and freezes the same accepted gate inputs. Its new push passed all14 states
  across3 workflows with [actual immutable identities/counts](validation/qualification-20261203/pcs-main-d53-result.json):
  Q8/default heads67/67 and decoded6/6; fullstop reached and passed. The old direct
  Q8/fullstop downloads were not runtime-hash-authenticated. Released confidence
  behavior, production defaults and app pins are unchanged; calibration and
  broader tier/backend qualification remain separate.
  [Evidence and limits](validation/ppocrv6-confidence-20261203/README.md).
- **Consumers:** live CrispSorter main `169de567573d50ff4c2e1ad7cdbba57ce3a07dd6`
  already pins runtime0.17.21 in `scripts/crispembed-runtime-lock.json`.
  All16 released payload identities and strict PCS C API consumers now pass on
  Linux/macOS/Windows in [release qualification](validation/release-mobile-20261203/README.md).
  The actual app-module consumer also passes21/21 retained controls in
  [47006062939](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47006062939).
  No app repin is needed. Complete app UI and physical-device behavior remain
  unqualified.
- **Completed integration:** PR235/236, PCS PR260/266 and release PR275 are
  merged. The old pending worksheet merge steps are archived in
  [closed checkpoints](closed-worksheet-checkpoints.md). Unlimited-OCR-2 fused
  decoding is default-on with an opt-out and recorded exact paired results.
- **Still gated:** OvisOCR2 GPU confidence/default and second-architecture
  qualification; broader LightOn quality; new GPU residency candidates;
  physical-device Arabic SDK execution and persistent SDK distribution;
  MoGe-3 native inference/reconstruction. Standalone Arabic packages pass full
  ABI3 and extracted-package consumers on iOS Simulator and Android emulator.
  MoGe-3's pinned third-party Apple depth graph passes the1,200-token profile
  with0/1/3 refinement steps; [native M1–M5](moge3.md) remain pending.
  Current source inspection must locate the actual remaining GPU fallback:
  the earlier "final norm" description is a hypothesis, not a confirmed node.

The [active qualification table](../PLAN.md#active-qualification-continuation--3-december-2026)
claims isolated PP-OCR, release/mobile and GPU source lanes plus roadmap/MoGe
coordination. All heavyweight execution is hosted. No release, model publication,
consumer repin or default promotion follows from source preparation. Actual source-bound results and the single GPU admission blocker are linked in
that table. Keep execution evidence separate from exact-head PR integration;
do not repeat consumed panels or completed captures to refresh a checkpoint.


## Native spaCy W7 local package closure — 18 November 2026

The [paired completion](validation/native-spacy-w7-20261118/completion-20261118/paired-completion.json)
records verified Linux package reproduction/installation and current Python/Dart
operational consumers. Independent audits authenticate the saved executions and
all 342 sealed Quds sources. Main `be20e497` is integrated in the W7 branch;
the accepted native/model bytes and consumed linguistic panels are preserved.
The [current continuation](validation/native-spacy-w7-20261118/CONTINUE.md)
supersedes the old pending/uncompiled handoff and provides read-only auditors.
Hosted publication/download readback, portable dependencies, other devices and
activation remain open. Keep checkpoints on `feat/native-spacy-w7-20261118`
and do not query, wait for, rerun or dispatch Actions for this lane.

## Source-aligned fixed raw audit — 13 November 2026

The [independent artifact audit](lighton4b-source-aligned-fixed-audit.md) passes at candidate `f8bffd1217fa41a958047d88dafb782a4b1cd989`. All six receipt-first arms close; all three aligned ON outputs match their quantized source IDs/text, reach EOS and pass the unchanged provisional source floors. Receipt improves from 468 to 465 generated IDs and 25/19 to 24/18 character/word edits; book654 and inventory248 remain exact. All 581 current artifacts and 5,023 current/reused/baseline vocabulary rows were rehashed remotely, including the tested runtime, retained quantized model and metadata preflight executable.

Next bounded work is review of this frozen evidence and selection of a separately declared quality lane. Preserve the earlier receipt failure, capped book OFF and BF16 table/form regressions. The audit does not recompute the source component comparisons or reread the original observed-source responses; it reads only three original source first-score vectors, not full source decode row inventories. No quality qualification, default/release/app promotion or performance claim. Do not repeat completed model forwards for report-only checks.

## Prior physical RoPE fixed panel — 12 November 2026

The [independent fixed raw audit](lighton4b-physical-rope-fixed-audit.md) closes all six book-first arms at candidate `a8a22749ab0b757ae1f317b6fa5b84ffd148b939`: 578 current artifacts/4,812,973,943 bytes and all3,619 current,849 reused-observed and2,249 prior-baseline raw rows verified remotely. Book1536/noEOS→654/EOS and inventory248/EOS meet their unchanged provisional source floors; receipt465→468/EOS regresses and fails its floor. All ON arms complete; only2/3 floors pass. The initial artifact-only failure and all three missing-log/binary/intermediate-bootstrap limitations remain explicit. No quality/default/release/app promotion.

This prior receipt failure led to the source-aligned attribution and fixed audit above; its initial negatives and evidence limits remain preserved.


## Current cross-repository checkpoint — 12 November 2026

CrispEmbed [v0.17.19](https://github.com/CrispStrobe/CrispEmbed/releases/tag/v0.17.19) is published at tag source `c364feb974b91e14cbf328c6949f3df36e89ce81`; the release lists 16 uploaded native/WASM assets. This is a release listing, not an independent asset readback or app-consumer qualification. CrispMath main `2b9d0982a3fd780deb2ffd67835da3ce658dce27` pins CrispEmbed 0.17.15 in `pubspec.lock`; its 1.2.1+28 commit is a TestFlight build, while the latest GitHub release remains 1.2.0. A newer vendor release does not update the app automatically. Recheck release and distribution status before acting.

The fixed [LightOn4B Q6 provisional replay](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/lighton4b-q6-heldout-provisional-results.md) at `52e1cfcec` passes two of three frozen case floors but the receipt misses upstream: 25 versus 24 character edits and 19 versus 18 word edits. The [planner-only replay](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/lighton4b-planner-heldout-provisional-results.md) at `a6164205620c71427a39c97ab386591406c4ca73` retains that receipt failure; inventory passes, and the extended book reaches 1,536 tokens without EOS. Thus only one of three planner floors passes. The labels are provisional, cases were previously observed, and the capped book is incomplete. Preserve the initial timeout, wrapper failure and independent artifact audits; keep experimental gates off and do not promote an alias or claim decoded qualification.

At CrispEmbed main `c364feb974b91e14cbf328c6949f3df36e89ce81`, the standalone source-prefill planner helper and its historical test remain, but the runtime hooks and cache fields exercised by that test are absent. The historical planner results above belong to their pinned source, not current main. An isolated restoration at `7340a6366` passed 4,165 Kaggle synthetic controls, but decoded model replay remains pending; keep the gate off and preserve source-bound evidence before any qualification.

Choose a bounded lane from [CrispEmbed PLAN](https://github.com/CrispStrobe/CrispEmbed/blob/main/PLAN.md) and its [executable handoff](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/next-agent-handoff.md). Bind exact sources and retained artifacts, trace the earliest differing inference stage with magnitudes and absolute errors, and compare final decoded output under frozen gates. Large artifacts stay remote. Recheck current owner branches and evidence before dispatch; historical checkpoints below describe their dated state and do not override this section.

## PDF Craft adoption — 9 November 2026, feature branch

The user authorized the full [implementation checklist](pdf-craft-tasks.md).
[Draft PR 192](https://github.com/CrispStrobe/CrispEmbed/pull/192) preserves all
checkpoints on `feature/pdf-craft-document-quality-20261109`: repetition diagnostics,
native noncommercial model admission, extraction artifacts, source-linked chunks,
multilingual spacing, references/page labels and bounded lifecycle with bindings.
The owner explicitly authorized local validation while the hosted queue was
blocked. [Final Linux evidence](../tests/results/marker/pdf-craft-local-2026-11-09/README.md)
at native source `891ea3d3632c6a3c3155e25b34705da6a02ec807` includes 480 native
lifecycle checks, 48 strict real-PDF and 14 cross-build checks, six actual
Rust/Dart scenarios, native admission and Python/CLI/HTTP replay. Current
Python/Dart wrappers also pass 68 compatibility checks against immutable,
hash-verified v0.17.15. Initial environment/probe failures and the corrected
incremental provenance omission are retained separately.

Continue from the task checklist's remaining Windows/macOS, Flutter archive/app
and representative OCR/retrieval gates. Do not wait on GitHub to repeat already
completed local work; rerun affected controls only when their sources change.
Keep future checkpoints on the upstream feature branch. No merge, publication
or default promotion is authorized by these execution results. Preserve unrelated
owner lanes and the exact source/artifact identities in the evidence.


## Release checkpoint — 5 November 2026

Native/WASM [v0.17.15](https://github.com/CrispStrobe/CrispEmbed/releases/tag/v0.17.15)
is published from `d28ca2ea43a95934d673d1a54177fdf721614ade`. Full candidate gates,
all 16 assets and seven hosted native readbacks pass; see the
[receipt](../tests/results/releases/v0.17.15.json) and HISTORY. LightOn4B draft PRs #155/#157
were excluded and remain with their owners. App 0.17.12, disabled package publishers,
model qualification limits and default-off LightOn3 corrections are unchanged.
Older dated release/candidate statements below describe their historical phase.

## LightOn4B conversion continuation — 4–5 November 2026

Use the [conversion review](../tests/results/qwen35-ocr/lightonocr3-4b-kaggle-conversion-review.json)
and [tensor audit](../tests/results/qwen35-ocr/lightonocr3-4b-conversion-tensor-audit.json)
on `audit/lighton4b-convert-runner-20261104`. The third Kaggle CPU attempt
completed baseline, Q8_0 and Q4_K exports and verified the experimental Hub
files from an independent worker cache. Do not repeat the conversion merely to
make historical `gguf_roundtrip_verified=false` true. The two initial failed
attempts and the successful worker's `sitecustomize` warning remain recorded.
The separately gated text/vision owners and grouped/projection components still
need integrated format-5 admission, full original/native intermediates, logits,
independent free decoding and held-out document quality before any alias or
qualification. The published GGUFs alone do not establish those gates.

## Current entry —4 November2026

Start with [the reviewed qualification continuation](ocr-qualification-2026-11-04.md),
[PLAN](../PLAN.md) and [current state](current-state-and-next-steps.md).
They give exact sources, reviewed run IDs, artifact hashes, preserved failures and
acceptance gates. MinerU's8-case panel is complete (32 numerical/28 exact decoded
arms). The complete LightOn cache+epsilon41905258340 passes24 rows/72 native calls:
all12 corrected outputs exact, minimum cosine0.999999999771;432 strict failures
and8 caps remain. The epsilon-only panel stays negative; both gates default-off.
**Next bounded lane:** paired CPU-default replay per the linked scope, preserving
explicit0, legacy/default GPU behavior and every old closure; then declare an EOS
protocol respecting the current256-token harness ceiling before Q8/Q4 work.
Do not repeat the closed panel or any originals for a default-only replay.

All10 ordinary workflows at ddb666997 pass, including actual Apple/native builds
and294 model-free controls; do not retry the pressured M1 for compilation. Raw
preservation41894992782/41897911047 is complete with verified readback through
2 February2027. Exact LightOn0.8 retained-native implementation, nested preserved
transport and the905-array admission barrier are linked; missing-other-case raw
arrays require a separate current-CPU capture protocol, not a blind old rerun.

[PR143](https://github.com/CrispStrobe/CrispEmbed/pull/143) continues after all
seven selected workflows passed at integrated `91b24764`, preserving main
`17c96639` and completed PR141 evidence; all 317 controls in 27 suites pass.
The explicit 4B converter and 24-layer precision recipe are implemented with
unqualified format 5. All 16 export controls pass at `aa661568` (333 total).
The shared workflow assertion is repaired by restoring its original inline source
step; five ordinary workflows had stopped before compilation. Separate default-off
grouped-head APIs and the selected original/meta hosted job are implemented.
Review actual meta construction and the four-case/208-stage component receipt,
then bounded vocabulary projection. Preserve existing equal-head callers, old source guards and precision
recipes; source/component success does not qualify native4B. The exact boundaries
and next acceptance gates are in PLAN and [the 4B handoff](lightonocr3-4b.md).

Historical 4 November snapshot: candidate 0.17.15 was then unreleased; the 5 November release checkpoint above supersedes it.
Read [the 3 November handoff](handoff-2026-11-03.md) for the broader non-OCR queue.
Older sections below are source-specific history; do not replay their old
preparation commands or infer current status from dated queued-job language.

# Executable handoff — updated 27 October 2026

Read this file, [PLAN](../PLAN.md), [the model contract](ultrabert.md),
[contributing](contributing.md) and [the shared consumer handoff](current-state-and-next-steps.md).
Completed evidence belongs in [HISTORY](../HISTORY.md); measured limits are in
[PERFORMANCE](../PERFORMANCE.md). The default-off CPU/F32 UltraBERT API is merged; general release/model quality
remains conditional. The app still consumes immutable CrispEmbed0.17.12.

## Completed and integrated

- Wheel packaging: macOS12.0 target consistency, actual installed bundled-library
  loading/C-ABI calls, and diagnostic Threads linkage. All4 platform legs,
  23 installed wheels and aggregation pass [39003273845](https://github.com/CrispStrobe/CrispEmbed/actions/runs/39003273845)
  at `e75a32f1882a00389bac1304797f44c08ce372d4`.
  [Report](../tests/results/packaging/wheel-matrix.json). These are preview0.17.11
  wheels, not a new release/PyPI upload; producer hashes are recorded and large
  artifact bytes stay remote.
- Social preview: reviewed PNG/metadata, all native/Flutter/WASM/secret checks
  pass at `ebcadb1ffa87750972836dd858fe03e355b0fde0`; PR68 merged.
  Deployment39009694992 succeeded at f6f84aba; live HTML/PNG checked23 October: correct absolute metadata, HTTP200/image/png,1200×630 and committed PNG bytes.
- UltraBERT source/schema, both218-tensor F32/F16 conversions, original7-case/
  2,730-stage captures, test-only full-layer native graph and scoped operator
  diagnostics. All initial failures are preserved. PR74 now adds the bounded
  default-off CPU/F32 production dispatch; full-stage failures remain.
- Native BPE plus test-only UltraBERT templates match all8 original text rows and
  explicit masks; wrong terminal-SEP and ID-zero-padding alternatives each fail
  all8. Default/zero gates and4 log controls pass
  [39007901207](https://github.com/CrispStrobe/CrispEmbed/actions/runs/39007901207)
  at `d7b84d1d4714b0d906518bbbbda21aa558d54a74`.
  [Report](../tests/results/ultrabert/tokenizer-audit.json). This does not exercise
  public model loading, bindings or task quality.
- OCR quantization panel, public evidence auditor, LFM2.5 Encoder and typed
  EmbeddingGemma milestones remain archived; their open quality/GPU/performance
  tasks and permissive OCR queue remain in PLAN. PR67 platform/Flutter/WASM/
  contract/secret checks pass at `bc1d990504a7816bfec93277ba0096fc4efa7cd4`.

- MI-GAN's bounded fixed256 CPU/F32 prototype is integrated through
  [PR85](https://github.com/CrispStrobe/CrispEmbed/pull/85) at`1b74b12a`.
  [Corrected40344396533](../tests/results/migan/native-parity.json) at
  `2526fcac5ee76e8a476157291d8277781e6348e4` passes494 comparisons and all8
  image gates against original40330674649/`9bd33154`. The initial256 stale
  observer fields remain in [the rejected receipt](../tests/results/migan/initial-native-parity.json);
  the repair retains test-only allocation owners and preserves all8 ordinary
  final hashes. This completes the prototype, not issue71's product/API,
  representative subtitle/perceptual/video or model-publication work.
- [RoPE40336758177](../tests/results/ultrabert/rope-attribution.json) at
  `b689f871fffe33b741061269561fc2ebb276ff97` completes the bounded operator
  lane:1,344 comparisons/336 bit controls pass. No production RoPE gate follows.
- [OvisOCR3 preservation40287253703](../tests/results/qwen35-ocr/ovisocr3-vector-preservation.json)
  is integrated throughPR83: all1,662 original payloads survive verified remote
  copy/readback. Copy12635202371 expires24 January2027; source-quality and
  publication failures remain unchanged. MI-GAN's corrected artifacts and the
  RoPE raw artifact also expire24 January2027; renew exact bytes before expiry.

## UltraBERT attribution — completed operator evidence; F32 quality pending

### U1 — Completed local and RoPE audits; remaining numerical debt

Corrected [39009703362](https://github.com/CrispStrobe/CrispEmbed/actions/runs/39009703362)
completed all14 native arms at `f6f84aba6ba22b27b9f15cfc08f1d182524062d2`.
[Complete report](../tests/results/ultrabert/local-operator-audit.json) preserves
all producer fields. All28 log hashes were independently checked/reparsed;
ordinary/exact/84 OPERATOR records exactly match the earlier reviewed audit.
All700 exact controls pass;183 F32/1,294 F16 ordinary failures remain.

The additional42 LINEAR records pass all21 F32 probes; F16 retains six down
projection failures against original F32 targets, max1.12353516. SiLU/product
probes pass both formats. Newly executed Python local down differs from the
frozen full-model output by up to0.0029296875; original anchors are retained.
This does not identify a broken activation or establish full-model parity.
The red job is the expected strict numerical conclusion, not structural failure.
Do not repeat it without a justified new experiment.

The bounded M1 audit atf0dbe58d is complete and independently reviewed; see the
[returned report](../tests/results/ultrabert/m1-validation.json). Do not repeat its
threads/MKLDNN arms. The distinct [RoPE audit40336758177](../tests/results/ultrabert/rope-attribution.json)
also completes: all336 current original table fields match the frozen tables,
and all336 source-table-fed native Q/K rotations are bit-exact. Ordinary Q/K
error stays below0.000161648. Empty position0 rotation is exact and cannot
explain earliest empty pre-RoPE Q or strict empty-replay drift; composed
nonempty causality is unmeasured. No production RoPE gate is justified.
Further attribution needs a distinct hypothesis using preserved inputs/weights
and actual backend fingerprints. Keep all strict replay modes and original
0.99999/0.002 gates; never replace frozen full-model anchors with local targets.

### U2 — Attribute remaining numerical differences

[Initial native report](../tests/results/ultrabert/initial-native-parity.json):
F32 has183 intermediate failures; F16 has1,294. F32 raw CLS cosine rounds1.0,
max error6.72340393e-5; this does not waive layer errors. Fixed gates remain
cosine0.99999 and max absolute0.002. F32 first threshold exceedance is layer14
FFN output, after smaller layer0 projection/norm differences. Compare magnitudes,
RMS, exact stage order and final raw/normalized CLS, not cosine alone.

[Original-input operator report](../tests/results/ultrabert/operator-audit.json)
passes41/42 F32 probes: Unicode whole MLP error0.0048828125 drops to0.000671386719
with frozen gate/up. F16 retains24 local failures. U1 shows all F32 local
SiLU/product/down probes pass while composed errors remain; replay
projection/reduction alternatives only where its results justify them. Preserve
working gated alternatives and rerun the unchanged complete panel for a correction.

Strict original replay is separately unresolved. Isolated replay rejects an
empty gate difference2.0265579223632812e-6; full replay rejects287 empty-case old
payloads, first layer0 Q5.960464477539062e-7 despite hook neutrality.
[Isolated failure](../tests/results/ultrabert/initial-linear-capture-failure.json),
[full failure/all differences](../tests/results/ultrabert/full-forward-capture-failure.json).
Both used the same pinned Python/Torch/Transformers versions; hardware/reduction
cause is not established. Record actual backend/CPU/library fingerprints and
check loaded tensor bits and earliest operator inputs before attributing cause.
Both strict replay modes must remain available; never silently regenerate their
anchors or call U1 local targets full-model parity.

### U3 — F32 API and Rust/Dart bindings merged; complete remaining input surfaces

[PR74](https://github.com/CrispStrobe/CrispEmbed/pull/74) merged3f3d023a after
all exact-source4be9f864 checks, including ten Build/Flutter39943915528 jobs.
[API39943940607](https://github.com/CrispStrobe/CrispEmbed/actions/runs/39943940607)
passes all twelve pooled/seven actual text-row and C API/Python/CLI/HTTP checks.
[Public API evidence](../tests/results/ultrabert/public-f32-api.json).
The default-off CPU/F32 path covers ordinary text and sequential batches,512
attended tokens including BOS, explicit prefixes and raw/normalized CLS. Literal0
rejects. Public pairs, reserved-token inputs, F16/quantized/GPU/Matryoshka remain
excluded. Historical183/1294 intermediate failures and strict replay failures
are unchanged; F16 raw CLS0.0185 still fails all seven original cases.

Merged [PR75](https://github.com/CrispStrobe/CrispEmbed/pull/75) at2f078406
integrates actual wrapper consumers and a `bindings_only` workflow arm.
Initial39972325056 built Rust/library but stopped before inference on a
versioned-SONAME checker bug. The exact-path guard is corrected; failure is
archived in initial-bindings-loader-failure.json. Corrected39979622930 passes all42 pooled metrics/14 binding ID rows and
consumer/gate/failure contracts, independently checked with all artifact bytes.
[Evidence](../tests/results/ultrabert/public-bindings.json). Raw/dense/normalized-token
CLS maxima are6.723403930664062e-5/5.941838026046753e-7/
6.07222318649292e-7, with minimum cosine0.999999999994188 in both languages.
The initial loader failure, unchanged frozen references and all183/1294 full-stage
failures remain. Do not repeat the successful model run; preserve remote raw
vectors/logs before their21 January2027 expiry.
Pair API is a later explicit contract: BOS0+A+SEP15+B, no terminal separator,
attended BOS despite pad ID0; do not change the generic BERT template globally.
The optional [M1 native API handover](handover-m1-ultrabert-f32-api.md) supplies
Apple execution coverage without repeating the completed Python audit.

### U4 — Independent quality, quantization and publication

The [owned retrieval smoke](ultrabert-retrieval-smoke.md) is complete in
[39950831201](https://github.com/CrispStrobe/CrispEmbed/actions/runs/39950831201)
at812e56e5/native4be9f864. All32 actual IDs/64 vector comparisons pass; original
SentenceTransformer/native Recall@1/MRR@10/NDCG@10 all1.0 and all8 top1 match.
Raw/normalized maxima7.343292236328125e-5/5.513429641723633e-7, minimum cosine
0.999999999999019. [Full scores/provenance/review](../tests/results/ultrabert/retrieval-smoke.json).
Both structural initial failures are retained. The original wrapper ran first;
raw vectors/logs remain remote in ultrabert-retrieval-39950831201 through
21 January2027. Preserve the same bytes before expiry; use verified original_run
reuse for justified native retries, never regenerate these original anchors.

The full canonical SciFact panel is executing as
[40375626336](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40375626336)
at`e35cd1a0ba3c2dcac1fdfbded739f5663d0b8902`, after independently reviewed
original-only [prepare40372423343](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40372423343).
[The preparation receipt](https://github.com/CrispStrobe/CrispEmbed/blob/025b3424002bad099e9827e7b5b52c3f033d461e/tests/results/ultrabert/scifact-canonical-preparation.json)
freezes all5,483 actual wrapper ID/mask rows before forward:300 queries/5,183
documents,460 documents right-truncated to512 tokens, no truncated queries or
dropped rows. Thirteen original preflight rows are hook-neutral; conservative
worst-original-shard projection is2,840.06 seconds against13,200 seconds.
The eight original shards and frozen original receipt must precede all eight
native shards. Numerical gates remain0.002/0.99999; NDCG@10/MRR@10/Recall@100
degradation must stay within0.001 and top1 agreement at least99%. Full vector,
ranking and all-miss/margin review remain pending; preflight is no quality proof.

Strict author-column v1 rejections remain preserved. Distinct canonical v2 was
chosen before model outputs after exact legacy-JSONL/Parquet equality and a
complete author-difference journal; literal stored columns/query prefix are
retained without normalization. Its data/model notices remain distinct, including
CC BY-SA4.0 benchmark terms and upstream claim/abstract attribution. Public
pairs remain excluded. The candidate's UltraBERT-specific right-truncation gate
is default-off; unset/literal0 retain overflow rejection. Longer contexts and
GPU/latency/RSS need separate plans. Do not repeat the four old backend arms.

Quantization needs declared development/calibration inputs plus independent
quality evaluation; keep norms and other critical precision choices measured.
Use `crispembed-quantize` for Q4_K, retain failed recipes and their errors. Complete
Apache license/notice/base provenance, HF model card, remote byte/hash verification,
pinned aliases and empty-cache downloads only for a validated candidate. Do not
publish current experimental UltraBERT artifacts. Base150M/380M masked-LM heads
are separate later ports; do not discard the untied head or infer task-head training.

## Original arrays preserved; use the verified copy after original expiry

Original producer38997562520 at `0573f1847db68914052a98341a22fceeb1358518`
was copied without regeneration by [39913800444](https://github.com/CrispStrobe/CrispEmbed/actions/runs/39913800444).
All seven archive hashes/2730 stage payloads and original conversion records pass.
[Preservation report](../tests/results/ultrabert/reference-preservation.json)
records original identity and inventory. Remote artifact
`ultrabert-original-38997562520-preserved-39913800444` expires
**21 January2027 06:48:52 UTC**. Original artifact expires31 October2026.
The native workflow accepts `reference_run=38997562520` plus
`preserved_run=39913800444`; original report/source/payload checks remain intact.
Before the new expiry, make another verified remote copy or durable archive,
without rerunning original inference. Do not use the preservation run as a new
reference producer or silently substitute recomputed arrays.

Bounded reproducibility [39915714794](https://github.com/CrispStrobe/CrispEmbed/actions/runs/39915714794)
completed at8031ae1c. [Full report](../tests/results/ultrabert/reproducibility.json)
retains four arms ×seven cases ×386 captured stages and112 same-input projection
records. Every case first differs at layer0 Q;287 stages differ in every arm.
All selected loaded weight bits match the pinned checkpoint. MKLDNN on/off is
identical at fixed thread count; threads1/2 change document projections/full
outputs, but neither reproduces frozen anchors. F64 projections do not restore
all frozen values either. This narrows controls without establishing a cause.

The [M1 handover](handover-m1-validation.md) records the completed independent
CPU/BLAS comparison. Full returned diagnostics preserve earliest RoPE differences,
original projection inputs and raw/normalized CLS. Worst raw CLS6.52e-5 and
normalized6.41e-7 do not imply every hidden state passes: long/padded hidden
error0.005791664 remains. Retain original0.99999/0.002 gates and native183/1294
failures. Next use the scoped F32 output lane U3 rather than rerunning unchanged
backend controls; any further attribution experiment needs a distinct hypothesis.

## Other executable fronts and boundaries

| Lane | Next bounded action | Completion evidence / limits |
| --- | --- | --- |
| Integration CI | Completed39009694933 at f6f84aba: all10 Build jobs including Flutter; WASM/lint/contracts pass | Scheduled health/OCR regression green through22 October; rerun affected checks for new code |
| PR68 deployment | Completed39009694992; live metadata/PNG verified23 October | Deployment revision f6f84aba; no new app/runtime release |
| PosFormer PR73 | Merged75e87ea6 after source790f9a6b all checks, Build/Flutter39933251542 and dedicated39933245147 pass | Source/default lane complete; actual successor assets/consumer qualification and original-checkpoint diagnosis remain;7/50 unchanged |
| Version/release | Development main0.17.13; published/app0.17.12; actual Linux compatibility measured | PR73 restores the published trained default with legacy0 retained. Actual successor artifact/hash/consumer qualification remains required before any tag |
| Qwen OCR numerical debt | Use original-embedding/vision isolation and controlled linear-reduction probes in PLAN | Keep924 historical records/56 failures, held-out F16 six/13 failures and all decoded/quality gold/caps; no numerical waiver |
| OCR quantization/publication | Independent development/quality work after the completed nine-run Q8/mixed/Q4 panel | No tested recipe currently qualifies; Q4 receipt truncates/unclosed HTML. CER/WER, cells, completion, confidence and format matter, not cosine alone |
| Permissive OCR queue | OvisOCR2 reviewed [native40049244654](../tests/results/qwen35-ocr/ovisocr2-model-audit.json) passes14/14 frozen arms; [public40053283383](../tests/results/qwen35-ocr/ovisocr2-public-surfaces.json) passes27 arms; [first F16 quality40056641800](../tests/results/qwen35-ocr/ovisocr2-f16-quality.json), publication40074370335 and actual published consumer40080458492 pass. Profiling, issue71 feasibility and [fourth selective quant review](../tests/results/qwen35-ocr/ovisocr2-q4-attention-f16-quality.json) are complete | All four quant attempts are rejected; published F16 remains selected. Expanded-runtime F16 replay40178330437 matches the frozen first run, but final-source14/11 are positive;2048 is a completed numerical rejection. OvisOCR3 original reference is captured; its original eleven-case plain OCR quality is negative at the fixed1024 cap. Native14/F16 fidelity are reviewed; public diagnostic is independently positive with model/publication flags false; no OvisOCR3 alias or publication. Preserve initial failures and raw strict flags |
| Existing encoders | LFM2.5 official F16 CPU/CUDA T4 audit passes594 direct checks/both15-case API panels; [report](../tests/results/lfm2-encoder/cuda-f16.json). One-session paired T4 timing passes independent420-sample review | Other GPU/precision/MMQ, throughput, longer contexts and independent quality remain open; typed Gemma GPU/task/performance is separate |
| OCR portfolio/app | Select one bounded portfolio task from PLAN or app lane in shared handoff | Retain original fixture/metric/decoded acceptance and owner; SAM work belongs to its existing owner; no unrelated dependency upgrade |

All builds, suites, model/batch/browser work run on hosted CI or authorized remote
GPU resources. On shared infrastructure, first inspect load/RAM/swap/free space.
Use isolated worktrees, preserve unrelated files/owners, and keep private machine
setup/access notes ignored. Optional ignored environment notes may supplement
this public handoff; the task definitions above do not depend on them.

## Completed bounded paired GPU performance; follow-ups remain

`tools/kaggle/lfm2-encoder-cuda-performance/` initial recipe9fd70ce5/versionv1 hit its30-minute build timeout at97%, before
inference. Versionv2/7a17864f extends only the build limit to60 minutes, journals
timeouts and terminates its process group. Original worker bytes are unchanged. The
v2 run completed all four blocks and15 cases. Independent review matches the
pinned recipe/worker and all18 source declarations, selected build/configure/
placement logs, four raw-block SHA/content pairs and all60 rows/420 timing
samples. CPU0/CUDA180 scheduler `MUL_MAT` assignments confirm placement. In
this one T4 session all15 cases are faster on CUDA (3.48–120.11x); pooled14-
sample median9/20/649-token latencies are136.5423/4.88886 ms,
304.819/11.0264 ms and9667.336/80.4885 ms (CPU/CUDA). The
public script pins the audited runtime898af2c2, F16/modelbb26e78c and complete
original fixturee3599a94 hashes. CPU/CUDA/CUDA/CPU processes retain all per-case
seven-repeat latencies after two warmups, initialization separately, exact IDs
and original CLS gates. Scheduler probes require actual CUDA use and CPU
control isolation. Peak RSS includes initialization/quality probes; no VRAM
peak, throughput, full GPU residency or general speedup claim is justified.
Reported CPU/CUDA CLS gates pass, but raw CLS arrays were not retained in the
performance artifact, so those numerical metrics cannot be independently
recomputed there. The separate594-stage audit remains the stronger numerical
evidence. Retain raw reports and the v1 timeout; other hardware, precision,
throughput, task quality and defaults remain open.
[Full timing producer and independent review](../tests/results/lfm2-encoder/cuda-f16-performance.json).

Development desktop CPU portability merged via
[PR76](https://github.com/CrispStrobe/CrispEmbed/pull/76) at1f8ff4d5.
Actual [39979940916](https://github.com/CrispStrobe/CrispEmbed/actions/runs/39979940916)
passes Linux/macOS/Windows desktop configure/build/smoke/install jobs; all three
pin both native-off options and pass the release CPU-baseline checker before
compilation. [Reviewed flags and log hashes](../tests/results/packaging/development-cpu-baseline.json).
Cross-host installed bundle reuse and successor release assets remain separate.

## OvisOCR2 completed qualification and follow-ups

Frontend PR78 merged918c1c8d after exact pixels/IDs/grids/masks/template,
Unicode and negative controls40017014043. Controlled original GPU recipe5fe3fc90
passes actual FP16/TRITON_ATTN decoder/Torch-SDPA vision/Triton-GDN execution.
Both image references reach EOS248046; the unchanged auto-FlashInfer T4 path
fails and is retained. [Full GPU proof](../tests/results/qwen35-ocr/ovisocr2-vllm-reference.json)
and [immutable fixture preservation](../tests/results/qwen35-ocr/ovisocr2-vllm-reference-preservation.json)
keep the exact original bytes; do not regenerate them or modify the positive
GPU receipt now consumed by downstream source/hash gates.

The initial native run
[40041958521](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40041958521)
at cc038b00 retains its943 frozen fields,871 earlier byte-identical members
and12/14 result; both vision arms fail unchanged budgets in the
[initial numerical evidence](../tests/results/qwen35-ocr/initial-ovisocr2-model-vision-failure.json).
Existing precision A/B40047163838 atdf65e911 passes the `both` and
`cascade_precise_attn` presets for F32/F16. The reviewed
[full frozen replay40049244654](../tests/results/qwen35-ocr/ovisocr2-model-audit.json)
at a2a17735 uses explicit `both`, passes all14 native arms, retains all943
original fields and matches nine IDs/EOS248046/`Hello OCR\n\n12345`.
Its four raw strict0.002 vision exceedances remain recorded and pass the
unchanged backend-calibrated budgets. Do not recapture the original reference.
Initial40034685690 stopped before
forward on the tuple/list processor guard. The correction compares exact JSON
values and records every field/type; second40039159696 confirms it before
stopping on the generation-config assumption. The corrected source checks metadata
AutoConfig and actual raw-config fallback separately, with exact equality.
Third40040392649 confirms both, completes original forward, and stops on72
uncaptured dictionary-backed cache fields. The completed cc038b00 capture observes integer0
states and required all871 retained NPY members unchanged plus exactly72 new
stages before native work. Artifact12539012965 stays remote, expires21 January
2027; preserve it remotely before expiry. Raw decoded output and all source
contracts remain unchanged.
[Initial report and replay evidence](../tests/results/qwen35-ocr/initial-ovisocr2-model-processor-contract-failure.json). Download only
`ovisocr2-model-reports-RUN`. Keep the large model/reference and raw actual
native vector artifacts remote, retrieving specific diagnostics only when needed.
Trace the earliest differing original module with absolute errors/norms, caches,
all scores and actual decoded IDs/text/EOS; retain all failures and raw strict
flags. Existing vision/final-norm original backend controls are captured before
candidate outputs, with unchanged hidden/cache/logit thresholds.

The eleven-case original GPU quality reference is complete and
[preserved](../tests/results/qwen35-ocr/ovisocr2-vllm-quality-reference.json). All
cases reach EOS; all eight authored texts have WER0. Strict-v1 table border
attribute failures remain retained. Original HF and native quality are separate.

Actual [public40053283383](../tests/results/qwen35-ocr/ovisocr2-public-surfaces.json)
at b33c5bad passes27 C/Python/CLI/HTTP/Rust/Dart model-backed arms with
exact text and bounded confidence. The frozen
[original HF eleven-case quality40054043629](../tests/results/qwen35-ocr/ovisocr2-original-quality.json)
at a0784b19 has all11 EOS248046/no cap, eight synthetic WER0 cases and15/15
inventory cells under the predeclared Ovis presentation policy. Its raw
newline CER, high realistic document text errors and strict-v1 border parse
failures remain visible. The independently reviewed
[first native F16 quality40056641800](../tests/results/qwen35-ocr/ovisocr2-f16-quality.json)
at638380f6 completes all eleven cases. Its1,841 generated IDs, raw text and
processed text match frozen original HF case by case; every case stops at
EOS248046 without a cap hit. The eight authored cases have WER0, the inventory
has15/15 cells, and bounded synthetic/document paired screens pass. Its
F16 GGUF remains the qualified `d3a733a5...` checkpoint, now published
byte-identically as documented below.
The first F16 wrapper was frozen at8b421ba5 with file SHA-256
`ff68a1cd4c4cc74b5092b748a69bd61c29b80c823b1d4219985ee3595c508bd6`.
Its small report artifact is12547361841 (`ovisocr2-quality-reports-40056641800`),
ZIP SHA-256 `e99344ae5b0c54bc8d3d6db680a8431e6829c9b75e755049d20ab1632534c90f`;
the producer JSON SHA-256 is `648b2c252b08e1e56008fe81b2ce5aa9c1390eaf9cf93b7b8e5699303cf0925e`.
Reuse the reviewed wrapper and small report for quant source/score gates.
The first native run used an AMD EPYC7763 CPU with two threads; original HF ran
on a different CPU. Per-case wall times and cumulative child RSS are diagnostic;
do not claim a paired speed result or eleven-case identity across hosts.

Quant phases use the immutable first F16 eleven-case scores, original inputs
and independent review. The reusable
[quality workflow](../.github/workflows/ovisocr2-quality.yml) defaults its
quant host control to one actual `dev-hello` F16 case after exact source-tree,
ggml gitlink, runner/environment/CMake AST, package and thread checks against
the first run: ten Git tree/blob paths, six AST contracts and25 recorded
native source hashes must agree. Its actual PNG/RGB, nine IDs, text, EOS,
cap, confidence, wall time and cumulative RSS upper bound are recorded.
Direct driver calls default
to the original `full` eleven-case host control; the workflow also accepts
`full`. The short control supports only a one-case host check. The full
eleven-case F16 quality baseline remains the first reviewed run, while each
quantized candidate still runs all eleven cases, the complete original
numerical comparison and a retained before/after 473-tensor audit. Calibrated
Q4 additionally retains the small development importance files separately
from the large candidate GGUF.

Protected [Q8 40061433357](../tests/results/qwen35-ocr/ovisocr2-q8-quality.json)
is complete and independently rejected. The first captured
`prefill.decoder.layer.0` error is0.00376427 (cosine0.999920726); all eleven
cases stop at EOS without a cap, but the two-column page changes `Lorem Ipsum`
to `Lorem Ispum` and grows697→700 generated IDs with worse raw/content
CER/WER. Ten cases retain first-F16 IDs/text. The complete negative Q8
diagnostic authorizes separate Q4 experiments and blocks Q8 publication.
Actual [plain Q4](../tests/results/qwen35-ocr/ovisocr2-q4-quality.json) and
[calibrated Q4](../tests/results/qwen35-ocr/ovisocr2-q4-calibrated-quality.json)
are complete and rejected for numerical and document nonregression failures.
All11 cases in each reach EOS without caps; F16 local controls pass18/18.
The72-vector [development-only calibration proof](../tests/results/qwen35-ocr/ovisocr2-q4-calibrated-calibration.json)
is positive separately from candidate qualification. All473 tensor records and
261 raw manifest entries per Q4 arm are retained; large payloads stay remote.
[Q8 candidate-only replay](../tests/results/qwen35-ocr/ovisocr2-q8-raw-diff.json)
retains243 vectors and first QKV max0.0564889908, without replacing the rejected
Q8 quality wrapper. Earlier pre-model failures and raw strict flags stay in
HISTORY and their immutable receipts.

[Completed selection](../tests/results/qwen35-ocr/ovisocr2-quant-attempts.json)
chooses qualified first F16. [Actual publication40074370335](../tests/results/qwen35-ocr/ovisocr2-publication.json)
at121dc943 passes upload and immutable empty-cache full readback at
[Hub b7229e46](https://huggingface.co/cstr/OvisOCR2-GGUF/tree/b7229e46f31bcf342d0999966bae8a03bf02bb07).
Anonymous tree/small-file verification passes; no probes/test weights are
included. The [initial403](../tests/results/qwen35-ocr/initial-ovisocr2-publication-authorization-failure.json)
stays separate; the temporary publisher binding is removed after success.
The real `ovisocr2-f16` URL/SHA alias and both loader fixes are wired. All25
recorded native source files and qualified `src`/ggml/CMake objects remain
unchanged; ten current consumer controls pass, including native-source drift
rejection and Darwin RSS units. Actual
[consumer40080458492](../tests/results/qwen35-ocr/ovisocr2-published-consumer.json)
at5296e955 passes two fresh-cache full model hash checks, offline CLI cache
reuse and actual CLI/HTTP text, region and existing confidence budgets. Both
independent reviews verify all seven report members/six logs, seven helper and
25 native source hashes. Public APIs expose no IDs/stops; the separately frozen
native nine-ID/EOS proof remains unchanged. PR79 is merged after final-source
and merged-source checks. The original qualification loop is closed. Bounded
latency/RSS attribution is now complete in
[the profiling receipt](../tests/results/qwen35-ocr/ovisocr2-profiling.json) and
[PERFORMANCE](../PERFORMANCE.md).
Model publication does not upgrade the app or create a runtime release.
The optional [M1 consumer handoff](handover-m1-ovisocr2.md)
pins the same published model and native code with corrected Darwin RSS units.
It is an optional Apple alias/API audit; full original backend qualification remains Linux.
The app remains pinned0.17.12; published F16 and wired source alias do not upgrade it.

### Next work after the completed bounded Ovis audit loop

The bounded decoder weight-cache follow-up is complete. Actual inference
[40215901483](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40215901483)
at`e6ee5afd93b2c49d3107e0b518e0944eaa6ada80` passes all28 native programs and
the eleven-case F16 quality job, with all1,841 first-F16 outputs/confidences
exact. Its overall workflow is red because a new manifest adapter incorrectly
required a`file` field absent from decoder records. Preserve that rejected
producer and [initial failure](../tests/results/qwen35-ocr/initial-weight-cache-manifest-failure.json).
[Analysis-only40222430001](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40222430001)
at`02cdfa7bf7ceb7d0ae46abd6c0a7de59a0cbbf3b` rehashes the actual3,324 retained
vectors and qualifies all14 arms per gate with1,662 bit-identical pairs.
It performs no inference/conversion and creates no new original reference.
[Full reviewed evidence](../tests/results/qwen35-ocr/ovisocr2-weight-cache.json),
[quality](../tests/results/qwen35-ocr/ovisocr2-weight-cache-quality.json).

The cache is per context, decoder-only,256MiB default/1GiB hard retained-buffer
limit, stable first-fit/no eviction; quantized matrices and the970MiB full head
retain the original fallback. Serial/parallel cold admission, oversized fallback,
literal0, reset, independent and survivor controls pass on all three native
platforms in [40216852682](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40216852682).
The runtime/CMake/numerical checker remain identical to the actual inference
source above; subsequent changes strengthen the component fixture and fix
postprocessing. Three timing pairs give only2.734% cold/0.797% warm median
reductions, one warm regression and increased RSS; keep the default **off**.

For justified future cache audits use the`weight-cache` phase of
`.github/workflows/ovisocr2-metadata.yml`, reviewing its exact source pins first.
The`weight-cache-reanalysis` phase accepts only source run40215901483 and its
pinned preserved artifacts; do not rerun it without a new analysis concern.
Older`current-replay`/larger-input helpers intentionally reject the new cache
runtime source scope. Use their retained exact producer source/arrays for2048
attribution, or declare a separately versioned source contract; never widen a
historical allowlist silently. Raw artifact12609314203 remains remote through
23 January2027; preserve its original bytes before expiry. The first-FFN
quantized-weight attribution below is complete. The subsequent norm/position
operator work is complete; its corrected composed panel remains pending below.
Adoption needs representative paired resource evidence; app/runtime release and other model qualifications
remain separate.

The [issue 71 source feasibility audit](inpainting-feasibility.md) is complete.
MI-GAN has separately licensed MIT code and weights. Its integrated fixed256
original/native prototype now passes the bounded unchanged panel above. Public
API/registry, representative still-image/subtitle/perceptual/video quality and
publication remain pending under [issue71](https://github.com/CrispStrobe/CrispEmbed/issues/71).
LaMa still needs authoritative checkpoint terms and an FFT-capable implementation.
The 1 November source addition implements the separate MI-GAN512,
Moebius and PixelHacker CLI profiles. The [engine/reuse guide](inpainting-engines.md)
records the exact source contracts, licence evidence, shared native components,
converters and reference workflows. Subsequent authorized CPU execution is in
the [optimization report](inpainting-optimization-results.md), with exact source,
model, binary, raw timing and output identities. The resumed PixelHacker ordinary
API pair is complete and passes native RGB agreement; it is separate from the
preserved earlier cancelled run and does not qualify original CUDA/FLA parity.
Moebius depthwise preserves all tested final RGB, but its noisy ordinary pair
has a worse median; keep it outside the recommended preset. SHA acceleration
verifies every model byte, with explicit scalar fallback. The private larger
workspace screen is not integrated. Follow the current report's actual CLI
status and the remaining CUDA/Metal, strict intermediate, representative
perceptual/video and release gates; do not repeat completed CPU runs as if they
were still source-only preparations. Keep all new gates off by default and
preserve all earlier receipts and numerical failures.

The fourth OvisOCR2 precision attempt,
[attention-F16/FFN-Q4 40172527229](../tests/results/qwen35-ocr/ovisocr2-q4-attention-f16-quality.json),
is complete and independently rejected. All473 tensor records satisfy the
declared72 FFN-Q4/401 byte-exact policy, including78 unchanged F16 attention
matrices. Both first-linear probes pass. The full decoder first fails at
`prefill.decoder.layer.0` (maximum absolute error0.0328894854, minimum cosine
0.997915924); historical-receipt content CER/WER and two-column raw/content
CER/WER regress despite11 EOS completions. The
[four-attempt selection](../tests/results/qwen35-ocr/ovisocr2-quant-attempts-v2.json)
keeps the published F16. Do not tune the frozen held-out cases or replace the
first F16 receipt.

The expanded-runtime OvisOCR2 F16 replay
[40178330437](../tests/results/qwen35-ocr/ovisocr2-expanded-runtime-f16-quality.json)
independently matches all1,841 frozen first-F16 IDs, raw/processed text,
stops, caps and input/confidence records on11 pages; both paired quality screens
pass. This preserves the first baseline and does not qualify subsequent core
edits. The [final-source frozen14-arm run40183491593](../tests/results/qwen35-ocr/ovisocr2-final-runtime-frozen-replay.json)
is independently positive with unchanged comparison metrics. The
[final-source F16 eleven-case run40183493328](../tests/results/qwen35-ocr/ovisocr2-final-runtime-f16-quality.json)
is also independently positive, including all1,841 IDs/text/stops/confidences
and both recomputed quality screens. The bounded larger-input run
[40177774574](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40177774574)
is complete and independently reviewed in [the combined receipt](../tests/results/qwen35-ocr/ovisocr2-larger-inputs.json).
Frozen/1024/1200 pass14/14;2048 passes8/14 with six composed prefill/full-prefix
norm failures (F32/F16 max0.003945589/0.004386902). Original prepared embeddings
pass; all nine IDs/raw text/EOS still match. No numerical waiver follows.
Default1024 remains;2048 is a four-gate unqualified experiment. Full producer JSON
is retained in Git, large raw arrays remotely. Follow the scoped2048 attribution
lane in PLAN before broader-page promotion.

OvisOCR3 [metadata](../tests/results/qwen35-ocr/ovisocr3-metadata.json),
[original943-stage reference](../tests/results/qwen35-ocr/ovisocr3-original-reference.json)
and controlled original GPU proof are reviewed. Its
[original eleven-case plain OCR capture40178328864](../tests/results/qwen35-ocr/ovisocr3-original-quality.json)
preserves all outputs and is **quality negative**: the two-column page reaches
the frozen1024-token cap without EOS (CER0.52365, WER0.83993). Keep the prompt,
gold, cap and scorer fixed. The earlier native14 run40179894600 exposed two
test-harness classification/prompt defects; the final-source native14 run
[40183489780](../tests/results/qwen35-ocr/ovisocr3-native-model.json)
is independently positive:14/14 arms,29 native source files, both473-tensor
exports and1,662 raw declarations. Four strict vision flags per precision remain
under unchanged original-backend calibration. The distinct Ovis3 context rejects
1200 patches even with old2 large-image flags enabled, then recovers.
[Paired F16 eleven-case40187405735](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40187405735)
is independently reviewed at ee719aef: all11 source cases/1,679 IDs/raw text/
stops/caps match, with identical raw scores and negative source completion.
Selected-probability max absolute error versus original F32 is0.0002462863;
confidence arrays are finite/aligned, not bit-exact. Native source and all
reviewed gates are bound before weights. [Interface-only diagnostic40196755934](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40196755934)
is independently positive on all29 recorded checks across C/Python/CLI/HTTP/
Rust/Dart, ABI/cache and14 expected negative gate/profile/prompt probes; see
[the reviewed diagnostic](../tests/results/qwen35-ocr/ovisocr3-public-diagnostic.json).
Its dispatch must explicitly name
`ovisocr3-native14-f16-40183489780`; initial40196033239 omitted that argument
and failed safe before model transfer/build, with its original report retained. Even faithful diagnostics cannot mark the model qualified or publish
an alias while the original completion screen fails. Keep OvisOCR2 and OvisOCR3
proofs, prompts and stop scopes distinct.

The active order and acceptance gates remain in [PLAN](../PLAN.md). Preserve
large model/reference/raw-vector artifacts remotely and inspect only small
reports here. Do not promote queued work, a component cosine, or a source audit
to decoded-quality or publication proof.


### Completed bounded first-FFN attribution — PR82 integrated

`audit/ovis-ffn-20261025` implements the [frozen five-arm protocol](ovisocr2-first-ffn-attribution.md).
Use metadata workflow `phase=first-ffn` on that branch. The test-only executable
includes the actual decoder source; production `src` remains byte-identical to
native tree `e5cbd629818f0424e272bc84469e9375eee804d2`, ggml `890278a8`.
It consumes rejected run40172527229's exact candidate/raw artifacts and original
reference40049244654, with service/ZIP/member hashes checked remotely. Original
SF-derived F16 matrix hashes must reproduce the frozen before-quantization
records. No original array is regenerated, and no new candidate is quantized.

[Actual40231922668](../tests/results/qwen35-ocr/ovisocr2-first-ffn-attribution.json)
passes all five arms at`a5883feb`: all11,010,048 independent dequantized values,
original reconstructed layer and retained rejected native layer match exactly.
Same-weight FFN errors stay below1.669e-6; original Python with Q4 reproduces
layer error0.03288919. No local implementation mismatch is identified. Small
ZIP/source/log review covers all20 metrics; large raw arrays remain remote and
were not separately downloaded for review. Raw artifact12613722786 expires
23 January2027. All document-quality rejections/published F16 remain unchanged.
Two superseded dispatches were cancelled while queued before model execution.
PR82 merged at`160520e8086cccb87a4dc577f684a5f5b0aa7c10` after all22 final PR
checks; all11 fresh-main workflows pass, including
[Build40234266896](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40234266896)
and [metadata controls40234266978](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40234266978).
All five actual audited file hashes and the native source tree match main.
Production source did not change, so this is no runtime release or app upgrade.
Use the separately scoped2048 attribution lane; any new precision
selection needs a fresh development/evaluation protocol rather than fitting the
observed held-out documents. Review the separately executing corrected2048
composed panel; MI-GAN product work remains distinct. Leave SAM with its owner.


### November Ovis3 vector expiry — preserved copy available

[Preservation40287253703](../tests/results/qwen35-ocr/ovisocr3-vector-preservation.json)
copies source40183489780/26dcb07f without inference. Source artifact12595929739
expires24 November2026; copy12635202371
`ovisocr3-native14-raw-40183489780-preserved-40287253703` expires24 January2027.
It contains `original-native-vectors.zip` and `member-manifest.json`. The inner
ZIP retains source SHA006d73e811f18bad66dabf9c1cf7f8476b0c845957d733e4a2fcd3a599a5cd3b;
the wrapper ZIP is SHA cb82d736244ed1af5ac912e7f32f06a85b9f0198f543f212e0be7dc9ca836695.
All1,662 manifest payloads are rehashed twice on hosted CI, including actual
remote readback; the small manifest reconstruction/review is recorded separately.
Use this as a preserved source archive, never a new reference producer. Retrieve
and inspect large archives only on hosted resources. Original numerical flags,
source-quality failure and publication-disabled status stay unchanged. Preserve
other January archives before their recorded deadlines; future renewal must
verify these original ZIP/member bytes rather than regenerate model outputs.


### Current executing loop,26 October — completion remains pending

The integrated MI-GAN prototype, RoPE audit and Ovis3 preservation above are
completed evidence. The remaining loop requires actual review of these lanes:

- Ovis corrected composed [40376882009](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40376882009)
  at`8bb9f074d1ca6fa2cb2be6a892fc2fd116202912`: both eleven-case quality jobs
  pass all1,841 IDs/text/stops against the first F16 baseline; gate1's measured
  maximum confidence difference is2.4796e-5. Full frozen/grid numerical review
  remains pending. Initial40356657327 stopped on raw/public report path
  redaction before the affected fourteen-arm audits; its
  [negative receipt](https://github.com/CrispStrobe/CrispEmbed/blob/8bb9f074d1ca6fa2cb2be6a892fc2fd116202912/tests/results/qwen35-ocr/ovisocr2-position-report-redaction-failure.json)
  remains immutable. The correction verifies raw JSON identity and permits only
  the declared comparison-copy path redaction. No budget/default change follows.
- SciFact full40375626336 at`e35cd1a0` remains pending after the reviewed
  preparation above. Preserve source/freeze/receipt identities through the
  original-first barrier, native shards and aggregate; v1 remains rejected.
- Initial packaged consumer [40354251257](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40354251257)
  at`49161f608af811154bfeb816ac38caea34224cae`, producer
  `40a82158146faf0cd44de2a4ee7056e7b0c6a58c`, is **negative**.
  [Windows](https://github.com/CrispStrobe/CrispEmbed/blob/0b0fded32b1dcbd75abd1451d63b08123520be9b/tests/results/packaging/successor-windows-reader-initial.json)
  stopped on a UTF8 header decoded with the Windows locale; the source-only
  repair reads UTF8 explicitly and uses MSVC`/utf-8`.
  [Apple](https://github.com/CrispStrobe/CrispEmbed/blob/0b0fded32b1dcbd75abd1451d63b08123520be9b/tests/results/packaging/successor-apple-initial.json)
  stopped on PNG identity before library/model initialization or inference.
  [Browser](https://github.com/CrispStrobe/CrispEmbed/blob/0b0fded32b1dcbd75abd1451d63b08123520be9b/tests/results/packaging/successor-wasm-initial.json)
  executed but fails unchanged parity: max0.00837269/cosine0.99864984.
  The [completed source trace](../tests/results/packaging/successor-wasm-source-trace.json)
  preserves all eight original output anchors, exact embedding norm and first
  captured attention0 divergence. Same-input Q8 rounding differs; full-network
  causality and correction remain under actual A/B, without budget widening.
- Initial Linux image proof40376735641 failed member coverage before comparing
  PNGs: the pinned renderer also emits a216-byte NOTICE. Corrected
  [40386968045](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40386968045)
  at`f284b1f67c1ae34082afb81a54301c6ab392c02a` preserves that notice and
  Python3.11.17 renderer ABI. The [reviewed input proof](../tests/results/packaging/posformer-corpus-proof.json)
  now passes all50 original encoded PNG hashes/manifest/dimensions/notice.
  [Mac-only40399358753](../tests/results/packaging/successor-mac-only.json)
  at7d561149 is complete: actual artifact/RGB checks and released17.12/default/1
  all50 IDs/text/EOS/confidences exact. All200 logs and legacy0 outputs verify;
  the7/50 recognition score is unchanged. Do not repeat this old40 diagnostic.
  Final integrated runtime still requires fresh archives and full Mac consumers.
  A Darwin RSS reporting-unit bug is repaired in the probe with raw units retained;
  old producer JSON is preserved and no speed/memory improvement is claimed.
- Conditional WASM rounding
  [40391544739](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40391544739)
  at`580e3ae3be3671ddce5e945b0725d0583ec34110` passes actual operators but its
  [complete model A/B](../tests/results/packaging/wasm-rounding-ab-v1.json)
  rejects8/10 final cases at unchanged0.002/0.99999. Legacy stages/finals,
  observers and interleaved contexts preserve anchors. Attention0 improves to
  max1.19e-7, layers0–2 below9.54e-7, then layer3 reaches0.00291893 and encoder_out
  reaches0.02850568. Retain raw artifact12692387342 remotely; trace the first
  layer3 operator with actual retained inputs and weights before changing scale,
  precision or defaults. Keep both converters and the per-backend gate off.
  Initial common-control failure40385214740 and queued cancellations stay retained.
- Review-only integration branch`integration/bounded-closure-20261026` combines
  the frozen lane sources. Producer branches stay unchanged, and historical
  whole-source guards intentionally reject changed runtime trees. Final integrated
  source has a separately reviewed [final-integrated-v1 validator](ovisocr2-final-integrated-v1.md)
  at5a843b06, with13 small controls and retained real-report reanalysis passing.
  Its exact f3f1b9e7/a06 source closure keeps both defaults off; actual reviewed
  Ovis/WASM completion and artifact/report pins are still pending and block model
  access. Any changed source/default requires an explicit new closure. Fresh
  seven native/two WASM producers and all actual consumers remain required;
  initial producer success is not that proof.
  The [aggregation repair](../tests/results/packaging/successor-desktop-vector-review-repair.json)
  now independently compares all four desktop vectors with unchanged gates.
  Its14 controls and retained Linux ARM/x86 cross-check pass; actual final
  four-platform aggregation remains required.

Fetch exact feature commits and source guards rather than reconstructing old
commands. This handoff is preparatory; it does not close the loop, qualify a
release/model portfolio or authorize a tag, model publication or app-pin update.
The app remains immutable0.17.12, and issue71's product scope remains pending.

For SciFact, the registered metadata phase`ultrabert-scifact-prepare` runs only
preparation. After independent review,`ultrabert-scifact-panel` forwards
`native_run_id` as preparation run and`native_artifact_name` as its receipt SHA.
Do not dispatch the full panel without the actual dataset/length/timing receipt.
For assets, use both completed producer IDs on the same candidate source;
`successor-consumer` forwards`native_run_id` and`original_run` to native/WASM
producer inputs, plus`candidate_run_id` as the reviewed PNG proof's`corpus_run`.
Registered`successor-corpus` calls the Linux image-only proof workflow. No
latest-run lookup, source substitution, tag or app-pin change.

Preserve every initial cancellation, HTTP service error and negative receipt.
Queued jobs are not evidence. Builds/inference/corpus/framework work stay hosted;
only small reports are needed for independent review. GitHub push/dispatch
HTTP500 errors were observed during SciFact registration; retry exact commits,
check remote refs and actual service run identities, and avoid duplicate panels.

## Requested permissive models and current execution — 27 October

Read [PLAN's executable continuation](../PLAN.md#executable-audit-continuation--27-october-2026)
for current ownership and actual sources. The full result history, initial
failures and strict limits are in HISTORY/PERFORMANCE. Keep each frozen
producer unchanged while its outputs are reviewed; no new gold or budget waiver.

- **Josev:** original251 arrays/receipt51a2e16b remain frozen. Reviewed
  [CPU/CUDA head](../tests/results/josev2b/head-cpu-cuda-review.json) passes246
  stages/eight typed responses from original hidden/lexical vectors. Reviewed
  [backbone40438416809](../tests/results/josev2b/backbone-f32-review.json)
  atab998277 passes104 stages and exact320-tensor F32 conversion. Reviewed
  [frontend/serializer](../tests/results/josev2b/text-components-review.json)
  pass18 input cases/17 output cases/66 rounding controls. Reviewed full
  [raw-request composition40449265616](../tests/results/josev2b/composed-text-review.json)
  ated23f1ae passes227 stages and four complete typed responses without reference
  vector injection. Twenty-four unmapped records and all initial failures remain.
  Next: reviewed-receipt streaming442-tensor packer, actual0f0b1e59 packed-owner
  original comparisons, then actual new SystemOne C/Python/CLI/HTTP/Rust/Dart
  consumers. Model-free packed build40451936611 passes; public source73ddb5ee
  root build40455424346 is queued. Shared Qwen contraction flags require final
  same-source Ovis qualification. No task-quality/registry/publication claim yet.
- **MoEdern:** [native-v2 actual40441341206](../tests/results/moedern-colbert/native-v2-review.json)
  atcec6b7f0 is independently reviewed: all10 cases/177 checks/three old-primary
  MaxSim pairs pass. Preserve112 mapped versus138 unmapped primary arrays,
  separate21 supplemental leaves and rejected156 historical byte changes.
  Exact frontend3da7cf8e/40451408614 passes34 token/mask streams and1040
  normalization checks. Retained Rust normalized Q/D matcher history corrects
  the initial32/34 overlap failure; original gold is unchanged. Reviewed [raw-text model composition](../tests/results/moedern-colbert/text-composed-review.json)
  1a053116/40455093591 passes ten raw inputs/twenty original arrays/three scores,
  actual Ref and ordinary/test/repeat/recovery/ownership controls. Next: integrate
  self-contained tokenizer metadata and explicit public query/document roles;
  27M/115M require separately frozen originals and115M dilated-conv implementation.
- **UltraBERT:** reviewed [Unicode A/B40434717493](../tests/results/ultrabert/unicode-pretoken-review-v1.json)
  at01878e80 passes all5,483 original ID/mask/full-length/hash rows and14 authored
  cases; unset/empty/0 retain historical24/25 mismatches. Next native-v3 uses
  explicit assembled source02402a0d preserving integration truncation; review
  its source contract. Initial40444873884 failed before native inference on
  dynamic dependency resolution. Corrected d993038e/40452077037 performs actual
  fresh-process CDLL/export/hash smoke before eight native shards; every actual
  CAPI ID preflight precedes accepted embeddings; all-attended masks are source-derived, not observed getter values.
  Reuse frozen originals, unchanged numerical/ranking gates and strict debt;
  no original forward repeat or default promotion.
- **Ovis/WASM:** [all8 replay outcomes](../tests/results/qwen35-ocr/ovisocr2-four-grid-interpolation.json)
  and [layer3 attribution](../tests/results/packaging/wasm-layer3-attribution-v1.json)
  are reviewed. Strict exceedances and full-model WASM negatives remain. Both
  global defaults stay off. Final-v1 deliberately rejects the added Josev fixture;
  declare a new explicit source closure after final code decisions, preserve all
  historical bytes, then run final frozen14/first-F16 eleven cases and actual
  native/WASM archives/consumers before main/release closure.

The [M1 build-only handoff](handover-m1-moedern-build.md) remains optional,
weight-free evidence. Builds, corpus/tokenizer/model/browser batches stay on
hosted resources. Fetch only small reports locally, retain all large artifacts
remotely, and keep machine/access information outside public Git. No new model
alias, runtime tag or app0.17.12 pin change follows from these experiments.


## PCS-only execution handoff — 18 November 2026

**Resolved 20 November 2026:** root cause in [pcs-quality-root-cause.md](pcs-quality-root-cause.md)
(4-bit artifact precision; q8_0 strict gate, recorded q4_k-imatrix loss). The text below is historical.

[The independent stored-weight replay](../tests/results/pcs/original-graph-stored-weight-blocker-20261118.json)
confirms a model/artifact-quality blocker: all214 immutable tensors replayed in
the original ONNX graph and collector still produce66/67 casing and5/6 decoded.
Original/diagnostic OFF/ON native neutrality is proven; native IDs/chunks and
conditioning align. The original uncompressed source matches the reference;
F32 materialization of the stored matrices is a retained rejected alternative.
Production PCS and acceptance bytes remain unchanged, main failure remains open.

The next dependency is an authorized artifact-owner repair, outside the dedicated
PCS lane's exclusion of model/quantization work. Preserve original44272906599,
actual AVX2 negative44273793050, rejected matrix control44274761438, initial
singleton-axis failure44276100741, and corrected negative replay44276378964.
Do not rebuild or replay those unchanged sources for a checkpoint. Public PLAN
and the [source/actual audit](pcs-casing-source-audit.md) give exact margins,
identities and gates. No source-only workaround, waiver or main closure is valid.


## PCS final checkpoint

Use [PCS final handoff](pcs-final-handoff.md) before any resumed PCS work.
Canonical `135665fc5`/301-file evidence remains unchanged. Separate operator
observer986037/44347337837 is qualified for the frozen CPU/AVX2 request; later
0b54ef8ba is a scoped QK contribution, while decoded `oK`, ten QK negatives and
unqualified full gates remain. Missing casing fc1/fc2 weight payloads block the
newer held-fixed panel. Exact casing-causing tensor/conversion remain unknown.
No new runs/builds/sweeps start from this final checkpoint; no repair, fullstop
or main-green closure is claimed. The final handoff separates scopes and exact
remaining steps without private machine/access details.
