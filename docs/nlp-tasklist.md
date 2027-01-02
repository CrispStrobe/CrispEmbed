# Five-language document pipeline

## Sentence taggers

- [x] Enable the shared pipeline by default on desktop and verify the build and runtime opt-outs. Keep model installation explicit in the reader and editor.
- [x] Train five compact POS models and three clitic splitters on permitted material. Keep the converted upstream weights for local comparisons.
- [x] Check the native graph on the hosted worker, compare four precisions per language and family, and [evaluate the Q8 files](validation/nlp/v3/README.md) with both supplied boundaries and raw-text tokenization.
- [x] Compare continuation training in five languages, expanded Greek and unvocalized Arabic against the [same Q8 baselines](validation/nlp/refinement/README.md).
- [x] Add separate Greek and Hebrew downloads and desktop selection with `CRISPNLP_REFINED=1` in CrispFolio and CrispOffice.
- [x] Verify [all nine downloads](validation/nlp/refinement/registry-passed.txt) against standalone inference, the full CLI, offline replay and local HTTP on hosted Linux. The [desktop replay](../tools/nlp/check_apps.py) matched 37 tokens in both configurations. The focused Flutter suites passed two reader and five editor tests with the opt-in setting.
- [x] [Compare distillation](validation/nlp/distilled/README.md) on all five languages and repeat PADT after removing shared five-word phrases. Keep expanded Greek.
- [x] Verify [14 registry IDs](validation/nlp/distilled/registry-passed.txt) on hosted Linux, including online and offline CLI replay and local HTTP. The compiled Folio and Office adapters matched all 37 sample tokens for the original, refined and distilled settings. Both desktop widget suites passed with the new setting.
- [x] [Compare continued Arabic and Persian training](validation/nlp/followup/README.md) to the distilled Q8 files, run an Arabic hard-label control and repeat the phrase overlap check. Select continued Arabic and retain distilled Persian.
- [x] Verify [all 15 downloads](validation/nlp/followup/registry-passed.txt) on hosted Linux with activation flags unset. The compiled Folio and Office adapters reproduced all 37 native sample tokens with default settings and with each of `0`, `1` and `2`. Both desktop widget suites passed. Both CLIs respected the runtime opt-out.
- [x] [Audit label confusions and test adjacent-word prediction](validation/nlp/context/README.md) in all five languages. Retain the five deployed taggers.
- [x] Publish [Crisp Tashkeel](validation/nlp/vowels/README.md) as an optional GGUF with separate ending and whole-word results.
- [x] [Compare complete dependency trees and calibrate Hebrew entity detection](validation/nlp/trees/README.md) with five integrated Q8 replays.
- [x] [Compare new Arabic segmentation and Persian POS updates](validation/nlp/replay/README.md) against the shipping GGUF files. Count corrected and newly introduced errors.
- [x] Screen [Project Ben-Yehuda books](validation/nlp/hebrew-classics.md) against reserved Hebrew material. Compare two training samples with a control across three seeds.
- [x] [Compare Greek corpora at equal update counts and check eight additional test sets](validation/nlp/transfer/README.md) across all five languages. Verify original byte offsets on literal component splits.
- [x] [Compare four openMGH editions](validation/nlp/latin-editions/README.md) with an equal-update control and a capitalization rule over three seeds. Publish the optional Latin GGUF and repeat supplied-token and raw-text checks.
- [x] [Compare modern Arabic sampling and entity supervision](validation/nlp/arabic-registers/README.md), calibrate the released Arabic entity scores and verify native rollback and browser parity.
- [x] [Compare Greek POS loss functions](validation/nlp/greek-loss/README.md) with held-out Perseus and screened PROIEL, and publish the optional Q8 model.
- [x] [Compare Arabic POS distillation across clitic splits](validation/nlp/arabic-split-distillation/README.md) against a matched hard-label control and the release.
- [x] [Compare Persian name supervision](validation/nlp/persian-names/README.md) across two annotation conventions and prepare an independent review panel.
- [x] [Compare Biblical Hebrew supervision](validation/nlp/hebrew-biblical/README.md) over two seeds with the independent book split and modern controls.
- [x] Offer Biblical Hebrew in the [CrispFolio](https://github.com/CrispStrobe/CrispFolio/releases/tag/nlp-linux-preview-3) and [CrispOffice](https://github.com/CrispStrobe/CrispOffice/releases/tag/nlp-linux-preview-3) Linux previews. Check the pickers, live model installation, and 46 tokens against native inference across both CLIs, including nine pointed Biblical Hebrew tokens.
- [x] [Compare adjacent-tag decoding](validation/nlp/sequence-pos/README.md) on Arabic and Greek with two cross-checks each.
- [x] [Adapt the Arabic classifier with Tafsir Center annotations](validation/nlp/arabic-tafsir/README.md) on two seeds and verify the Q8 exports against native inference.
- [x] [Compare classifier, character and contextual adaptation](validation/nlp/tafsir-encoder/README.md), repeat the encoder gain with a second seed, and verify the mixed exports on the native precision panel.
- [x] [Expand Qurʾanic Arabic supervision with explicit grammar labels](validation/nlp/tafsir-grammar/README.md) and compare two seeded fits on reserved surahs and modern treebanks, with Q8 and mixed-precision checks.
- [x] [Test training targets shared across Qurʾanic spelling views](validation/nlp/tafsir-retention/README.md) on two matched continuations, evaluate unseen words and independent passages, and audit character and classifier precision.
- [x] [Test replay of infrequent, difficult unpointed nominal and finite-verb forms](validation/nlp/tafsir-rare-forms/README.md) across two matched trials and screen three CrispFolio classical editions for a larger annotation pool.
- [x] [Test automatic labels from two CrispFolio classical works](validation/nlp/tafsir-classical-replay/README.md) with two matched Tafsir continuations, source overlap exclusions and native GGUF checks.
- [x] [Freeze and validate the Cheikho POS packet](validation/nlp/cheikho-pos-review/README.md), score the blinded pilot and reserve the remaining passages for human review.
- [x] [Trace the native Arabic clitic representatives](validation/nlp/cheikho-clitic-projection/README.md) and test lexical-base projection on the pilot, PADT, PUD and independent Al-Ansari passages.
- [x] [Fit and compare Arabic POS selectors](validation/nlp/arabic-pos-evidence/README.md) with native logit and component evidence. Measure the candidate ceiling on PADT and PUD.
- [x] [Train Arabic proper-name candidates](validation/nlp/arabic-name-candidates/README.md) on permissive entity labels and measure candidate recall and override accuracy on independent POS panels.
- [x] [Fit Arabic entity catalog priors](validation/nlp/arabic-catalog-pos/README.md) from CC BY 4.0 and CC0 name data and verify the candidate ceiling and the guarded native selector independently.
- [x] [Benchmark literal Arabic clitic spans on NoorGhateh](validation/nlp/arabic-noorghateh/README.md) with the two published GGUFs and the public classical jurisprudence sample.
- [x] [Cross-check modern clitic spans on QCRI WikiNews](validation/nlp/arabic-wikinews/README.md) with lookup-free native inference and evaluation-only annotations.
- [x] [Calibrate literal Arabic component selection](validation/nlp/arabic-literal-selection/README.md) on permitted replay and verify both treebanks, WikiNews and NoorGhateh with explicit article conventions.
- [x] [Distill Arabic literal split consensus into one GGUF](validation/nlp/arabic-single-pass/README.md) with a matched control, native Q8 verification and independent POS, clitic and timing checks.
- [x] [Fit Arabic POS on native distilled-splitter activations](validation/nlp/arabic-native-pos/README.md) and compare matched F32, F16 and Q8 exports. The fit recovers PADT tags and loses PUD tags.
- [x] [Verify one Arabic POS selector on both PADT and PUD](validation/nlp/arabic-dual-pos/README.md) against the released Q8 and reproduced earlier chooser.
- [x] [Fit Arabic decimal and closed-class repairs](validation/nlp/arabic-lexical-pos/README.md) and [compare neighboring-word evidence](validation/nlp/arabic-context-prior/README.md) against the same selector.
- [x] [Check guarded Arabic proper-name repairs](validation/nlp/arabic-name-repair/README.md) and [manually tagged dialect word evidence](validation/nlp/arabic-dialect-prior/README.md) for cross-register POS gains.
- [x] [Align expert MAQAM POS labels and fit a native selector](validation/nlp/arabic-maqam-pos/README.md) with reserved surahs and separate modern and literary transfer checks.
- [x] [Train matched noun–verb heads and test ChainBank](validation/nlp/arabic-contrast-pos/README.md) with native F16 and Q8_0 scores and independent transfer checks.
- [x] [Compare model-assisted natural noun–verb contexts and generated inflections](validation/nlp/arabic-natural-pos/README.md). [Fit punctuation, symbol and compound-number signatures](validation/nlp/arabic-shape-pos/README.md) on the permitted replay.
- [x] [Check exact grammatical cues](validation/nlp/arabic-grammar-pos/README.md) with conditional support for the competing tags and a lexical guard on unknown words.
- [x] [Recalibrate the archived local neural ranker](validation/nlp/arabic-local-compose/README.md) over the stronger selector and verify both held-out treebanks.
- [x] [Expose and verify literal Arabic component POS](validation/nlp/arabic-joint-review/README.md) through the native helper, reader and editor CLIs and GUIs, and the browser. Compare matched split and POS fits and prepare an author-separated modern review packet.
- [x] [Round-trip blind Tatoeba review](validation/nlp/arabic-tatoeba-review/README.md#independent-review-in-crispfolio) so CrispFolio editor and CLI annotations map back to the credited source byte ranges.
- [x] [Round-trip the Arabic news review](validation/nlp/arabic-joint-review/README.md#written-pos-review-in-crispfolio) in separate contributor partitions with exact written-token and clitic byte ranges.
- [x] [Test Arabic name transfer from MASSIVE](validation/nlp/arabic-massive-names/README.md) with a resampled IAHLT control. The candidate pool improves and the written override abstains.
- [x] [Compare Arabic adjacent-name guards](validation/nlp/arabic-name-phrase-guard/README.md) and prepare a contributor- and name-separated follow-up news packet for blind review.
- [x] [Fit the Arabic PROPN row on matched native name contexts](validation/nlp/arabic-native-name-head/README.md). Verify frozen clitics, F32, F16 and Q8 calibration, and independent written POS.
- [x] [Verify native paired Arabic POS and clitic traces](validation/nlp/arabic-paired-pos/README.md). Preserve released written tags with stronger clitic F1 on both treebanks and measure exact routing parity and CPU timing. The calibrated written rule fails the joint gate.
- [x] [Calibrate Arabic clitic routing at fixed written POS](validation/nlp/arabic-span-budget/README.md). Verify both treebanks and count the tag and boundary errors that remain on PUD.
- [x] [Measure Arabic splitter rule coverage](validation/nlp/arabic-split-reach/README.md). Compare compatible native decoding and extra patterns mined from permitted training replay on both treebanks.
- [x] [Train matched Arabic splitter objectives](validation/nlp/arabic-compatible-training/README.md). Check two seeds, mixed Q8 parity and a fixed written-tag composition on both treebanks. The raw training arms miss the joint quality gate.
- [ ] Obtain human source review and adjudication for the Arabic news partitions before fitting a new POS or clitic selector.
- [x] [Compare high-precision chooser agreement](validation/nlp/arabic-precision-compose/README.md) after the earlier lexical and decimal repairs.
- [x] Offer the contextual encoder in the [CrispFolio](https://github.com/CrispStrobe/CrispFolio/releases/tag/nlp-linux-preview-5) and [CrispOffice](https://github.com/CrispStrobe/CrispOffice/releases/tag/nlp-linux-preview-5) Linux previews. Verify each picker, packaged startup and live-model CLI output against native inference.
- [x] Add Qurʾanic Arabic to the [CrispFolio](https://github.com/CrispStrobe/CrispFolio/releases/tag/nlp-linux-preview-4) and [CrispOffice](https://github.com/CrispStrobe/CrispOffice/releases/tag/nlp-linux-preview-4) Linux previews. Both desktop suites passed. Both packaged CLIs matched native on 56 tokens across the default and optional models, with live installation of the pinned Tafsir export.
- [x] [Measure native Arabic morphological candidates](validation/nlp/arabic-morph-pos/README.md) as fixed POS constraints on the evaluation-only PADT and PUD panels.
- [x] [Compare broader Biblical Hebrew supervision](validation/nlp/hebrew-broader-books/README.md) with a matched Genesis control on two seeds, reserve Esther, and verify Q8 exports against native inference.
- [x] [Verify cantillation and UTF-8 offsets](validation/nlp/hebrew-library/README.md#cantillated-text) for the 31-book model, compare native and browser output and package the helper for [CrispFolio](https://github.com/CrispStrobe/CrispFolio/releases/tag/nlp-linux-preview-7) and [CrispOffice](https://github.com/CrispStrobe/CrispOffice/releases/tag/nlp-linux-preview-7).
- [x] [Train both Hebrew spelling views on 31 books](validation/nlp/hebrew-library/README.md), compare five reserved books and measure native precision drift on Ruth.
- [x] [Compare rare-word training and a Biblical Hebrew name dictionary](validation/nlp/hebrew-names/README.md) with the 31-book model, including two newly evaluated books.
- [x] [Expand Biblical Hebrew POS supervision](validation/nlp/hebrew-expanded/README.md) with particles, participles and other projected classes. Compare both label sets and match Python and Q8 outputs.
- [x] [Train Biblical Hebrew component POS](validation/nlp/hebrew-clitics/README.md) with a new literal splitter. Compare the component loss against a matched word-only fit and verify Q8 and cantillated byte offsets.
- [x] [Compare spelling and context reranking](validation/nlp/hebrew-government/README.md#reranking-the-top-three-pos-tags) with the fixed government Q8 model on 107 newly reserved Hebrew documents, plus Knesset and historical cross-checks.
- [x] [Compare contextual Hebrew POS continuation](validation/nlp/hebrew-government/README.md#contextual-encoder-continuation) with a matched classifier fit in native F32 and Q8.
- [x] [Compare mixed-source Hebrew reranking](validation/nlp/hebrew-government/README.md#mixed-source-reranking) on independent research abstracts and transfer controls.
- [x] [Compare a nonlinear Hebrew POS residual](validation/nlp/hebrew-government/README.md#nonlinear-residual-reranking) on Knesset websites, research abstracts and transfer controls.
- [x] [Compare sentence-level Hebrew POS decoding](validation/nlp/hebrew-government/README.md#sentence-level-pos-decoding) and add a separate 72-document website audit.
- [x] [Compare focused noun, adjective and verb corrections](validation/nlp/hebrew-government/README.md#focused-token-context) with an evaluation-only IAHLT Wiki panel.
- [x] [Compare Hebrew proper-name evidence](validation/nlp/hebrew-government/README.md#proper-name-evidence) on separate IAHLT Wiki articles and the existing transfer panels.
- [x] [Compare Hebrew POS with auxiliary entity types](validation/nlp/hebrew-government/README.md#entity-supervised-pos) and evaluate the current ranker on 16 separate Wiki articles.
- [x] [Compare an Arabic splitter chooser](validation/nlp/arabic-split-choice/README.md) with two individual splitters and the released Q8. Verify raw spans and precision, and identify additional [CrispFolio sources](validation/nlp/arabic-split-choice/crispfolio-sources.md) for a wider training sample.
- [x] [Compare confidence and morphology reranking](validation/nlp/arabic-morph-rerank/README.md) with the released Arabic Q8 and add an independent audit of modern, hadith and jurisprudence passages.
- [x] [Compare linear, local and contextual ranking](validation/nlp/arabic-context-rank/README.md) with a larger permitted Arabic training sample and the independent passage audit.
- [x] [Sweep GGUF precision across Arabic POS tensor groups](validation/nlp/arabic-pos-precision/README.md) and evaluate the fixed chooser at each selected precision.
- [ ] Reach 95% POS for each independently trained model. Latin clears the current ITTB comparison. Arabic, Ancient Greek, Hebrew and Persian remain below the threshold.
- [ ] Improve the same Arabic POS selector on both evaluation-only treebanks. The current research scores need 13 additional correct PADT tags and 3,262 PUD tags to reach 95%. Acquire reviewed POS supervision from separately licensed modern documents, with explicit name and unknown-word decisions. [Arabic source priorities](nlp-source-priorities.md)
- [x] Publish six experimental GGUF files with hashes, attribution and [download checks](../tools/nlp/check_release.py).
- [ ] Obtain independent, adjudicated historical genre tests and validate packaged applications before a stable release.

## Previous v2 models

The scope is three independent contextual models per language and four GGUF storage formats per model. The pipeline predicts coarse POS, dependencies and token entities. [Usage examples](multilingual-corpora.md) cover the standalone CLI, CrispEmbed, the server and bindings. The [training recipe](../tools/nlp/README.md) includes source pins, split rules and teacher details.

## Delivery checklist

- [x] Record source revisions, credits, licenses and allowed uses. Keep noncommercial and share-alike treebank files out of training. Train the four new languages on public-domain, CC0 or attribution-only material.
- [x] Train small, medium and large widths of 32, 96 and 192. Select epochs and learning rates using development loss. Keep Arabic's [original training receipts](validation/crisparabic/v2).
- [x] Compare hidden vectors, arcs and all three label projections with PyTorch using the ggml diff harness. Sweep eight F16 retention choices for each quantization. Compare decoded trees as well as tensor errors.
- [x] Exercise all 60 GGUFs with the C++ tokenizer, decoder and a deliberate language mismatch. Verify byte ranges, two-sentence boundaries, entity offsets, one root per sentence and acyclic heads. Run masked-loss, disabled-entity and 512-token boundary tests.
- [x] Score every file on the appropriate human-annotated test split. Separate the [Greek](validation/nlp/grc/held.json), [Latin](validation/nlp/la/held.json) and [Persian](validation/nlp/fa/held.json) in-domain checks from gold treebank results.
- [x] Exercise Python, Rust and Dart against the shared C interface for every file. Compare Python JSON to the native CLI. Check root counts in Rust and Dart.
- [x] Compare the main CLI and HTTP responses against standalone inference for every file and exercise the legacy Arabic entry points. All 12 Arabic aliases also passed fresh download and offline cache tests.
- [x] Prepare the [manual CI workflow](../.github/workflows/nlp-contract.yml). Validation ran on Colab. No GitHub Actions job was requested.

See the [60-file results](validation/nlp/README.md) and [SHA-256 inventory](validation/nlp/complete.json).

## Corpus integration

CrispFolio integration head `2fc0d04` includes the IAHLT import, 13 pinned pointed Hebrew editions, Arabic reading changes and Latin manuscript navigation. The source catalogue contains material outside the training allowlist. On the remote worker 297 core, 269 import, 272 tools and 29 targeted Python tests passed. These checks cover packages and import logic. Flutter UI and live facsimile navigation were outside the run.

## Model locations

| Language | Folder | Training coverage | External test |
|---|---|---|---|
| Arabic | `models/arabic` | [Qurʾanic POS, hadith, logic, theology, dialogue and entities](arabic-training.md) | PADT |
| Ancient Greek | `models/nlp` | [Plato, Aristotle, SBLGNT](validation/nlp/grc/grc.raw.receipt.json) | Perseus |
| Hebrew | `models/nlp` | [IAHLT parliamentary speech](validation/nlp/he/he-train.jsonl.receipt.json) | IAHLT Knesset |
| Persian | `models/nlp` | [Tatoeba and pesOPV](validation/nlp/fa/fa.sources.json) | PerDT |
| Latin | `models/nlp` | [Classical, poetic, philosophical, patristic and medieval texts](validation/nlp/la/la.raw.receipt.json) | ITTB |

Use `<language>_v2_<sm|md|lg>-<f32|f16|q8_0|q4_0>.gguf`. The [Arabic repository](https://huggingface.co/cstr/CrispArabic-GGUF/tree/1d345ce2ce33caa2e0407d26381e6e536f4e35df) supplies the twelve Arabic files. Re-downloading them and comparing SHA-256 confirmed their identity. The other 48 files are local artifacts, excluded from Git. A fresh checkout needs those files or a training run. Keep the credits with any future distribution.

## Reading the results

The following scores use medium Q8_0 to give one consistent comparison. UAS counts correct governors. LAS also requires the correct coarse relation. Punctuation is included and masked labels are skipped. The evaluator takes the treebank's surface token boundaries, so these numbers do not measure end-to-end segmentation. They are percentages.

| Test set | Sentences | POS | UAS | LAS |
|---|---:|---:|---:|---:|
| Arabic PADT | 680 | 67.47 | 39.46 | 27.70 |
| Greek Perseus | 1,306 | 83.12 | 49.58 | 40.96 |
| Hebrew Knesset | 131 | 87.42 | 59.85 | 50.54 |
| Persian PerDT | 1,455 | 91.13 | 60.20 | 53.30 |
| Latin ITTB | 2,101 | 92.55 | 52.82 | 46.31 |

The official Hebrew splits [repeat two short test sentences](validation/nlp/he/he.overlap.json) in the training and development material. [Removing both](validation/nlp/he/unseen.json) gives 87.39% POS, 59.74% UAS and 50.46% LAS. Token entity F1 is 46.55% in both cases. A second run reproduced all twelve Hebrew files byte for byte. No exact normalized train or development sentence appeared in the Greek, Persian or Latin external tests. This check does not cover paraphrases or the Arabic training corpus.

### Precision choice

Start with Q8_0. Across the per-language precision panels, F32, F16 and Q8_0 each reproduced all 1,953 PyTorch token decisions across the three widths. Q4_0 changed 37. The medium Q8_0 models keep the arc projection in F16 for Arabic and Greek and the label projection in F16 for Persian. Hebrew and Latin medium Q8_0 needed no projection overrides on those panels. The full UD runs compared 100,777 tokens at each of three widths against native F32. Of 302,331 token comparisons per precision, F16 changed 96 (0.032%), Q8_0 changed 2,709 (0.896%) and Q4_0 changed 24,978 (8.262%). A changed token differs in one or more of POS, relation, head or entity. This measures numerical sensitivity. A changed prediction may be correct or incorrect.

### Limits

The 16 POS tags, 12 relations and three positive entity types cover only a subset of full linguistic annotation. Greek and Latin entity labels come from small name lists. Treat their in-domain entity scores as weak-label agreement. Persian supervision comes from a teacher. Hebrew coverage is modern parliamentary speech. No accuracy claim extends to Biblical or Rabbinic Hebrew. Arabic attachment scores on news are low. Grammar, morphology and multiword entities still need human review before editorial use. Standalone lemmatization and coreference remain open. See the [separate Arabic vowel model](validation/nlp/vowels/README.md).
