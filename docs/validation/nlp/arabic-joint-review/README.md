# Arabic written tokens, clitic spans, and joint POS training

## Runtime contract

The document JSON reports written tokens in `tokens`. Each token's `start` and `end` are UTF-8 byte offsets in the original document. An Arabic v3 tagger attaches `segment_pos` to the corresponding `segments` on tokens with an exact literal split. Concatenating those pieces reproduces the written token byte for byte. Compute component byte ranges from the parent start and the UTF-8 lengths of the pieces. For nonliteral rewrites use the original written range. CrispOffice converts written ranges to UTF-16 for editor positions.

The shared fixture includes a supplementary character, Arabic punctuation and clitics. It compares the written token list with the native component-span evaluator's offsets and tags. CrispFolio and CrispOffice run the same input through their normal command-line adapters. The browser smoke compares exported JSON with the native C++ helper.

On Colab Linux the native evaluator agreed with the public JSON on nine written tokens and twelve component spans. The CrispFolio and CrispOffice preview 11 CLIs and a source-built WebAssembly playground matched that JSON. The fixture also passed through both actual Flutter widget paths using native output. The focused Reader and benchmark suites passed 24 tests, and the Studio suite passed 14. Three native tests passed. [Runtime verification details](runtime-checks.json)

```sh
python tools/nlp/arabic_output_contract.py build/crisp-ar build/eval-crisp-ar baseline/ar.gguf
python tools/nlp/check_apps.py build/crisp-ar models /path/to/folio /path/to/crispoffice --arabic-contract
python examples/wasm-nlp/smoke.py http://127.0.0.1:8100/ build-wasm-nlp/site build/crisp-ar --arabic-contract
```

The `models` directory for the CLI check contains the pinned released model as `ar_v3_continued-q8_0.gguf`. Build the browser runtime from the same source revision as the native helper. [Browser build instructions](../../../../examples/wasm-nlp/README.md#build-from-source)

## Independent modern review

The Arabic Parallel Global Voices release supplies source URLs, editions and bylines. The sampler uses one untyped prose paragraph per source document at most, skips typed quotations, captions, embedded posts and passages with quote markup, and keeps one original sentence with exact token offsets. It assigns contributors to partitions before selecting passages and leaves at most two passages per author. It searches normalized whole sentences and five-word sequences against every replay fold and the pinned PADT and PUD texts, including each benchmark's original written surfaces when available. It keeps both treebanks evaluation-only. [Arabic archive and corpus description](https://nlp.ilsp.gr/pgv/) · [Global Voices attribution terms](https://globalvoices.org/about/global-voices-attribution-policy/)

The export guides source and language review. Confirm the original byline, Arabic translator credit where supplied, and reuse terms for each selected passage. Exclude imported text and unmarked quotations. Keep the original URL and both attribution notices. Agree on a written POS convention and annotate exact clitic boundaries, component POS and representative choice. Use X for a positive reference decision and `null` for a missing label. Keep reviewers and adjudication independent of native predictions.

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/arabic_press_review.py sample ara.zip ar.soft.jsonl data arabic-press-review.json
python tools/nlp/arabic_press_review.py check-review arabic-press-review.json labels.json
```

A review identifies the exact packet with `packet_sha256`. Under `passages`, key each entry by passage ID. After source review set `source_reviewed` to true and use zero-based written-token indexes in `tokens`. Each annotated token has `pos` and `components`, either of which may be null. A component list contains `form`, `start`, `end` and `pos`, using UTF-8 offsets in the original sentence. `representative` indexes that list. A reviewed unsplit word has one component. The checker rejects changed text and incomplete or overlapping components.

The final packet contains 128 passages and 2,503 written tokens from 95 normalized bylines. It holds 80 training, 24 development and 24 test passages. The splitter folds clear middle-initial variations in bylines before assigning partitions. The first assistant review marks 54 written POS labels and 28 literal splits on 13 passages, covering names and foreign glosses. The provisional checker passed. The standard checker requires independent source review, and these labels remain outside training. [Packet inventory](press-inventory.json) · [Draft annotations](provisional-labels.json)

### Written POS review in CrispFolio

Use a CrispFolio build with `correct-token`. Export a separate blank CoNLL-U pack for each reviewer and partition. Each pack has a token index with the written token ID, pack token number, original UTF-8 byte range, source and attribution. Keep the original packet with the review. The development and test packs can go directly to their reviewers.

```sh
python tools/nlp/arabic_press_conllu.py export arabic-press-review.json review-a/train --split train
folio import review-a/train/review.conllu --id=ar.press.train.a --title="Arabic news POS review" --language=ar --licence=CC-BY-4.0 --attribution="Global Voices contributors"
folio correct-token ar.press.train.a --token=N --pos=PROPN
folio export ar.press.train.a --format=conllu --out=review-a/train/returned.conllu
```

In Reader, open **Word details** and use **Edit UD treebank** to set written UPOS. Use a pack token number from `tokens.tsv` for the CLI. Keep an unresolved label blank and use X for a confirmed X decision. For literal components, edit `review.json` using the zero-based written index. Each entry supplies `components` with `form`, `start`, `end` and `pos`, and `representative` with the zero-based component index. Keep the written tag in CoNLL-U. An explicit one-piece annotation records a reviewed unsplit word. Keep the definite article with its host under the UD-style review convention.

Set `reviewer` in the sidecar and confirm the source URL, original byline, translator credit and reuse terms before setting `source_reviewed` for each included passage. The collection step checks the packet hash, partition, written tokens and literal clitic coverage. Add `--provisional` when testing a draft. That mode clears all source-review flags. Use `compare` with a separate review to list conflicts and labels supplied by only one reviewer. Resolve those entries in the review files and collect the adjudicated result.

```sh
python tools/nlp/arabic_press_conllu.py collect arabic-press-review.json review-a/train/returned.conllu review-a/train/review.json review-a/train.json
python tools/nlp/arabic_press_conllu.py compare arabic-press-review.json review-a/train.json review-b/train.json conflicts.json
python tools/nlp/arabic_press_review.py check-review arabic-press-review.json adjudicated-train.json
```

A second model-assisted pilot supplies 117 written labels, including 11 PROPN, from 10 training passages by distinct contributors. It marks 22 literal splits and 95 unsplit words. The reader annotated from the text without access to the first pilot or runtime predictions. The ten passages were chosen for contextual clarity and clitic variety. A separate model-assisted review labels 190 words on the same passages. The two agree on 116 of 117 jointly labelled words and all 117 jointly marked boundaries. The unresolved POS distinction is NOUN versus PROPN inside a conventional nickname. Source review and human adjudication are still pending. [Draft agreement counts](press-pilot-comparison.json)

A CrispFolio source build on Colab CPU imported and exported all 128 passages and 2,503 written tokens. It recovered one test POS edit per partition and one literal clitic annotation at the original offsets. The checker rejected changed words, invalid byte cuts, cross-partition imports, repeated reviewer IDs and drafts without source review. The published v0.3.0 CLI lacked the `correct-token` command used in this check. [Source-build and round-trip receipt](press-folio-roundtrip.json) · [Tested CrispFolio revision](https://github.com/CrispStrobe/CrispFolio/tree/c70a1d91855c0636407cf4d352cf9ea0f0bb135f)

A follow-up packet reserves 96 new passages that contain attested name phrases. It uses the same CoNLL-U export and clitic sidecar. The contributor, article and matched-name split lets reviewers test name generalization on separate contexts. [Name-focused sample and reproduction](../arabic-name-phrase-guard/README.md#blind-name-focused-news-review)

The Graeco-Arabic OpenITI readings in CrispFolio are available for historical evaluation under the source corpus's CC BY-NC-SA 4.0 terms. Prefer reviewed witnesses such as *On Interpretation* and *Categories* for a blind historical sample, preserving exact editions and passage references. They need independently adjudicated POS and clitic labels for an accuracy measurement. [CrispFolio witness inventory and terms](https://github.com/CrispStrobe/CrispFolio/pull/436)

The released runtime was also checked on 12 passages from each of those two witnesses. Written and component byte spans covered the original excerpts, yielding 321 written tokens and 369 components. This checks span integrity on historical text. [Pinned editions and passage receipt](historical-openiti-receipt.json)

## Joint training protocol

The pilot fits the native-compatible split classifier and POS output head on balanced modern and literary subsets of the already permitted Arabic replay. The archived encoder is frozen. Both fits see the same surface and supplied expansion views, start from the same released POS head and splitter, and use the same seed and updates. The independent control averages the POS loss across views. The joint fit weights the two POS losses by the splitter's relative confidence in the supplied edit and identity, allowing POS feedback to reach the splitter. Split cross-entropy uses the existing rule inventory and masks unsupported edits. The learned split and POS tensors replace the corresponding tensors in an otherwise fixed GGUF.

The replay labels are mostly teacher-derived. The modern news packet requires separate adjudication and did not provide pilot training labels. The sealed fit is evaluated on PADT, PUD and reviewed IAHLT. The reports keep supplied-token accuracy, overlap screening, written-span F1, component-span F1 and top-three name coverage separate. Advancement requires simultaneous gains on PADT and PUD against the current research selector, including overlap-screened comparisons. Release requires the 95% supplied-token bar and successful native precision and app checks.

The balanced pilot trains on 480 replay sentences per register, with 120 per register for development. The modern development pool is drawn from the existing replay. The new fits exclude overlapping normalized sentences and five-word sequences from the training sample. The parent model has seen these replay sources. The training sample supplies only 47 PROPN targets, including 18 in the modern register.

| Supplied-token POS, complete | Released Q8 | Independent control | Joint loss | Current research selector |
| --- | ---: | ---: | ---: | ---: |
| PADT | 22,310 / 23,537 | 22,292 | 22,307 | 22,348 |
| PUD | 16,430 / 20,747 | 16,441 | 16,433 | 16,448 |
| Reviewed IAHLT, overlap screened | 1,673 / 2,529 | 1,679 | 1,673 | 1,674 |

The joint fit moves PUD component span and tag F1 from 74.27% to 74.35% and PADT from 79.80% to 79.62%. PUD proper names in the top three fall from 188 to 182. The balanced fit and the initial literary-development pilot both fall short of the simultaneous gain. [Sealed fit](fit.json) · [Paired scores](scores.json) · [Initial pilot summary](initial-pilot.json)

The precision probe keeps the split tables in F32 and the dependency arc matrix in F16. On 1,143 development positions, the F16 POS head changes one decision from F32 and Q8_0 changes two. Maximum absolute logit drift is 0.0271 and 0.744 respectively. The F16 artifact uses 5,024 more bytes. The candidates remain research artifacts. [Native `crispembed-diff-arabic` receipt](precision.json)

```sh
python tools/nlp/arabic_joint_fit.py
seal=$(sha256sum arabic-joint/fit.json | cut -d ' ' -f 1)
python tools/nlp/arabic_joint_eval.py "$seal"
```

Restore the pinned released model as `baseline/ar.gguf`, plus `ar.soft.jsonl`, `ar.split.pt` and `ar.refined.pt` from the Arabic continuation workspace. [Training input pins](../followup/README.md) · [Earlier written and component comparison](../arabic-split-distillation/README.md)
