# Arabic POS with contrastive noun and verb contexts

The earlier lexical selector scores 22,348 of 23,537 on PADT and 16,445 of 20,747 on PUD. This experiment fits new POS classifier heads and tests a separate dictionary-based repair for unknown words. Both sit behind the same earlier selector. [Earlier benchmark and inputs](../arabic-lexical-pos/README.md)

## Held-out results

| Supplied-token panel | Earlier lexical selector | Sealed selector | Net correct tags |
| --- | ---: | ---: | ---: |
| PADT | 22,348 / 23,537 | 22,348 / 23,537 | 0 |
| PUD | 16,445 / 20,747 | 16,448 / 20,747 | +3 |
| PADT, overlap screened | 21,873 / 23,046 | 21,873 / 23,046 | 0 |
| PUD, overlap screened | 16,236 / 20,485 | 16,238 / 20,485 | +2 |

The ChainBank gate supplies all external edits. The PUD paired 95% interval is 0.000 to +0.034 percentage points. Exact raw span-and-tag F1 changes from 94.915% to 94.911% on PADT and from 62.285% to 62.291% on PUD. The native token positions match between arms. The selector adds one correct tag on each of the independent modern Al-Ansari and screened IAHLT panels. It ties the classical Al-Ansari score. [Paired scores](scores.json)

The same sealed selector gains two PADT tags and three PUD tags over the two-stage selector that preceded the decimal and closed-class repairs. The 95% target still requires 13 PADT tags and 3,262 PUD tags. The experiment remains research tooling. The three native core checks passed on Colab. [Earlier two-stage comparison](../arabic-dual-pos/README.md)

## Authored training

The generator supplies 60 pairs of modern Arabic frame families across 12 unvocalized forms. Each pair uses the same spelling once as a noun and once as a verb. Names and time phrases vary across both readings. Only the marked word receives a label. The split holds out all frames for three roots, leaving 4,320 training sentences and 1,440 development sentences. The sentences and labels were authored with model assistance and have yet to receive independent review. The development examples measure transfer to held-out spellings within this constructed task.

The replay and contrastive heads start from the same released Q8 classifier and frozen encoder. Two seeds each run 160 identical replay updates with a teacher KL term. The contrastive arm adds masked cross-entropy on the authored targets. It changes classifier rows for NOUN, VERB and ADJ and retains the other class weights, the encoder, tokenizer, syntax and entity tensors. The generator provides noun and verb supervision, while the adjustable adjective row can retain the replay distinction between nouns and adjectives.

| Training seed | Replay only | Replay with authored pairs | Gain |
| --- | ---: | ---: | ---: |
| 310901 | 1,064 / 1,440 | 1,095 / 1,440 | +31 |
| 310902 | 1,060 / 1,440 | 1,093 / 1,440 | +33 |

## Lexical evidence and calibration

The separate ChainBank path only changes an X decision preserved by the prior selector. It requires a unique exact bare headword class, a matching tag in the released top three and corroboration from one or more native alternatives. It retains alef and hamza distinctions and abstains on ambiguous forms, source proper nouns, hypothetical verbs and unmapped numeral classes. ChainBank supplies headword evidence. Its source does not assign contextual POS to the benchmark sentences. [ChainBank release and licence](https://github.com/CAMeL-Lab/ArabicChainBank#license) · [CrispFolio source inventory](https://github.com/CrispStrobe/CrispFolio/blob/210911d3a6613029ae127b33e7fdb3aa6cccc62a/docs/ARABIC-LEXICAL-SOURCES.md)

The importer retains 26,324 bare keys, including 19,671 singleton classes, 6,402 ambiguous class sets and 251 keys that abstain because of unresolved lexical entries.

The contrastive path requires both seeds to propose the same open-class tag at a spelling seen in both readings during training. It preserves decisions already changed by the earlier selector. Both paths choose cutoffs before evaluation, requiring gains on at least one development fold and no losses on either Hindawi work or the modern replay sample. The release tagger has already seen that replay material. PADT, PUD, the reviewed IAHLT morphology labels and Al-Ansari passages enter only evaluation.

The contrastive path abstains after calibration. The ChainBank gate selects a minimum confidence of 0.85 and one native vote. It repairs two tags on one Hindawi work and ties the other Hindawi work and the modern replay.

## GGUF export

The builder copies the published model and replaces only the classifier weight and bias. The native quantizer emits F16 and Q8_0 versions of the classifier matrix. The exporter checks tensor shapes and compares every frozen payload byte for byte. The native diff compares logit error to the F32 classifier export on a sample of 72 authored development sentences. The recipe chooses fewer changed POS decisions, then smaller maximum logit error.

All four F16 heads preserve all 690 decisions on the precision sample. One of the Q8_0 heads changes one decision. The maximum absolute native logit difference is approximately 0.0097 with the F16 classifier and 0.7150 with Q8_0. The F16 files are 5,024 bytes larger. The comparison selects F16 for all four heads. [Sealed fit and precision receipt](fit.json)

## Reproduce

Use the earlier replay, splitter checkpoints, lexical receipts and evaluation archive with the native evaluator, quantizer and diff targets. Also place the released splitter checkpoint at `ar.split.pt` and fetch the pinned ChainBank CSV as `ar.chainbank.csv`. The loader verifies its SHA-256. [Earlier input recipe](../arabic-lexical-pos/README.md#reproduce) · [ChainBank CSV pin](https://raw.githubusercontent.com/CAMeL-Lab/ArabicChainBank/d41ab8a7bbb7b9573c3000c7aee7ecc177c6a5a5/chainbank/chainbank_v1.3.csv)

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cmake -S tools/arabic_nlp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target eval-crisp-ar crispembed-quantize crispembed-diff-arabic
python tools/nlp/arabic_contrast_pos.py
seal=$(sha256sum ar.contrast-pos-fit.json | cut -d ' ' -f 1)
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/arabic_contrast_pos.py --evaluate-seal "$seal" --audit-archive arabic-audit.zip
```
