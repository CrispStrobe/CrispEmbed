# Latin charters and chronicles

Use `nlp-la-v3-editions` to try the experimental Latin tagger. It improves overall part-of-speech accuracy on five collections. The clearest gain is on LLCT charters. Most proper nouns there still go undetected, and on ITTB proper noun F1 drops by 5.24 percentage points. The existing distilled Latin model remains the default.

```sh
crispembed --nlp la nlp-la-v3-editions 'Fredericus rex Sicilie litteras misit.'
crispembed --offline --nlp la nlp-la-v3-editions 'Otto episcopus scripsit.'
```

[Download the GGUF](https://huggingface.co/cstr/CrispNLP-GGUF/resolve/6f53dfbb99ba641626c99b7a3376b06e192d132a/latin-editions/la_v3_editions-q8_0.gguf) · [SHA-256](SHA256SUMS) · [GitHub assets](https://github.com/CrispStrobe/CrispEmbed/releases/tag/crispnlp-v3-latin-editions)

## What changed?

We continued the [distilled Latin checkpoint](https://github.com/CrispStrobe/CrispEmbed/tree/main/docs/validation/nlp/distilled) with four volumes from the [CrispFolio catalogue](https://github.com/CrispStrobe/CrispFolio/blob/139c04c372a2903989cca8385183f704f245917c/tool/medieval_etexts.json). The original vocabulary and C++ ggml architecture stay fixed. All POS weights can update. The syntax and entity heads come from the same medium v2 model. We did not retrain those heads.

Monumenta Germaniae Historica and Bayerische Staatsbibliothek provide the following openMGH editions under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [source receipt](la.expand.jsonl.receipt.json) lists the original titles, credits, mirror paths and content digests.

| Source | Passages | Surface tokens | Rejected for overlap |
| --- | ---: | ---: | ---: |
| [Frederick II, charters 1198–1212](https://data.mgh.de/openmgh/bsb00000463.zip) | 1,689 | 57,855 | 8 |
| [Frederick II, charters 1218–1220](https://data.mgh.de/openmgh/bsb00002026.zip) | 1,928 | 59,994 | 9 |
| [Otto of Freising, Chronica](https://data.mgh.de/openmgh/bsb00000746.zip) | 2,666 | 59,999 | 51 |
| [Dietrich von Nieheim, historical writings](https://data.mgh.de/openmgh/bsb00000654.zip) | 2,035 | 59,998 | 7 |
| Total | 8,318 | 237,846 | 75 |

We extracted the charter text from TEI tenor blocks to omit German summaries, joined words across hyphenated lines, filtered probable non-Latin passages, tokenized and deduplicated. Each volume contributed up to 60,000 tokens in deterministic hash order. The language filter is heuristic. The overlap screen folds case, diacritics, ligatures, i/j and u/v and rejects exact passages or shared runs of five words against the existing Latin rows, the five tests, the precision panel and reserved review witness W0095. This screen cannot rule out parallel versions with different wording. No UD example or W0095 passage was added to training.

Stanza 1.11.0 with `ittb_nocharlm` supplied all 237,846 automatic tags. None of these additions has human gold labels. The student inherits the parent model's data and the teacher's annotation conventions. The ITTB comparison therefore measures a domain familiar to the teacher.

## Controls and proper nouns

Each seed starts all three runs from the same parent and takes 1,656 AdamW steps in four periods of 414 updates. We average the starting parameters and the four period endpoints and score the final average. The control cycles the 11,531 original training rows. The editions run mixes in the new passages. The names run uses the same batches as editions and changes only the supplemental labels. Equal update counts do not give equal exposure to the original rows.

The names rule collects alphabetic spellings of at least three letters with title case in at least three distinct passages, ignoring the first alphabetic word when gathering evidence. A competing casing elsewhere in a noninitial position disqualifies a spelling. A stop list excludes selected titles and religious forms, and we omit Roman numeral strings. For the 1,020 qualifying spellings we change title-case NOUN and X predictions, including initial occurrences, to PROPN. This changes 5,102 nouns and 102 unknowns. The rule can pick up adjectives of origin or collective names such as *Romani*. It runs only in training.

### Supplied-token POS

The published GGUF uses the names run from the original seed 271232. The other runs are controls and replications. Values below are percentage accuracy on scored surfaces, including punctuation, with the [same 16-tag evaluation](https://github.com/CrispStrobe/CrispEmbed/tree/main/docs/validation/nlp/transfer) as the earlier comparison. Fixed and broken count changes from distilled to the published file. The last column gives the paired 95% percentile interval for the difference in percentage points from 10,000 sentence resamples.

| Test | Distilled | Control | Editions | Names | Fixed | Broken | Interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ITTB | 96.07 | 96.07 | 96.21 | 96.18 | 116 | 83 | +0.017 to +0.201 |
| LLCT | 79.16 | 78.88 | 79.35 | 79.96 | 322 | 130 | +0.622 to +0.972 |
| UDante | 85.25 | 85.13 | 85.50 | 85.72 | 140 | 77 | +0.252 to +0.693 |
| Perseus | 86.53 | 86.71 | 86.71 | 86.80 | 82 | 53 | +0.057 to +0.487 |
| PROIEL | 81.56 | 81.61 | 81.70 | 81.92 | 101 | 50 | +0.166 to +0.563 |

After removing sentences flagged against the original training rows, Perseus went from 86.63% to 86.90% (46 sentences removed) and PROIEL from 81.05% to 81.47% (137 removed). The other tests had no exclusions. These are exploratory cross-checks on previously inspected collections. The intervals condition on the trained model and do not account for testing multiple variants, repeated passages within works or differences across authors.

### Proper noun decisions and raw text

PROPN is a part of speech. These scores say nothing about multiword entity recognition. The last two columns measure joint exact UTF-8 surface span and POS F1 with native tokenization, using the full UD tag inventory where available. All sentences aligned. The [ITTB report](raw.json) and [other four reports](raw-transfer.json) give denominators, masks and test credits.

| Test | Gold PROPN | Hits before → after | False positives before → after | PROPN F1 before → after | Raw F1 before | Raw F1 after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ITTB | 49 | 29 → 27 | 10 → 13 | 65.91 → 60.67 | 95.50 | 95.63 |
| LLCT | 2,160 | 306 → 498 | 2 → 42 | 24.80 → 36.89 | 79.00 | 79.82 |
| UDante | 210 | 21 → 50 | 1 → 25 | 18.10 → 35.09 | 85.10 | 85.58 |
| Perseus | 234 | 24 → 35 | 5 → 11 | 18.25 → 25.00 | 86.36 | 86.62 |
| PROIEL | 458 | 173 → 210 | 0 → 13 | 54.83 → 61.67 | 81.26 | 81.62 |

## Replication

The table gives additional correct decisions against the same distilled baseline on each test. The three seeds repeat training on the same passages and share all test sentences. Treat each column as a separate experiment. The tests are not independent replications of the data collection process.

| Test | [271232](result.json) | [271233](271233.json) | [271234](271234.json) |
| --- | ---: | ---: | ---: |
| ITTB | +33 | +33 | +37 |
| LLCT | +192 | +150 | +155 |
| UDante | +63 | +61 | +56 |
| Perseus | +29 | +42 | +38 |
| PROIEL | +51 | +50 | +32 |

The editions alone beat the control on LLCT by 47 to 112 decisions. The names rule adds another 147 to 167 correct decisions there. It costs five to ten correct decisions on ITTB relative to editions alone. Each run's report includes separate paired comparisons for the control, editions and names.

## How much precision to keep

Both published files match the PyTorch checkpoint on all 136 tokens across 16 precision-panel sentences with native logit checks through `crispembed-diff-arabic`. Eight of nine training runs match the panel exactly in Q8. Seed 271233's editions-only control missed one token. Keeping character tensors in F16 restored that decision.

We extended [the precision check](precision.json) to 1,379 development passages without using any UD labels. The following differences measure fidelity to the PyTorch checkpoint. They are separate from human-tagged accuracy.

| Format or group retained in F16 | File bytes | Differences in 32,505 decisions |
| --- | ---: | ---: |
| F32 | 22,083,264 | 0 |
| Standard Q8_0 | 6,107,584 | 34 |
| Character | 6,168,032 | 18 |
| Sentence | 6,998,464 | 27 |
| Projection | 6,173,568 | 30 |
| Lexical | 7,202,336 | 32 |
| Recurrent | 6,829,504 | 28 |

Use [the mixed file](https://huggingface.co/cstr/CrispNLP-GGUF/resolve/6f53dfbb99ba641626c99b7a3376b06e192d132a/latin-editions/la_v3_editions-mixed.gguf) or `nlp-la-v3-editions-mixed` for closer agreement. It keeps `pos.chars.*`, `pos.char.*` and `pos.trans.*` in F16. It costs 60,448 additional bytes.

The [mixed precision evaluation](mixed.json) finds small net gains over Q8 on the same supplied tokens. Each paired 95% interval includes zero, so these results do not establish a linguistic accuracy advantage for mixed precision.

| Test | Mixed POS | Fixed relative to Q8 | Broken relative to Q8 | Mixed raw span and POS F1 |
| --- | ---: | ---: | ---: | ---: |
| ITTB | 96.19% | 4 | 3 | 95.64% |
| LLCT | 79.97% | 4 | 2 | 79.82% |
| UDante | 85.73% | 4 | 3 | 85.59% |
| Perseus | 86.83% | 7 | 3 | 86.66% |
| PROIEL | 81.94% | 5 | 3 | 81.64% |

## Reproduction on a hosted CUDA worker

Follow the [v3 setup and distillation instructions](https://github.com/CrispStrobe/CrispEmbed/blob/main/tools/nlp/V3.md) with the pinned ggml submodule. This continuation requires the original training artifacts `la.soft.jsonl`, `replay/la.refined.pt` and `la_v2_md-f32.gguf`. The two inference GGUFs cannot substitute for them. The scripts verify the original POS input and checkpoint hashes, so regenerating different weights will require a separately documented experiment. The Latin teacher uses Stanza 1.11.0 with the ITTB tokenizer and `ittb_nocharlm` tagger. These measurements used a hosted T4 and PyTorch 2.14.1+cu130.

From the checkout root with the standalone tools in `build`, run

```sh
export PYTHONPATH="$PWD/tools/nlp:$PWD/tools/arabic_nlp" OMP_NUM_THREADS=1
mkdir -p baseline data
curl -fL https://huggingface.co/cstr/CrispNLP-GGUF/resolve/934d40a24a42e39d5a577bf756dae58f9e01f211/distilled/la_v3_distilled-q8_0.gguf -o baseline/la.gguf
for test in ittb la_llct la_udante la_perseus la_proiel; do
  python tools/nlp/fetch_ud.py "$test" data
done
python tools/nlp/latin_editions.py
python tools/nlp/classical_pos.py la --data latin
for arm in control editions names; do
  python tools/nlp/latin_continue.py "$arm" --seed 271232
done
bash tools/nlp/eval_latin_editions.sh control editions names
python tools/nlp/report_latin_editions.py result.json
python tools/nlp/eval_spans.py build/eval-crisp-ar la data raw.json baseline/la.gguf names/la-q8.gguf
python tools/nlp/latin_spans.py
python tools/nlp/latin_precision.py
python tools/nlp/latin_mixed.py
```

For each additional seed repeat the three training runs, export and report in a fresh directory with the same inputs. `names/la-q8.gguf` becomes `la_v3_editions-q8_0.gguf` for distribution. The mixed export already has its release name. To verify both published files independently, run `python tools/nlp/check_release.py build/crisp-ar --latin-editions`. Add `--full portable` for the registry download, offline replay and local HTTP comparison against the standalone executable.

The [registry replay](registry-passed.txt) records the aliases and verified GGUF digests. Both Latin variants use the MIT model license of [CrispNLP-GGUF](https://huggingface.co/cstr/CrispNLP-GGUF). The [original Latin inputs](https://huggingface.co/cstr/CrispNLP-GGUF/blob/main/credits/la.expand.jsonl.receipt.json) and openMGH editions retain their respective credits and terms.
