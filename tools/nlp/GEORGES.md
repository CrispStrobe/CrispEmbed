# Contextual German suggestions for Latin

The local helper ranks senses from Karl Ernst Georges, *Lateinisch-deutsches Handwörterbuch*, Leipzig 1843, [ETH-Bibliothek Zürich, Rar 45845](https://doi.org/10.3931/e-rara-102286), PDM 1.0. It uses only selected scan excerpts by default. AI-assisted scan checks do not constitute a human edition. The model never learns from a reader's text.

## Prepare and start

Use the Python environment and local Latin BERT model files in [the Latin BERT setup](LATIN_WSD.md). Follow [CrispFolio's scan extraction instructions](https://github.com/CrispStrobe/CrispFolio/blob/main/tool/GEORGES.md) for entries.jsonl. From the root of CrispEmbed run the following, adjusting the two directories.

```sh
dir="$HOME/latin-bert-ls"
data="$HOME/georges"
(cd packages/crisp_language && dart pub get)
dart --packages=packages/crisp_language/.dart_tool/package_config.json tools/nlp/georges_forms.dart "$data/entries.jsonl" > "$data/forms.jsonl"
cd tools/nlp
python3 georges.py prepare "$dir" --entries "$data/entries.jsonl" --forms "$data/forms.jsonl"
python3 georges.py evaluate "$dir"
python3 georges.py serve "$dir"
```

For simultaneous English and German lookups run the following instead of the final command after preparing both indexes.

```sh
python3 latin_wsd.py serve "$dir" --georges "$dir/georges.npz"
```

The foreground helper binds to 127.0.0.1 port 8766. Stop with Ctrl+C. Browser origin defaults to https://crispstrobe.github.io. Use --origin for a trusted development origin. Local applications can also access the helper. Send only text you want the local process to see.

- In CrispFolio open **Study this sentence → Glosses** and send the sentence to local Latin BERT. Choose **Georges 1843 (DE)** if offered a choice.
- In CrispOffice use **Review → Language analysis → CrispNLP → Latin → Inspect Latin offline** and send the passage to local Georges 1843.
- POST to /v1/georges or pipe the following JSON to `python3 georges.py predict "$dir"`. Text offsets are half-open UTF-8 bytes and pos is optional UPOS. Limits are 16,384 characters and 256 targets per request.

```json
{"text":"Consulem creavit.","tokens":[{"start":9,"end":16,"text":"creavit","lemma":"creo","pos":"VERB"}]}
```

The response contains source georges-1843, model georges-1843-v1 and results with occurrence, edition-specific sense ID, German excerpt, alternatives, scan URL, review flag and cosine margin. The margin measures separation between the two best mean cosine scores. It is not a probability. Unknown targets, weak evidence and missing competing senses produce no suggestion.

## Evidence and evaluation

The extractor separates explicit Latin citations from elliptical fragments. The optional Dart pass supplies observed WORDS forms from CrispNLP. The trainer checks for a unique target and can supply a regular third-person verb for a labelled object fragment. An expansion is a model input only. These short examples need additional review. Homographs keep separate article and sense IDs. Senses of same-lemma verbs compete even across conjugations. This model does not resolve every morphological ambiguity.

The frozen Latin BERT encoder produces a contextual target vector. The trained representation stores examples grouped by lemma, word class and sense. The default score is mean cosine. When a single citation leads, the [pair comparison](#single-citation-leaders) can recover a better-supported sense. Two independent examples of the winner must outrank every competing example and the cosine margin must reach 0.035. Thresholds were developed on this small sample. No fine-tuning of BERT weights took place.

Before the pair comparison, for the 33,688-record extraction documented in Folio, 202 usable checked contexts covered 56 senses and seven lemma keys. Leave-one-normalized-context-out evaluation only scores cases retaining at least one same-sense training example and a competitor. Of 187 eligible queries, majority got 26 correct and ranking got 75. After filtering, 40 of 46 suggestions were correct. The result is a development diagnostic on dictionary examples, including expanded fragments. It is not an independent Bible or prose benchmark.

For an isolated research index pass --include-ocr to prepare and evaluate. This creates georges-ocr.npz. It includes 5,508 contexts, 3,409 senses and 1,976 lemma keys. Only 477 lemma and word-class pairs had the support to potentially pass both gates. Of 2,538 eligible queries, 1,212 agreed with the extraction labels and 393 of 525 filtered results agreed. OCR labels are noisy and cannot establish translation accuracy. Keep this index separate from the default helper.

## Candidate links to Lewis & Short

Optional offline review uses a separate English source and [multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2). Observe the [Perseus source terms](https://github.com/PerseusDL/lexica/tree/1c34cdf756c63cf37db61bd366d733431dbd7aa0) for Charlton T. Lewis and Charles Short, *A Latin Dictionary*, Oxford 1879. Keep derivatives local unless the applicable attribution and share-alike requirements are met. No dictionary text or candidate links are bundled with the helper.

```sh
mkdir -p "$data/multilingual"
for file in config.json tokenizer.json model.safetensors
do
  curl -fL "https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/e8f8c211226b894fcb81acc59f3b34ba3efd5f42/$file" -o "$data/multilingual/$file"
done
curl -fL https://raw.githubusercontent.com/PerseusDL/lexica/1c34cdf756c63cf37db61bd366d733431dbd7aa0/CTS_XML_TEI/perseus/pdllex/lat/ls/lat.ls.perseus-eng2.xml -o "$data/ls.xml"
python3 georges_align.py "$data/entries.jsonl" "$data/ls.xml" "$data/multilingual" > "$data/links.jsonl"
```

The aligner checks file digests and filters by normalized lemma, compatible word class and available conjugation information. It ranks up to three candidates per German sense by shared normalized quotations or fragments and then multilingual cosine. The English definitions are heuristically extracted italic spans. Pass --include-ocr for a broader review queue. Never substitute these links for trained or independently reviewed senses. Run `python3 -m unittest test_georges test_latin_wsd` for offline regression tests.

## Independent sentences and morphology

Recreate the forms and index with the commands above to enable these checks. Older three-column morphology files and indexes still work without the extra evidence. For multiply attested verb lemmas the optional fourth column carries the WORDS citation form. The index matches it to a unique infinitive ending in each Georges article. When all articles can be identified, an observed verb form removes incompatible paradigms from both the winning sense and the alternatives. Ambiguous forms retain all matching articles. An unknown form leaves the original ranking intact. Separately, when all three or more training examples of a verb sense contain a neighboring infinitive, the helper withholds that sense if the new context has none recognized. The infinitive vocabulary is limited to forms recognized in the source snippets. Ambiguous infinitives can pass this heuristic and unseen infinitives can lead to abstention.

Run from tools/nlp with the updated checked index.

```sh
python3 georges_eval.py "$dir"
python3 georges_eval.py "$dir" --validation
```

The TSV files contain newly composed sentences with intended sense labels. They are separate from dictionary training and are not an expert-annotated corpus. The evaluator rejects exact normalized training overlap, duplicate sentences, partial targets and missing or ambiguous label IDs. It compares identical embeddings with and without the two morphology checks. The output includes per-lemma abstentions and counts of expected labels lost during filtering.

| Suite | Method | First choice correct | Suggestions | Correct suggestions | Abstentions |
| --- | --- | ---: | ---: | ---: | ---: |
| 35 development cases | Original | 11 | 6 | 4 | 29 |
| 35 development cases | With morphology | 11 | 4 | 4 | 31 |
| 21 separate validation cases | Original | 6 | 4 | 4 | 17 |
| 21 separate validation cases | With morphology | 7 | 4 | 4 | 17 |

The infinitive guard was developed after inspecting the first suite. Paradigm checks narrowed 9 and 6 candidate sets respectively without dropping the intended answer. The validation suite is too small to infer broad accuracy. Both runs still leave most cases unanswered. In the 187 eligible dictionary cases the updated ranker got 76 first choices and 40 of 46 suggestions right.

## OCR review queue

The [Folio extractor](https://github.com/CrispStrobe/CrispFolio/blob/main/tool/GEORGES.md) accepts an optional WORDS vocabulary to recover Latin phrases preceding German explanations. Use the same forms file for both scans so only changes to extraction affect the queue.

```sh
python3 georges_review.py "$data/entries.jsonl" "$data/extended.jsonl" "$data/extended-forms.jsonl" > "$data/review.jsonl"
```

Each queued item has at least two unchecked senses with two distinct normalized examples each. Ranked by support for the second best represented sense, the items include scan links and normalized model contexts. Check the original article boundaries, German text and quotations on the scan. Duplicate snippets and previously eligible pairs do not increase the count. The initial comparison identified 171 new lemma and class pairs. The extended OCR trial covered 8,768 contexts for 4,747 senses and 2,542 lemma keys. Its filtered predictions agreed with the OCR labels on 626 of 871 attempts among 4,801 eligible cases. This is noisy label agreement only. Never use review candidates as editorial translations.

## Additional scan trial

Prepare a separate index using [the second Folio sample](https://github.com/CrispStrobe/CrispFolio/blob/f084a62f1221bb62ab0927116314e63eb52d95cd/tool/GEORGES.md#additional-latin-spans-and-a-second-sample) and its own morphology export. Run `python3 georges_eval.py "$trial" --second-sample` with that directory. The trial adds *admiratio*, *miseria* and two numbered *saltus* articles. It contains 224 contexts for 66 senses and ten lemma keys in total. The intended labels in the TSV refer to the extractor's one-based sequence of senses, which can differ from printed section numbers.

On nine authored sentences for the new lemmas, six first choices matched the intended sense. Two suggestions passed the gates, both correct. Seven cases elicited no suggestion. The sample is too small to promote this trial over the default. To try it locally, keep the original model and Lewis & Short files in `$dir` and start `python3 latin_wsd.py serve "$dir" --georges "$trial/georges.npz"`.

## Clementine passage evaluation

Run the shared predictor with the default seven-lemma index, the [latVUC USFM archive](https://ebible.org/Scriptures/latVUC_usfm.zip) and the WORDS forms used to build the index.

```sh
python3 georges_passages.py "$dir" /path/to/latVUC_usfm.zip "$dir/Georges-1843/forms-v3.jsonl"
python3 -m unittest test_georges test_georges_passages
```

The [frozen labels](georges_passages.tsv) record verse reference, target form, normalized candidate lemma, SHA-256 of the UTF-8 verse text and expected sense suffix or exclusion category. The original archive digest was `ae12bacfab45884bde5a5583a6da07d2403b85d5d5ae22277150e332003af907` and the forms digest was `903becbbfda1d6d878b79ccbd64235e9011a691990bc81bbffc96124bdd81bb7`. The evaluator checks the entire sample before prediction.

Selection uses plain single-line verse bodies of 32–165 characters after footnote removal, with exactly one match in the indexed WORDS form sets. It excludes normalized duplicates of index contexts and the three authored suites. The first six references per candidate lemma in SHA-256 order give 42 passages. This checks exact context overlap only. Latin BERT pretraining exposure is unknown. The provisional labels were assigned by an AI before scoring and need independent review.

| Type | Passages | Suggestions | Abstentions |
| --- | ---: | ---: | ---: |
| Single indexed sense | 24 | 3 correct, 0 wrong | 21 |
| Ambiguous in context | 8 | 1 | 7 |
| Sense absent from index | 2 | 0 | 2 |
| Wrong candidate lemma | 8 | 0 | 8 |

The three exact matches were Sirach 38.4, Isaiah 40.28 and Wisdom 2.23, all *creo* in the creation sense. John 21.22 received a suggestion for *volo* despite an ambiguous label. All six candidate *lego* matches were other words, including forms of *lex*. The sample supplies no positive evidence for *lego*. In the two missing cases, *anima* denotes a person. Candidate matching deliberately tests the helper with potentially mistaken input. The reader performs its own analysis and may omit such targets.

Only 3 of 24 singly labelled targets received a correct suggestion. Keep the existing threshold and scope. Further evaluation needs genuine *lego* contexts, broader senses and independent labels before drawing conclusions about accuracy. Future tuning on these verses requires another held-out set.

Add `--reader-fixture /tmp/georges-reader.json` to the evaluation command to export the sampled verses, offsets, candidate lemmas, categories and match flags for the [Folio reader checks](https://github.com/CrispStrobe/CrispFolio/blob/main/tool/GEORGES.md). The fixture stays local.

## Verb challenge across the Vulgate and Perseus

The [separate manifest](georges_challenge.tsv) contains 17 Clementine references and 11 [UD Latin Perseus](https://github.com/UniversalDependencies/UD_Latin-Perseus) sentence identifiers. Use the same archive, index and forms as above, plus the local train and test CoNLL-U files. The evaluator reads sentence text directly from the files. It rejects missing references, duplicate or partial target matches, changed text and normalized context overlap with the original 42 passages, dictionary contexts or the authored suites.

```sh
python3 georges_passages.py "$dir" /path/to/latVUC_usfm.zip "$dir/Georges-1843/forms-v3.jsonl" \
  --challenge /path/to/la_perseus-ud-train.conllu /path/to/la_perseus-ud-test.conllu \
  --reader-fixture /tmp/georges-reader.json > /tmp/georges-challenge.json
```

The train and test files used here have SHA-256 digests `eeab03f65e9faf6e3958ba1d86488a1fc7c2155a7f813f910496d7417e3fb531` and `f3ab16b8ab74e0a66906dcdba2047ea97f7622453dc9b19556e4cd843d5d58f2`. Per-passage digests in the manifest allow the use of other versions that preserve the selected sentences. No treebank text is bundled. Keep the generated fixture local.

The challenge report covers only the additional 28 passages. The optional reader fixture also includes the original 42 as controls. These are deliberately selected examples with provisional AI labels fixed before scoring. The test probes the combined dictionary key for *legere* and *legare*. It includes gathering, choosing, reading, reading aloud, bequeathing and following the coast of Crete. Joshua 8.34 accepts either reading or reading aloud, recorded as two sense suffixes separated by a vertical bar and counted separately. Four examples supply *lex* forms as false verb candidates. These data are unsuitable for estimating natural frequencies or claiming independence from encoder pretraining.

Diagnostics are opt-in at predictor construction for offline evaluation. The normal helper response stays unchanged. The report records the rank of the first acceptable sense, the leading ranked sense, the nearest individual citation’s sense and all failed checks. Rank starts at one. A null rank means no gold label or no matching ranked sense.

| Source | Genuine uses | Mean cosine first correct | Nearest citation correct | Suggestions shown |
| --- | ---: | ---: | ---: | ---: |
| Clementine | 13 | 0 | 1 | 0 |
| Perseus | 11 | 0 | 3 | 0 |

All four false verb inputs also received no suggestion. On genuine uses the two-citation agreement check failed 24 times and the margin check failed 22 times. The checks overlap. The leading sense in 15 cases was *beschauen, betrachten* (32-88.6), represented by a single example, which cannot satisfy the two-citation rule. Switching to nearest citation alone would have given 20 incorrect first choices. It recovered the coastal use in Acts 27.13, gathering hair in Phaedrus and two selection contexts in Tacitus. Keep both safeguards. Test richer, independently checked contexts and compare scores on fresh passages before deploying another ranking method.

## Single-citation leaders

Mean cosine can favor a sense with just one example over a broader sense with many different contexts. A singleton cannot meet the existing two-citation requirement. When this happens and at least two other senses have multiple citations, compare the two best citations per supported sense. A suggestion requires all of the following.

- The strongest pair and the highest mean among supported senses identify the same sense.
- Both examples outrank every rival citation, including the original leader. A tie blocks the suggestion.
- The weaker example clears the next pair’s mean by at least 0.035. The existing grammatical checks also apply.

This changes only previous abstentions. The model weights, citation index format and response schema stay compatible. Restart the helper from updated source. The later [object checks](#personal-objects) also need a rebuilt index. To reproduce the earlier rankings add `--citation-mean` to the passage evaluator.

| Evaluation | One labelled sense | Earlier correct / wrong | Updated correct / wrong |
| --- | ---: | ---: | ---: |
| Clementine | 24 | 3 / 0 | 6 / 0 |
| Verb challenge | 23 | 0 / 0 | 2 / 0 |
| Additional PROIEL passages | 22 | 1 / 1 | 5 / 1 |

The first two sets informed development. The optional helper still makes one suggestion on an ambiguous Clementine passage. In the 187 dictionary leave-one-context-out cases with morphology enabled, correct suggestions rose from 40 to 45 with six wrong in both runs. First-ranked matches rose from 76 to 94.

For the additional test, supply [UD Latin PROIEL](https://github.com/UniversalDependencies/UD_Latin-PROIEL) CoNLL-U with SHA-256 `9d028d664480263b5de5c123f4a6f35600ca1b42baa3ecab25e8ba187ef9ee1d`. The [manifest](georges_proiel.tsv) stores sentence IDs and hashes without corpus text.

```sh
python3 georges_passages.py "$dir" /path/to/latVUC_usfm.zip "$dir/Georges-1843/forms-v3.jsonl" --proiel /path/to/la_proiel-ud-test.conllu
```

These 28 passages were selected from the seven candidate lemmas and provisionally labelled before scoring. The six cases outside the single-label comparison include four uncertain readings, one missing sense and one with two acceptable senses. Both versions abstained on all six. Correct first ranks across the 28 rose from five to fourteen. Both versions confused personal affection with liking a thing in sentence 76881. The labels need independent review. The examples are neither a random sample nor known to be absent from encoder pretraining.

## Personal objects

Re-run the forms export and index preparation above to enable these checks. Older indexes retain their prior behavior. The optional helper uses the new fields locally. Both Folio and Office keep the same response format.

The [WORDS generator and notice](../../packages/crisp_language/tool/words_NOTICE.md) cover the 5,639 forms in [latin_personal_acc.txt](latin_personal_acc.txt). To regenerate this file, from the repository root run

```sh
python3 packages/crisp_language/tool/words.py /path/to/words-inputs --personal-objects > tools/nlp/latin_personal_acc.txt
```

The generator keeps accusatives identified as personal nouns by the pinned WORDS data, omitting noun forms that can also be nominatives or accusatives of nonpersonal nouns. The forms export supplies finite active verb agreement and personal pronoun readings. A pronoun that can agree with the verb is weak evidence for an object. The helper also excludes preposition-governed neighbors and does not count ambiguous pronoun forms such as *mei* as sufficient evidence for an infinitive complement.

The check can only withhold a suggestion. It compares nearby forms against checked citations for the same lemma and compatible paradigms. A competing construction needs diverse evidence. A personal noun also requires support from several competing senses. When a pronoun occurs across multiple senses, look for additional words from the local clause or a fixed verb form. This is a surface heuristic. It misses distant arguments and cannot establish the referent of a pronoun.

From tools/nlp run the evaluation commands below with the rebuilt index. Use the same forms and the old index in a separate directory for comparison.

```sh
python3 georges_passages.py "$dir" /path/to/latVUC_usfm.zip "$data/forms.jsonl" --affection --reader-fixture /tmp/affection.json
python3 georges_eval.py "$dir" --objects
python3 -m unittest test_georges test_georges_frames test_georges_passages test_latin_wsd
```

The [29-verse development set](georges_affection.tsv) uses single occurrences of selected forms of *amo* from the same Clementine archive. It excludes previously sampled contexts. The first run exposed errors that informed this rule. The [20 additional authored sentences](georges_objects.tsv) were labelled after the rule was fixed. Labels are provisional. The model still abstains frequently.

| Sample | Earlier correct / wrong | Updated correct / wrong |
| --- | ---: | ---: |
| 26 singly labelled affection cases | 1 / 4 | 1 / 0 |
| 22 singly labelled PROIEL cases | 5 / 1 | 5 / 0 |
| 20 additional authored cases | 5 / 2 | 5 / 1 |
| 187 dictionary citation holdouts | 45 / 6 | 43 / 6 |

The original Clementine, verb challenge and earlier authored suites kept the same suggestion counts. On PROIEL 76881 and John 21.15–16 the helper now abstains. Two short held-out dictionary phrases lost correct suggestions because their shared pronouns offered little independent evidence. The new checks do not add a translation for those cases.

### Unseen personal pronouns

The authored evaluator now preserves clause punctuation for grammatical checks while using the same normalized BERT input as the live helper. If a proposed sense has examples with personal pronouns but lacks the observed object, check whether at least two competing senses also take personal pronouns. In that case require the same independent evidence as for a shared pronoun. The model and index remain unchanged.

On reinspection of the 20 authored examples, *Cur me amas, mi frater?* exposed a mistaken suggestion of gratitude. After this change the helper abstains there, leaving five correct suggestions and fifteen abstentions. This set now informs development and cannot measure unseen performance independently. The 35 contrasts, 21 validation sentences and four passage suites retained their suggestion counts. The 187 dictionary holdouts still produced 43 correct suggestions and six errors. The evidence does not justify restoring the readings of *ergo amo te* and *merito te amo* by relaxing the shared pronoun check.

## Do annotated dependencies help select verb senses?

Use the 202-example reviewed index above and the four hash-pinned UD test files from the [Latin domain evaluation](../../packages/crisp_language/tool/latin_domains.md), which also lists treebank sources and licenses. Run from tools/nlp with the model directory in $dir and the CoNLL-U directory in $ud.

```sh
python3 georges_dependencies.py "$dir" "$ud"
python3 -m unittest test_georges_dependencies test_georges test_georges_frames test_georges_passages test_latin_wsd
```

[Provisional labels](georges_dependencies.tsv) identify one occurrence per sentence by treebank, sentence and basic token number. The first five eligible instances per lemma and treebank were taken in file order, where available. Each target has at least two other non-punctuation tokens in its dependency subtree and at least one outside it. Exact normalized overlaps with indexed examples, authored suites and earlier sampled contexts are excluded. The sample omits Jerome's Vulgate. A reference check after the initial run found two prior PROIEL cases (76090 and 84870). Both are excluded without replacement from all figures below. Four of the original 39 had ambiguous labels.

The same frozen Latin BERT and Georges ranking and abstention rules score all three views. Inputs use UD basic forms in source order without separate punctuation tokens. The window is centred on the verb and shifted at sentence boundaries to match the subtree word count. The subtree uses gold descendant links, including discontinuous dependents. All views share the encoder's 32-piece limit per side.

| Input | First sense correct / 33 | Correct suggestions | Wrong suggestions | Abstentions |
| --- | ---: | ---: | ---: | ---: |
| Sentence | 12 | 3 | 4 | 26 |
| Same-length window | 9 | 3 | 1 | 29 |
| Dependency subtree | 12 | 2 | 1 | 30 |

Choosing the most frequently cited compatible sense for each verb form scored 14/33 before abstention, ahead of all three contextual runs. Ties use index order. This baseline does not provide a confidence decision.

Subtrees corrected seven first choices and spoiled seven compared with sentence context. They scored 2/11 on Perseus, 1/5 on non-Biblical PROIEL, 3/9 on ITTB and 6/8 on LLCT. Several charter passages repeat the same formula. No change to the default helper is justified by these data.

Labels were assigned by the coding assistant before inference, without independent philological review. In particular, distinctions between willingness and desire are uncertain. Prior corpus use and possible BERT exposure limit generalization. Scores describe the restricted four-verb sample with annotated lemmas and dependencies. Raw reader text, predicted parses and other dictionaries require separate evaluation.

## Combining citation evidence across lemmas

[georges_rerank.py](georges_rerank.py) is an offline experiment. It fits ranking weights using unchecked OCR labels and evaluates the resulting scorer on separate OCR lemmas and the 33 provisionally labelled passages above. For passage lookup the candidate definitions and citations come exclusively from the original reviewed index. The experiment has no serving path.

Use Python 3.11 and the Latin BERT environment above. Set `dir` to the Latin BERT directory, `ud` to the pinned treebank directory and `extended` to the 8,768-context extended OCR trial index. The original trial file has SHA-256 `464aa4a14a07603389552b50766898e3e4861478ae5f87f241baa56c153375cc`. To regenerate an equivalent index, run the preparation step with the extended extraction, matching WORDS forms and `--include-ocr`. Archive hashes can differ after regeneration.

These explicit downloads total about 488 MB. See the [multilingual E5 small model card](https://huggingface.co/intfloat/multilingual-e5-small). The script checks the three file digests before loading weights. No reader passages are uploaded. An optional local cache contains vectors for both dictionary examples and passages. Use a fresh cache when changing the model or preprocessing.

```sh
e5="$(mktemp -d)"
revision=614241f622f53c4eeff9890bdc4f31cfecc418b3
for file in config.json tokenizer.json model.safetensors; do
  curl -fL "https://huggingface.co/intfloat/multilingual-e5-small/resolve/$revision/$file" -o "$e5/$file" || exit 1
done
OMP_NUM_THREADS=2 python3 georges_rerank.py "$dir" "$ud" "$extended" "$e5" --cache "$e5/vectors.npz"
python3 -m unittest test_georges_rerank test_georges_dependencies test_georges test_georges_frames test_georges_passages test_latin_wsd
```

The script excludes reviewed lemmas from OCR learning, removes normalized passage and reviewed citation overlaps and drops quotations shared across split boundaries. SHA-256 of each normalized lemma modulo five assigns buckets 0–2 to training, 3 to calibration and 4 to evaluation. Each eligible OCR query holds out every equivalent citation. The remaining compatible examples must include the intended sense and a competitor. Eligibility therefore favours well-attested senses.

Features in output order are log citation count, mean and maximum Latin BERT target cosine, mean and maximum E5 sentence cosine, fraction matching the target form and fraction sharing its last two normalized letters. E5 uses the symmetric query prefix, masked mean pooling and a 128-piece cap. Infinitive compatibility applies to every baseline. The Latin mean baseline uses plain mean cosine, without the helper's pair rule. A regularized pairwise logistic fit gives each query equal weight. Temperature scaling minimizes log loss on held-out calibration lemmas. Temperature changes confidence without changing the order. The diagnostic acceptance threshold is 0.80. Multiclass Brier score sums squared probability errors over senses and averages over examples, with lower values better.

### Observed transfer

The [recorded run](georges_rerank_results.json) used 733 eligible OCR lemmas across the three splits. There were 2,743 fitting queries, 869 calibration queries and 962 OCR test queries. These are counts of eligible queries after exclusions. The OCR column measures agreement with potentially erroneous extraction labels. The passage column measures agreement with the provisional labels above.

| First choice | OCR / 962 | Passages / 33 |
| --- | ---: | ---: |
| Citation count | 356 | 14 |
| Latin BERT mean | 376 | 5 |
| Multilingual E5 mean | 346 | 12 |
| Combined without E5 | 456 | 12 |
| Combined with E5 | 433 | 14 |

After calibration, the full ranker accepted 55 OCR cases with 12 disagreements and zero passages. The reduced ranker accepted 56 OCR cases with 12 disagreements and zero passages. On the full model the Brier score changed from 0.6478 to 0.6483 on OCR and from 0.7751 to 0.7713 on passages. Neither result supports assuming well-calibrated confidence on reader text. No automatic selection is enabled. A future comparison needs independently reviewed passages with broader verb and sense coverage.

## Parallel German editions

Generate the [local reciprocal verse export](https://github.com/CrispStrobe/CrispFolio/blob/main/tool/GEORGES.md#reproduce-the-german-parallel-comparison) first. Use the same Latin BERT and E5 directories as above. The optional second command uses the separate 224-example scan trial.

```sh
python3 georges_parallel.py "$dir" "$archives/latVUC.zip" "$archives/parallel.json" "$e5"
python3 georges_parallel.py "$dir" "$archives/latVUC.zip" "$archives/parallel.json" "$e5" --trial-index "$trial/georges.npz"
python3 -m unittest test_georges_parallel
```

For each occurrence the script verifies the Latin text digest, whole-word target and indexed candidate senses. Both German translations must be present. It omits targets with ambiguous, multiple, missing or mismatched labels. Latin BERT ranks the compatible senses using the existing citation comparison before abstention. For each German edition, E5 compares the entire verse with each compatible Georges definition. The combined German score averages the two cosines. Exact ties receive no vote. Neither translations nor gold labels participate in fitting.

The control substitutes each other available German verse pair for the same Latin lemma while retaining the original candidates. The reported expected count averages over these replacements per query and then sums over queries. Singletons cannot enter this comparison. Consistently favouring one sense of a lemma can give apparently strong scores even when the verse adds no information.

The main sample uses the Biblical references from the three existing Clementine manifests. The [additional sample](georges_parallel_trial.tsv) uses up to ten qualifying verses for each of the three extra trial nouns in SHA-256 reference order. It uses single whole-word matches from the local WORDS forms-v4 export and excludes previously sampled references and indexed quotations. Labels are provisional AI readings assigned before scoring. The woodland reading of saltus is broader than some glosses, and the sample contains little within-lemma variation. Independent annotation is needed before using it as a measure of translation quality.

| Sample | References | Both editions | Scored | Frequency | Latin | Luther | Elberfelder | German mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | 88 | 67 | 49 | 8 | 13 | 12 | 13 | 16 |
| Additional nouns | 22 | 19 | 16 | 7 | 5 | 11 | 7 | 12 |

On the 47 comparable main cases, aligned verses produced 15 correct first choices and the other-verse expectation was 15.744. On the 15 comparable additional cases both counts were 11. All three rankers agreed on ten main cases, only three of them correct. The results provide no support for using verse-level German similarity to automatically resolve the target occurrence. Future evaluations should test word or phrase alignment on passages with contrasting senses for the same lemma.

## Word and phrase evidence

Use [Folio's occurrence export](https://github.com/CrispStrobe/CrispFolio/blob/main/tool/GEORGES.md#align-individual-words-and-short-phrases) after generating the reciprocal verse export. Keep the two JSON files and source archives together.

```sh
python3 georges_word_links.py "$dir" "$archives/latVUC.zip" "$archives/parallel.json" "$e5" "$archives/word-links.json"
python3 georges_word_links.py "$dir" "$archives/latVUC.zip" "$archives/parallel.json" "$e5" "$archives/word-links.json" --trial-index "$trial/georges.npz"
python3 -m unittest test_georges_word_links test_georges_parallel
```

The [lexical anchors](georges_word_links.tsv) were assigned by the coding assistant before alignment. Each names one expected content token per edition. A dash omits a rendering without a clear anchor. This small check counts the presence of the token within the aligned span, so it cannot certify a complete phrase or distinguish repeated target words. Genesis 1.1 is an alignment check only.

Sense comparisons use the same cases across three views, retaining only passages with a valid link in both editions. E5 embeds either the complete verse, the linked tokens, or the linked tokens with one neighbour on each side where available. Each view is scored against the same candidate definitions as the verse experiment, including the same-lemma substitution control. Coverage uses the original paired, singly labelled passages as its denominator.

### Local results

The [recorded run](georges_word_links_results.json) used 7,707 verse pairs for Luther and 7,694 for Elberfelder. Both linked *creavit* to *schuf*. Luther found 8 expected anchors among 9 links and abstained twice. Elberfelder found 6 among 8 links and abstained four times. In Genesis 34.19, for example, *amabat* was linked to *hatte* and *tun*, missing the content words *Lust* and *Gefallen*.

| Main sample | Correct / 37 | Correct in control subset / 34 | Expected with other verses / 34 |
| --- | ---: | ---: | ---: |
| Whole verse | 13 | 12 | 13.447 |
| Linked span | 15 | 14 | 16.572 |
| Span with neighbours | 19 | 18 | 13.658 |

Luther supplied 40 links and Elberfelder 42 among 49 eligible cases. Only 37 had both, including 20 for *amo*. The secondary sample had both links for 8 of 16 cases, all *saltus* with the same provisional meaning. Whole verses scored 8/8 and each shorter view scored 5/8. Substituting another verse yielded identical expected counts there. Neighbouring words look promising for review, but both the omissions and the small, skewed sample limit the conclusions. The serving path remains unchanged.

## Alignment with morphology

The [optional Folio export](https://github.com/CrispStrobe/CrispFolio/blob/main/tool/GEORGES.md#optional-latin-and-german-morphology) uses unambiguous WORDS lemmas and German form families. Run the two word-link commands above with morph-links.json as the last positional argument. The same models, references, score thresholds and provisional labels produced these [results](georges_morphology_results.json).

| Lexical anchors | Default | With morphology |
| --- | ---: | ---: |
| Luther | 8 correct, 1 wrong, 2 abstentions | 10 correct, 0 wrong, 1 abstention |
| Elberfelder | 6 correct, 2 wrong, 4 abstentions | 10 correct, 1 wrong, 1 abstention |

A span containing the expected token counts as correct even if it includes an extra word. The 23 checks come from 12 passages and share vocabulary. They measure anchor recovery only.

The main sample supplied paired links in 35/49 cases, down from 37. The additional noun sample rose from 8/16 to 15/16. Eligible subsets differ across runs. Among the 35 main cases the German mean matched 12 provisional senses for whole verses, 17 for aligned tokens and 19 for the short window. Among 33 with same-lemma controls the short window matched 18 versus an expected 14.4 after substitution. Among the 15 additional noun cases it matched 10, exactly the substitution expectation. Keep morphology optional and avoid automatic dictionary choices.

## Inspecting model evidence

For an accepted reviewed suggestion the local helper returns an optional model_examples list with two distinct examples from the winning sense. Each carries its sense ID, normalized input text and cosine similarity to the user's target occurrence. The inputs may include synthetically completed dictionary fragments. Consult the scan for the printed wording. Cosines compare example vectors, while the separate margin compares competing senses. Neither is calibrated as a probability.

The reader validates the pair against the returned sense before offering **Why this meaning?**. Expanding it uses the existing response. Older responses and unreviewed OCR suggestions show no examples. This field does not change ranking, thresholds or abstentions.
