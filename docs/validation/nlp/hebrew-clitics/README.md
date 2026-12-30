# Biblical Hebrew clitics and part of speech

This optional CrispNLP model learns where Biblical Hebrew written words split and how to tag their literal components. It preserves the original letters, vowel points and cantillation. Its neural classifier and learned splitter run in C++ with GGML. The model also includes the released STEPBible proper-name dictionary.

Use **Biblical Hebrew (clitics)** in the [sentence explorer](https://crispstrobe.github.io/CrispEmbed/nlp/#he-biblical-clitics), CrispFolio and CrispOffice. Native JSON includes a `segment_pos` array parallel to `segments` on words with a literal split. A segment’s start and end follow from the UTF-8 byte lengths of the preceding pieces. Word positions and dependency heads still refer to the written words.

```sh
crispembed --nlp he nlp-he-v3-biblical-clitics 'וַיְהִ֗י וְלֹא שָׁמַע אֶל דְּבַר יְהוָה'
```

## Accuracy

| Panel | Spelling | Word targets | Previous word POS | Clitic model word POS | Previous split F1 | Clitic model split F1 | Previous joint F1 | Clitic model joint F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Five held-out books | Pointed | 12,037 | 93.68% | 94.77% | 2.00% | 96.60% | 35.10% | 93.63% |
| Five held-out books | Bare | 12,037 | 90.97% | 92.27% | 83.35% | 94.44% | 54.38% | 90.34% |
| Screened Judges and Malachi | Pointed | 9,889 | 95.90% | 96.34% | 2.08% | 97.34% | 37.23% | 95.44% |
| Screened Judges and Malachi | Bare | 9,889 | 93.67% | 94.21% | 83.78% | 96.39% | 56.34% | 93.20% |

The earlier expanded checkpoint forms the baseline. The word metric uses the same expanded POS projection and supplied word boundaries. Split F1 measures internal cut positions in raw text. Joint component F1 requires exact UTF-8 spans and matching POS. Joint F1 covers words with complete source component labels. The held-out panel covers Esther, Jonah, Song of Songs, Amos and Nehemiah. Judges and Malachi pass the prior exact-overlap screen. Ruth supplies development data.

The [matched POS control](word-native.json) used the same new splitter, initialization and word-level targets. Its joint F1 on five held-out books was 66.77% pointed and 64.43% bare. Component supervision raised those figures to 93.63% and 90.34%. This is a Biblical model. The same test of modern Hebrew broad POS against the expanded Biblical checkpoint gave iahlt-knesset 91.59% → 90.08% and he_htb 82.45% → 81.28%.

The [cantillation benchmark](accents.json) checks 5,028 word spans and 7,571 component spans against the pointed versions of the same words. The POS and offsets match after mapping the original accents back onto the segments. Q8 shares all 45 reference decisions with F32. The learned split table, head and bias stay in F32. The syntax mixer, arc projection and label projection remain in F32 for native and WebAssembly agreement. The [backend comparison](backend.json) records the first differences with an all-Q8 export and the isolated precision changes. The [full-precision and Q8 receipts](f32-native.json) and [released scores](native.json) record the small score changes over the complete test panels.

## Q4 cross-check

The 8.57 MB Q4 test also matches all 45 reference POS decisions. Across the complete five-book panel, pointed word POS is 94.73% and bare word POS is 92.17%. Its joint component POS F1 is 93.58% pointed and 90.29% bare. The release uses the stronger Q8 export. [Q4 full-panel scores](q4-native.json) · [Precision comparison](q4-parity.json)

## Training-form prior

A separate experiment added a smoothed POS prior estimated from exact written forms in the training books. It tuned the minimum count and weight on Ruth. The selected minimum is 2 with log-count weight 2.4. It adds 13 correct pointed and 10 correct bare tags across the 12,037 targets in five held-out books. The pointed result remains below 95%. The released checkpoint uses the benchmarked neural model and its measured name-dictionary rule. [Per-book results and development grid](word-prior.json)

## Training and credits

The splitter learns from literal morphological units in the same 31 training books as the expanded checkpoint. The source projection yields 203,838 aligned training words, including 84,211 with multiple components. Splitter training uses the 12,032 bare and pointed verse views whose component boundaries all align. POS keeps the original 230,184 written words and adds component loss on exact predicted alignments. It continues the expanded GGUF for six epochs with screened modern Hebrew replay. The combined Ruth word score selects epoch 6. Aramaic rows and uncertain morphology labels are excluded from the respective supervision.

The morphological annotations are from [MACULA Hebrew](https://github.com/Clear-Bible/macula-hebrew/tree/47db250bd55d0d8577f2a94fba114ef16c35b23c/WLC/lowfat), © Biblica, Inc. and the Open Scriptures Hebrew Bible contributors, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The Westminster Leningrad Codex text is public domain. The [Open Scriptures Hebrew morphology documentation](https://hb.openscriptures.org/parsing/HebrewMorphologyCodes.html) defines the source categories. [Replay provenance](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/validation/nlp/distilled/README.md)

The proper-name lexicon uses TBESH headwords and grammatical labels, omitting definitions and verse references. The source is [STEPBible.org](https://www.stepbible.org/) and Tyndale House Cambridge under CC BY 4.0. [Source data](https://github.com/STEPBible/STEPBible-Data/tree/5de0a47f35f0fc13dfe1430d104e5db8a4285f9c/Lexicons)

## Reproduction

Follow the [expanded model setup](../hebrew-expanded/README.md#reproduction) for the permitted modern replay, syntax GGUF, pinned MACULA archive and native tools. Place the published expanded and name-dictionary GGUFs at `baseline/expanded.gguf` and `baseline/names.gguf`. The new source projection checks the previous expanded partition hashes before writing the literal components.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=1
python tools/nlp/hebrew_clitic_source.py
python tools/nlp/train_split.py he.clitics-splitter.jsonl he.clitics-split.pt --epochs 12 --affix --seed 291234
python tools/nlp/hebrew_clitic_fit.py clitics word
for arm in clitics word; do
    python tools/nlp/export_v3.py he he_v2_md-f32.gguf "$arm/he-f32.gguf" \
        --compact "$arm/final.pt" --split he.clitics-split.pt
    build/crispembed-quantize "$arm/he-f32.gguf" "$arm/he-q8.gguf" q8_0 \
        --tensor-type mixer.weight=f32 --tensor-type arc.weight=f32 --tensor-type labels.weight=f32
    python tools/nlp/pos_parity.py build/eval-crisp-ar he "$arm/parity.json" \
        "$arm"/he-{f32,q8}.gguf --compact "$arm/final.pt" \
        --split he.clitics-split.pt --diff build/crispembed-diff-arabic
    python tools/nlp/hebrew_expanded_pack.py "$arm/he-q8.gguf" baseline/names.gguf \
        "$arm/release.gguf" "$arm/pack.json"
done
python tools/nlp/hebrew_clitic_eval.py baseline/expanded.gguf baseline/native.json
python tools/nlp/hebrew_clitic_eval.py clitics/release.gguf clitics/native.json
python tools/nlp/hebrew_clitic_accents.py build/eval-crisp-ar clitics/release.gguf clitics/accents.json
```

The published runtime enables name calibration and cantillation handling for the measured POS digest. A new fit creates its own digest. The matched control used its measured digest in the benchmark build. See `pack.json` for the published file and `SHA256SUMS` for the download check.

## Partial-alignment experiment

The original splitter used verse views in which every written word has aligned components. The partial projection retains words with uncertain alignment as context. Only words with a component target contribute to splitter training or scoring. Ruth has 2,234 aligned positions across both spellings in this projection, compared with 276 positions in the original splitter development panel. [Corpus counts](source.json) · [Original splitter receipt](splitter.json)

```sh
python tools/nlp/hebrew_partial_split.py prepare he.partial.jsonl he.partial-source.json
python tools/nlp/train_split.py he.partial.jsonl he.partial.pt --epochs 12 --affix --seed 291234
python tools/nlp/hebrew_partial_split.py pack he_v3_biblical-clitics-q8_0.gguf \
    he.partial.pt he.partial-candidate.gguf partial-pack.json
python tools/nlp/hebrew_clitic_eval.py he_v3_biblical-clitics-q8_0.gguf he.partial-baseline.json
python tools/nlp/hebrew_clitic_eval.py he.partial-candidate.gguf he.partial-native.json
```

The candidate export verifies that all POS and syntax tensors match the released checkpoint byte for byte. The full-panel report measures the effect of replacing the splitter.

The fit used 405,776 learnable targets within the 460,308 training positions. Ruth selected epoch 11 with 2,188 exact decisions over 2,234 aligned positions, including the representative choice.

| Five held-out books | Released boundary F1 | Partial boundary F1 | Released component POS F1 | Partial component POS F1 | Released word POS | Partial word POS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pointed | 96.60% | 97.36% | 93.63% | 94.28% | 94.77% | 94.75% |
| Bare | 94.44% | 95.63% | 90.34% | 91.29% | 92.27% | 92.21% |

Across 12,037 held-out targets per spelling, the word POS comparison corrects 35 and breaks 38 pointed decisions. It corrects 84 and breaks 91 bare decisions. The paired 95% sentence-bootstrap intervals span zero for both comparisons. On screened Judges and Malachi, the new splitter improves word POS from 96.34% to 96.47% pointed and from 94.21% to 94.54% bare. [Projection, export, native offsets and paired results](partial-validation.json)

The matched POS-head refit uses 11,435 verse views where the split or representative changes. Both arms freeze the character and sentence encoders and train on the same verses with 2,400 modern replay views. The refitted partial splitter reaches 94.66% pointed and 92.06% bare word POS on the five books. The refitted original splitter reaches 94.63% and 91.98%, respectively. A separate name-dictionary rule based on the predicted representative adds six correct pointed decisions and loses one bare decision with the frozen partial tagger. Ruth selects its four-point margin. [Head fits and name-calibration grid](partial-validation.json)

The paired spelling fit continues the full tagger on 12,000 training verse pairs. In 8,306 pairs, the new splitter changes at least one spelling. The teacher arm adds a loss on 150,107 bare word positions where the frozen pointed teacher agrees with the training label. The matched control uses the same verses, partial splitter, starting checkpoint, component labels and modern replay with the hard-label loss. Ruth selects epoch 1 for the control and epoch 2 for the teacher.

| Five held-out books | Pointed word POS | Bare word POS | Pointed component POS F1 | Bare component POS F1 |
| --- | ---: | ---: | ---: | ---: |
| Matched control | 94.78% | 92.25% | 94.27% | 91.38% |
| Pointed teacher | 94.72% | 92.19% | 94.24% | 91.32% |

Both Q8 exports match the F32 reference on the 45-word precision panel and pass the cantillation span check. The paired spelling fit falls short of 95% held-out word POS. [Fit, modern controls and native receipts](partial-validation.json)

To reproduce the paired fit, place the released GGUF at `released.gguf`, the released clitic POS training checkpoint at `final.pt`, and the original splitter checkpoint at `he.clitics-split.pt`. Run the partial projection and splitter experiment above first. Then run `python tools/nlp/hebrew_paired_spelling_fit.py` on a CUDA worker. The two output directories contain POS checkpoints for export with `he.partial.pt`.

Re-run the training-form prior after preparing the source projection. Use the published GGUF as input.

```sh
python tools/nlp/hebrew_clitic_prior.py he_v3_biblical-clitics-q8_0.gguf word-prior.json
```

## Spelling backoff and morphology supervision

The released word encoder uses an unknown embedding when a pointed component is absent from its vocabulary. The experimental C++ patch keeps the component's original character input and looks for the same consonants in the known bare word rows. Ruth selects full replacement of the unknown row for both the original and partial splitters. On the released splitter, 97 pointed decisions improve and 81 regress on the five held-out books. The 95% paired sentence-bootstrap interval is −0.08 to +0.34 percentage points. Among the 1,096 held-out pointed tokens whose bare spelling occurs in training and whose pointed form is unseen, the number of correct tags rises from 912 to 917. Both backoff packs preserve every tensor's type, shape and payload bytes. The released-model backoff passes the cantillation span check. [Development grid, paired results and native validation](oov-backoff.json)

A second diagnostic combines the backoff with training-book tag counts. Ruth selects the exact-form log-count weights of 1.2 for pointed input and 2.4 for bare input. On pointed forms without exact counts, it selects a weight of 0.3 for counts of the bare spelling. Each active prior requires at least two observations. The prior preserves the backoff model's proper-name decisions. [Settings and paired results](combined-backoff.json)

| Five held-out books | Pointed word POS | Bare word POS |
| --- | ---: | ---: |
| Released | 94.77% | 92.27% |
| Native bare-spelling backoff | 94.91% | 92.27% |
| Backoff and training-form prior | 94.97% | 92.35% |

The combined diagnostic adds 24 correct pointed tags and 10 correct bare tags across 12,037 targets per spelling. The 95% paired sentence-bootstrap intervals are −0.02 to +0.42 points for pointed and −0.12 to +0.28 for bare. It falls four correct tags short of 95% pointed. On screened Judges and Malachi, it reaches 96.54% pointed and 94.30% bare.

A separate paired fit uses 12,000 training verses, including 8,500 with rare bare nouns, proper nouns or verbs, and the same 2,400 permissive modern replay views in both arms. One arm adds a training-only head for 113 MACULA component morphology labels. It contributes loss only when the predicted literal pieces match the source pieces. Training uses 386,865 such labels from the selected bare and pointed views. Both arms use the partial splitter, the same word and component POS losses, and the same rare-word masking. Ruth selects epoch 2 in both arms.

| Five held-out books | Pointed word POS | Bare word POS | Pointed component POS F1 | Bare component POS F1 |
| --- | ---: | ---: | ---: | ---: |
| Matched control | 94.85% | 92.06% | 94.28% | 91.30% |
| Auxiliary morphology | 94.66% | 92.12% | 94.20% | 91.39% |

Both Q8 exports match all 45 F32 reference tags and pass the native cantillation offset check. The quantization command retains the syntax mixer, arc and label projections in F32. The split tensors also remain in F32. The GGUFs use measured POS digests in the local evaluation build. The morphology head is training-only. [Training, tensor comparisons, modern controls and native receipts](morphology-validation.json)

The shipped models and selectors use the published clitic checkpoint. Future work on bare POS should address the 417 errors on 1,878 bare tokens whose forms are absent from the training-form counts. Public-domain vocalized editions already in CrispFolio can supply spelling supervision for a separate experiment, with quoted biblical passages screened against the held-out books. Their text alone supplies no verified POS tags. The [CrispFolio source inventory](https://github.com/CrispStrobe/CrispFolio/blob/main/docs/SOURCES.md) identifies which editions carry permissive licenses.

### Reproduce these diagnostics

Use the sources, input checkpoints and native build targets from the previous sections. Place the published clitic and name-dictionary GGUFs at `released.gguf` and `baseline/names.gguf`. The masked splitter candidate is `candidate.gguf` with the exact digest in [partial-validation.json](partial-validation.json). Use an isolated checkout on a hosted worker with CUDA for the matched fit.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/hebrew_clitic_source.py --morphology
git apply docs/validation/nlp/hebrew-clitics/oov-backoff.patch
cmake --build build --parallel 2 --target eval-crisp-ar crispembed-quantize crispembed-diff-arabic
python tools/nlp/hebrew_oov_backoff.py
python tools/nlp/hebrew_clitic_eval.py selected-oov-released.gguf oov-native.json
python tools/nlp/hebrew_clitic_accents.py build/eval-crisp-ar selected-oov-released.gguf oov-accents.json
python tools/nlp/hebrew_oov_prior.py
python tools/nlp/hebrew_morphology_fit.py
bash tools/nlp/eval_hebrew_morphology.sh
```

The optional source flag adds separately hashed train and Ruth morphology files. The original word, literal component and splitter projections use the same format and hashes. The evaluation script adds the two candidate POS digests to the isolated native evaluator's allowlist, rebuilds it and records the F32 and Q8 comparison.

## Vowel supervision for bare word POS

This experiment asks whether predicting vowel marks during training helps the compact POS model tag Hebrew without points. A training-only head predicts marks on each consonant from its character representation and its sentence context. The GGUF contains the POS weights and splitter. The vowel head is discarded at export.

The three fits start from the same released POS training checkpoint and use the same partial splitter, 12,000 MACULA training verses, word and literal component labels, modern replay, and optimization schedule. The first fit uses POS losses. The second also predicts observed marks from bare MACULA views. The third adds vowel supervision from the Kaufmann Mishnah. The Mishnah supplies no POS labels. Ruth selects the epoch using twice the bare word score plus the pointed word score.

### Mishnah source and screening

CrispFolio lists the Kaufmann manuscript edition edited by Dan Be'eri. The extractor reads the matching Sefaria exports and verifies each file against the pinned source manifest. All 51 eligible tractates carry `PD` in the export and matched their pinned checksums. They contain 3,648 passages before screening. The experiment excludes Ta’anit and Pirkei Avot because their export license is unknown and keeps the existing ten Mishnah development and test tractates separate. [CrispFolio sources](https://github.com/CrispStrobe/CrispFolio/blob/5d0f41b9c9a2d5aa9a08d8a11927ab6c05a667e8/docs/SOURCES.md) · [Sefaria edition example](https://www.sefaria.org/Mishnah_Peah?tab=versions) · [Pinned export manifest](../../../../tests/results/diacritics/mishnah-sources.json)

The extractor drops editorial annotations, retains literal consonants and vowel marks, and screens normalized text against Ruth, each of the seven Biblical test books, Knesset development and test, and Hebrew HTB test. A matching whole passage or shared five-word run excludes the Mishnah passage. The screen removed two matches. After also dropping 17 passages with too few usable words and one duplicate, 3,628 passages with 159,794 words remain. Of those words, 158,886 have vowel marks. Shorter quotations and spelling variants can survive this screen. Bare words with no source marks contribute no vowel targets.

### Native results

All three fits select epoch 3 on Ruth. The MACULA bare views supply 593,351 aligned consonant targets for vowel prediction. The screened Mishnah adds 641,868 aligned consonant targets. A target records the marks seen on a consonant, including an empty set for an unmarked consonant in a pointed word.

| Five held-out books | Pointed word POS | Bare word POS | Pointed component POS F1 | Bare component POS F1 |
| --- | ---: | ---: | ---: | ---: |
| Published clitic checkpoint | 94.77% | 92.27% | 93.63% | 90.34% |
| Matched POS control | 94.57% | 92.16% | 94.13% | 91.32% |
| MACULA vowel supervision | 94.57% | 92.19% | 94.15% | 91.32% |
| MACULA and Mishnah vowel supervision | 94.58% | 92.22% | 94.15% | 91.33% |

Adding Mishnah to the MACULA vowel fit recovers three correct bare tags and one pointed tag across 12,037 targets per spelling. The combined fit recovers seven correct bare tags compared with its matched POS control. The published checkpoint has six more bare tags and 24 more pointed tags than the combined fit on the same books. Compared with the matched control, the combined fit gains one correct tag on the 1,878 bare tokens whose forms never occur in the training vocabulary counts. The 95% paired sentence-bootstrap interval for the overall bare gain is −0.03 to +0.15 percentage points. On screened Judges and Malachi the combined fit gains 33 correct bare tags over the published checkpoint, and the matched control gains 34. The published checkpoint remains the release. [Training, source, full test panels and modern controls](vowel-validation.json) · [Paired comparisons and form counts](vowel-paired.json)

All three Q8 exports match the 45 reference POS decisions and pass native cantillation offset checks over 5,028 words. `crispembed-diff` measures the intermediate POS logits against the full-precision reference. The learned split table, head and bias and the syntax mixer, arc and label projections are F32 in all three Q8 files. The [validation receipt](vowel-validation.json) records the tensor types and file digests.

### Reproduce the fit

Use the same inputs and hosted build targets as for the partial-alignment and morphology comparisons. Place the released clitic GGUF at `released.gguf`, its original POS training checkpoint at `final.pt`, and the partial splitter at `he.partial.pt`. The evaluator also uses the full-precision Hebrew syntax GGUF at `he_v2_md-f32.gguf`.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/hebrew_clitic_source.py
python tools/nlp/hebrew_vowel_source.py
python tools/nlp/hebrew_vowel_fit.py
bash tools/nlp/eval_hebrew_morphology.sh vowels
python tools/nlp/hebrew_vowel_compare.py
```

## Manually annotated post-Rabbinic Hebrew

The historical replay experiment adds human POS labels in new written contexts. Rachel Tal, Shlomit Fuchs, Orly Albeck, Elisheva Brauner, Yitzchak Lindenbaum, Ephraim Meiri and Avi Shmidman released the original post-Rabbinic Hebrew corpus under CC BY 4.0. The input is the authors’ August 2025 CoNLL-U snapshot. The subsequent Universal Dependencies distribution lists CC BY-SA 4.0 and is outside this training recipe. [Original paper and license grant](https://aclanthology.org/2025.tlt-1.11.pdf#page=5) · [Pinned authors’ file](https://github.com/ERC-Midrash/UD_Hebrew-PostRab/blob/6642425ebc6e1bff5bf51d57d0c6ae124a6aabb3/he_postrab-ud.conllu) · [UD license](https://universaldependencies.org/treebanks/he_postrab/index.html)

Use the identified works *Igeret Orhot Olam*, *Sefer HaChinuch* and *Shulchan Arukh* for replay. Reserve *Rashi on the Torah* and *Sefer Maharil* for evaluation. The extractor drops the 95 passages grouped under the miscellaneous source label. It checks normalized whole passages and four-word sequences against the Biblical and modern POS inputs. The screen also uses the complete Judges and Malachi books and excludes historical replay passages that overlap the reserved works. Shorter quotations and orthographic variants can survive this screen.

The retained training set has 85 passages, 1,921 written words and 1,164 noun, verb or proper-name targets. The reserved works contribute 112 passages and 1,353 written words. The source projection uses the single dependency head external to a multiword token as its written-word label. Component labels require exact literal decomposition. The trainer projects AUX to VERB for the Biblical tagger and preserves the original historical tags for evaluation.

### Matched training

All three fits use the same released POS training weights, partial splitter, 12,000 Biblical verse pairs and 2,400 modern replay examples. The first uses that shared training data. The second adds 85 bare Biblical verses picked from the unused training verses by written length, totalling 1,753 words. The third adds the 85 screened historical passages. The additional replay batches use the same schedule and loss weight 0.25. Ruth selects checkpoints with twice the bare word score plus the pointed word score. The five Biblical held-out books and the two reserved historical works supply separate native checks.

### Native results

Ruth selects epochs 3, 4 and 2 for the shared-data fit, extra Biblical fit and historical fit, respectively. The historical replay supplies 745 POS targets for bare forms absent from the Biblical training counts. These include 346 nouns, 273 verbs and 10 proper names.

| Model | Five Biblical books, pointed | Five Biblical books, bare | Rashi and Maharil, original POS |
| --- | ---: | ---: | ---: |
| Published clitic checkpoint | 94.77% | 92.27% | 70.73% |
| Shared-data fit | 94.61% | 92.16% | 70.65% |
| Extra Biblical replay | 94.60% | 92.18% | 70.65% |
| Extra post-Rabbinic replay | 94.45% | 92.02% | 73.02% |

On the 1,223 scored historical words, the post-Rabbinic fit adds 28 correct tags over the published model. The paired 95% sentence-bootstrap interval is +0.90 to +3.85 percentage points. Rashi contributes 21 recovered tags and Maharil contributes seven. With AUX mapped to VERB, the historical score rises from 72.04% to 74.16%. [Historical panels, original and mapped tags](historical-validation.json)

On the five Biblical books, the same fit loses 39 pointed tags and 30 bare tags against the published model across 12,037 targets per spelling. Correct bare tags on the 1,878 unseen forms fall from 1,461 to 1,456. On screened Judges and Malachi, the fit gains 42 bare tags and reaches 94.63%. The published checkpoint remains the release. [Paired Biblical comparisons](historical-paired.json)

All three Q8 files match 45 of 45 F32 reference decisions and pass the cantillation offset checks over 5,028 words. The split table, head and bias and the syntax mixer, arc and label projections are F32. [Quantization, tensor types and modern controls](historical-validation.json)

### Reproduce the historical comparison

Use the input checkpoints and hosted build targets from the previous section. The extraction also reads the pinned MACULA archive and modern source files used to produce the clitic data.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/hebrew_clitic_source.py
python tools/nlp/hebrew_historical_source.py
python tools/nlp/hebrew_historical_fit.py
bash tools/nlp/eval_hebrew_morphology.sh historical
python tools/nlp/hebrew_historical_eval.py
```


## Historical Hebrew specialist and splitter ablation

The default Hebrew model provides a stronger starting point for the historical panel. It uses the modern Hebrew compact POS checkpoint and preserves AUX as a separate label. For specialist development, reserve all 12 Sefer HaChinuch passages from the previous historical replay. This leaves 73 training passages with 1,517 written-word POS targets. Rashi and Sefer Maharil retain their original 1,223 scored targets. The modern control uses 983 screened sentences from the CC BY 4.0 Knesset training partition. [Source, split and training receipts](historical-specialist.json)

Adapt the modern splitter from the literal training alignments and use Sefer HaChinuch for selection. The tested adaptation introduces zero edit classes and selects epoch 3. It improves exact segments and representatives from 187 to 190 of 206 annotated development words. On the two historical test works, it improves from 962 to 975 of 1,057. The inherited Biblical splitter reaches 923 there.

Three POS continuations use the selected splitter and the same modern replay. The matched control receives extra modern supervision. The gold fit receives the original historical POS tags. The lexical fit also learns 69 word embeddings for forms repeated in its historical training input. Sefer HaChinuch selects the gold fit at epoch 2. A separate teacher-agreement probe for [Sefaria's public-domain Kitzur Shulchan Arukh edition](https://www.sefaria.org/Kitzur_Shulchan_Arukh?tab=versions) reaches 98 of 105 correct labels on Sefer HaChinuch at margin 4. No margin reaches both 95% precision and 75 labels. The silver replay arm stops at that gate.

| POS checkpoint and splitter | Correct of 1,223 | Rashi and Maharil POS |
| --- | ---: | ---: |
| Published Biblical clitic model | 865 | 70.73% |
| Earlier post-Rabbinic replay | 893 | 73.02% |
| Published general Hebrew model | 952 | 77.84% |
| Modern-only matched fit with adapted splitter | 948 | 77.51% |
| Historical gold fit with adapted splitter | 947 | 77.43% |
| Historical gold and lexical fit with adapted splitter | 947 | 77.43% |
| Published general Hebrew weights with adapted splitter | 957 | 78.25% |
| Historical gold weights with the published modern splitter | 937 | 76.61% |

The crossed export replaces only splitter metadata and tensors. All 42 other tensors retain identical types, shapes and bytes. With the published general Hebrew weights, the adapted splitter adds five correct tags. The paired 95% sentence-bootstrap interval is −0.31 to +1.18 percentage points. The result supports continued investigation of segmentation. The published general Hebrew alias is the strongest released choice on this historical panel. The historical gold fit scores 39.18% pointed and 61.49% bare on the five Biblical books using the Biblical tag projection. [Native results and crossed exports](historical-specialist.json)

All three Q8 continuations match 45 of 45 full-precision POS reference decisions. The validation retains the learned split table, head and bias and the syntax mixer, arc and label projections in F32. The complete reference logits, `crispembed-diff` results and file digests are recorded in the historical specialist receipt.

### Reproduce the specialist

Use the previous historical comparison inputs. Place the published general Hebrew GGUF at `modern.gguf`, its F32 POS training checkpoint at `he.soft.pt` and its splitter checkpoint at `he.split.pt`. The latter two digests are recorded in the [distilled model receipt](../distilled/distillation.json). Keep the pinned Hebrew syntax F32 GGUF and the partial Biblical splitter at the previous paths. Fetch the pinned IAHLT Knesset and Hebrew HTB files into `data` with `tools/nlp/fetch_ud.py`.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/hebrew_clitic_source.py
python tools/nlp/hebrew_historical_source.py
python tools/nlp/hebrew_specialist_source.py
python tools/nlp/hebrew_specialist_split.py
python tools/nlp/hebrew_specialist_fit.py
python tools/nlp/hebrew_specialist_silver.py
python tools/nlp/hebrew_specialist_fit.py --silver-only
bash tools/nlp/eval_hebrew_specialist.sh
```

## Held-out historical transfer and sequence decoding

The transfer check uses two panels outside the earlier Rashi, Maharil and Sefer HaChinuch comparisons. The first retains 74 passages and 1,121 written-word POS targets from the miscellaneous section of the original annotated PostRab corpus. The authors identify this section as `MiscCollection`. The second uses Yonah of Gerona’s *Sha’arei Teshuvah* from CrispFolio’s pinned CC0 Sefaria edition. It starts with the first 18 words of paragraphs 1, 4, 7 and 10 in each of four gates. The assistant assigned POS to clear written-word targets before inference, using the lexical representative of attached clitics and leaving ambiguous targets unscored. The labels await independent annotation. [PostRab source and license](https://aclanthology.org/2025.tlt-1.11.pdf#page=5) · [CrispFolio edition inventory](https://github.com/CrispStrobe/CrispFolio/blob/e2b30fe21b478b0e78da64043c2ea4d805dbc104/docs/SOURCES.md#pointed-hebrew-from-sefaria) · [Frozen labels](shaarei-pos-audit.json)

The fixed four-word and exact-passage screen uses the Biblical train and evaluation books, pinned modern replay and treebanks, and the named PostRab passages. The *Sha’arei Teshuvah* audit also screens against the full original PostRab corpus. Screening excluded 21 miscellaneous passages and *Sha’arei Teshuvah* 3:7. The 231 retained *Sha’arei Teshuvah* targets use the same positions and labels with and without vowel points. Both panels are evaluation-only.

The two matched Hebrew fits start from the published general Hebrew POS weights and splitter. They use 983 screened Knesset training sentences and 73 historical training passages. The standard fit predicts each written-word tag from its contextual representation. The sequence fit adds learned start, transition and end weights and trains a linear-chain conditional random field. Its likelihood marginalizes unlabelled written-word positions. Both fits retain the same literal-component loss. Sefer HaChinuch supplies checkpoint selection. The sequence diagnostic uses native C++ Q8 emission logits and a Viterbi decoder, and measures both independent and sequence-decoded tags from the same checkpoint.

| Panel | Targets | Biblical clitics | General Hebrew | General with adapted splitter | Matched standard fit | CRF emissions | CRF decoding |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PostRab miscellaneous | 1,121 | 767 | 834 | 840 | 836 | 837 | 836 |
| *Sha’arei Teshuvah*, bare | 231 | 195 | 200 | 199 | 202 | 202 | 202 |
| *Sha’arei Teshuvah*, pointed, original runtime | 231 | 186 | 86 | 90 | 89 | 90 | 91 |
| Rashi and Maharil | 1,223 | 865 | 952 | 957 | 939 | 940 | 941 |
| Sefer HaChinuch development | 243 | 178 | 196 | 195 | 203 | 204 | 203 |

Counts are correct written-word tags. On the two bare transfer panels, sequence decoding ties the matched standard fit. On Rashi and Maharil it finishes 11 tags behind the published general Hebrew weights. The general model with the adapted splitter gains six tags on the miscellaneous passages and loses one on bare *Sha’arei Teshuvah*. Both continued Q8 fits match all 45 full-precision reference decisions. The learned split parameters and syntax mixer, arc and label projections retain F32. [Native results, confidence intervals, training and quantization](historical-transfer.json)

### Pointed input in general Hebrew

The general Hebrew default now removes Hebrew vowel points and cantillation from its internal splitting and POS input. It applies this transformation to Hebrew tokens for the released general checkpoint identified by its training digest. Returned text, UTF-8 byte offsets and literal segment strings include the source marks.

On the frozen *Sha’arei Teshuvah* audit the published model improves from 86 of 231 (37.23%) to 200 of 231 (86.58%) with the runtime change. The change fixes 123 decisions and breaks nine. The paired 95% sentence-bootstrap interval is +42.42 to +56.52 percentage points. The resulting logits exactly match the original bare input on all 266 words. The previous and updated runtimes give identical POS, dependency and entity outputs on 1,952 bare modern Hebrew words and 5,028 pointed words with the Biblical clitic model. The evaluation also verifies 398 component spans and checks that every non-space source byte is covered. [Runtime verification](historical-transfer.json)

### Remaining historical errors

The current runtime confuses nouns and verbs in 13 of the 31 remaining *Sha’arei Teshuvah* errors and 53 of the 287 errors in the PostRab miscellaneous panel. In the miscellaneous panel it also predicts adjectives for 23 nouns and 13 verbs. A useful next training set would annotate full clauses with noun, adjective and verb ambiguity, including participles and words with attached clitics. Sample several permissively licensed works and split them by work before fitting. Reserve the panels above as transfer checks and use independent historical development labels to select the model.

### Reproduce the transfer check

Use the same historical datasets, published checkpoint files and hosted build targets as for the specialist experiment. Save the verified splitter-only GGUF from the previous ablation at `modern-adapted-split.gguf`; its digest is in that receipt.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/hebrew_historical_transfer.py
python tools/nlp/hebrew_specialist_source.py
python tools/nlp/hebrew_sequence_fit.py
bash tools/nlp/eval_hebrew_transfer.sh
```

Run the transfer measurements using the original runtime at `3c9790bcd0fbec3cc9b9037961810a5b0ee6136b`. After building the current `eval-crisp-ar` and `crisp-ar`, pass the original and updated executables to the normalization check from the same data directory.

```sh
python tools/nlp/hebrew_pointed_defaults.py /path/to/original/eval-crisp-ar \
  build/eval-crisp-ar build/crisp-ar he.pointed-defaults.json
```

## Contextual vowel supervision in historical Hebrew

The vowel trial uses six pinned pointed editions from CrispFolio, including Judah ibn Tibbon’s translation of *Duties of the Heart*, *Mesillat Yesharim*, *Sifrei Devarim* and *Pirkei DeRabbi Eliezer*. Five editions are CC0 and one is in the public domain. The extractor verifies the original bytes, edition and rights labels, then removes editorial markup and keeps passages with at least 75% marked words. It screens exact normalized passages and shared four-word sequences against the earlier Biblical and modern panels, the full original PostRab corpus and the full *Sha’arei Teshuvah* edition. [Edition pins and credits](context-vowel-sources.json)

The screened vowel pool contains 7,906 passages and 151,345 written words. The overlap screen removes 4,443 passages before sampling. The auxiliary labels cover 2,642 ambiguous spellings. Both vowel arms use the same length-bucketed batches in the same order within each seed.

The matched control continues the published general Hebrew weights on the existing annotated POS stream. The vowel arm also learns to recover vowel points from the same bare spelling and its sentence context. It supervises spellings that occur with at least two distinct vowel patterns. The shuffled arm reassigns the patterns among occurrences of the same bare spelling, preserving the spellings and overall label counts. The auxiliary head is used during training. All three arms export the same GGUF architecture and use the standard Hebrew splitter.

The fit selects checkpoints on Sefer HaChinuch and allows up to half a percentage point of loss on Knesset development. The PostRab miscellaneous passages, Rashi and Maharil, and the frozen *Sha’arei Teshuvah* audit are reserved for transfer evaluation.

| Q8 fit | PostRab miscellaneous (1,121) | *Sha’arei Teshuvah* (231) | Rashi and Maharil (1,223) | Knesset (1,848) |
| --- | ---: | ---: | ---: | ---: |
| Published general Hebrew | 834 | 200 | 952 | 1,693 |
| POS only, seed 291243 | 835 | 202 | 939 | 1,686 |
| Contextual vowels, seed 291243 | 835 | 200 | 939 | 1,687 |
| Shuffled vowels, seed 291243 | 835 | 200 | 940 | 1,686 |
| POS only, seed 291244 | 837 | 200 | 943 | 1,691 |
| Contextual vowels, seed 291244 | 835 | 200 | 944 | 1,689 |
| Shuffled vowels, seed 291244 | 836 | 200 | 945 | 1,689 |

The table gives correct written-word tags on bare spellings. Both contextual vowel fits score 200 of 231 (86.58%) on *Sha’arei Teshuvah*, tying the published general model. The real vowels add one tag over the matched control on Rashi and Maharil in the second seed, with a paired 95% sentence-bootstrap interval of −0.17 to +0.38 percentage points. The shuffled arm on that seed tags one more word correctly. The real-vowel fits finish eight to thirteen tags behind the published general model on that panel. The production Hebrew alias stays on the published checkpoint.

All six mixed Q8 exports match 45 of 45 PyTorch reference decisions on the parity panel. Across the four evaluation panels and six exports, the mixed Q8 artifacts agree with the native F32 exports on 26,511 of 26,538 scored decisions (99.90%). [Source counts, both seeds, paired intervals and precision receipts](context-vowel-validation.json)

### Reproduce the contextual vowel trial

Use the historical specialist inputs, the pinned Hebrew F32 training weights and splitter, and the pinned modern treebank splits. Build `eval-crisp-ar`, `crispembed-quantize` and `crispembed-diff-arabic` from `tools/arabic_nlp`.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/hebrew_clitic_source.py
python tools/nlp/hebrew_historical_source.py
python tools/nlp/hebrew_specialist_source.py
python tools/nlp/hebrew_historical_transfer.py
python tools/nlp/hebrew_context_vowel_source.py
python tools/nlp/hebrew_context_vowel_fit.py
bash tools/nlp/eval_hebrew_context_vowels.sh
```

Pass `--device cpu` to fit on a CPU worker. The export keeps the learned splitter parameters and three syntax matrices in F32 and quantizes the other eligible tensors to Q8.

## Segmentation diagnostic with the frozen tagger

The diagnostic asks how much the released Hebrew tagger changes when it receives annotated boundaries and representatives. It makes a second GGUF with the splitter removed and verifies that the POS and syntax tensors retain their original types, dimensions and bytes. The evaluator supplies component strings to the second GGUF and gathers their representative tags. It first requires the reconstructed predictions to match the normal native splitter on every word.

One input uses annotated literal boundaries and takes the component with the greatest character overlap with the original predicted representative. A tie selects the later component. When the prediction rewrites the spelling, this comparison keeps the predicted split. A second input supplies both the annotated boundaries and the annotated representative. Unresolved annotations keep the original model input. The output reports whole-panel and annotated-subset comparisons as well as errors grouped by split agreement.

The frozen Rashi and Maharil panel has 1,223 POS targets. The annotations give literal alignments for 1,057 of them, including 270 written words with multiple components. The diagnostic also uses Sefer HaChinuch, the screened PostRab miscellaneous passages and the pinned Knesset test split.

| Panel | Scored words | Published splitter | No split | Annotated boundaries | Annotated boundaries and representatives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sefer HaChinuch development | 243 | 196 | 159 | 198 | 201 |
| Rashi and Maharil | 1,223 | 952 | 796 | 988 | 999 |
| PostRab miscellaneous | 1,121 | 834 | 715 | 858 | 878 |
| Modern Knesset | 1,848 | 1,693 | 1,486 | 1,723 | 1,733 |

Counts are correct POS tags. Annotated boundaries and representatives add 47 correct tags on Rashi and Maharil, from 77.84% to 81.68%. The paired 95% sentence-bootstrap interval is +2.52 to +5.20 percentage points. The published tagger already has the correct split and representative on 161 of its 271 errors on that panel. Supplying the annotated parts changes tags on surrounding words too. The diagnostic places a limit on the gain observed from segmentation with these frozen weights. [Native results and tensor preservation](split-ceiling.json)

Use the historical transfer inputs and build `eval-crisp-ar` on a hosted worker to run the comparison.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/hebrew_split_ceiling.py
```
