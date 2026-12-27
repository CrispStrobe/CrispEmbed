# Training CrispArabic v2

The GGUF models cover part-of-speech tagging, dependency scoring and token entity labels. Camel Morph, Ichkil and external encoders remain separate resources. The v1 fixtures and their pinned URLs stay available for regression tests.

## Data and attribution

* [MASAQ v3](https://doi.org/10.17632/9yvrzxktmr.3), Majdi Sawalha, Sane Yagi, Faisal Alshargi, Bassam Hammo and Abdallah Alshdaifat, 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source credits [Tanzil](https://tanzil.net/), © 2007–2021 Tanzil Project, [CC BY 3.0 with a verbatim-text notice](https://tanzil.net/docs/Text_License). Keep the source intact. No Qurʾan text ships with these models. Group segments by word ID within each verse. Map supported stem categories to coarse POS and mask the rest. Skip examples with embedded whitespace inside word fields. A stem category can differ from a contextual syntactic tag.
* [Hadith for LaTeX](https://ctan.org/pkg/hadith), public domain. The same source used in CrispFolio supplies Bukhārī, Muslim, Abū Dāwūd, Tirmidhī, Nasāʾī, Ibn Mājah and Mālik. Sample up to 2,600 clauses per collection. Reserve Bukhārī chapters 1, 5 and 27 and Mālik chapters 1, 14 and 58 entirely for CrispFolio.
* Public-domain editions from Bibliotheca Alexandrina via the Internet Archive. Run fresh OCR on al-Ghazālī’s [Miʿyār al-ʿilm](https://archive.org/details/AAlexandrina-141230), al-Bayḍāwī’s [Ṭawāliʿ al-anwār](https://archive.org/details/AAlexandrina-188001) and Muḥammad ʿAbduh’s [Risālat al-tawḥīd](https://archive.org/details/AAlexandrina-193574). Use scan pages 26–115 for the first book and 16–115 for the others. Break at OCR confidence below 65. Retain groups of at least five tokens. OCR errors and incomplete sentences remain.
* [Tatoeba contributors](https://tatoeba.org/en/downloads), Arabic detailed export, [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/). Select attributed sentences of 5–45 tokens without Latin letters. Preserve author and sentence ID in the source snapshot.
* [Arabic IAHLT NER](https://huggingface.co/datasets/HebArabNlpProject/arabic-iahlt-NER), Israeli Association of Human Language Technologies, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Project overlapping annotations to tokens, taking the longest supported span first. Merge GPE into LOC and keep PER and ORG. Other categories map to O. Only the entity loss applies to these examples.
* [Stanford Stanza Arabic](https://huggingface.co/stanfordnlp/stanza-ar), Apache 2.0. Use the pretrained models to label pretokenized sentences outside IAHLT. The teacher supplies dependencies and entities, plus POS outside MASAQ. Its annotations can carry modern Arabic biases and errors on Classical Arabic. No teacher tensors are copied.

CrispFolio’s 1,002 held-out vocalization readings supply no dependency supervision. They stay outside fitting and checkpoint selection. The digital OpenITI editions, WikiANN and the PADT training and development splits are excluded. The optional [UD Arabic PADT test set](https://universaldependencies.org/treebanks/ar_padt/index.html), CC BY-NC-SA 3.0, is a separate evaluation input only.

## Splits and interpretation

Assign whole surahs, hadith chapters or OCR pages by their number modulo ten. Remainder 0 is test and 1 is development. Apply the same rule to Tatoeba sentence IDs. Follow IAHLT’s official splits. Drop exact duplicate normalized sequences, preferring test to development to training within each source group. IAHLT takes priority over other sources in the final merge. Paraphrases, repeated passages and related chains of transmission can cross these boundaries. Page splits test other pages of the same book.

Use the native decoder with supplied token boundaries for evaluation. Report MASAQ stem POS accuracy and IAHLT token micro-F1 over the three non-O classes separately. PADT collapses multiword tokens and masks dependents with multiple external attachments. UAS counts correct heads including the root. LAS also requires the correct coarse relation, with unsupported relations mapped to other. This is a surface-token benchmark with punctuation, distinct from official UD evaluation. Other dependency scores measure teacher agreement. Do not interpret aggregate scores across different annotation sources as gold performance.

## Reproduction on a hosted machine

Use a CrispEmbed checkout with the v2 runtime, the training tools and the pinned ggml submodule. Set `checkout` to its absolute path. The training scripts expect an empty working directory outside the checkout. Install PyTorch with CUDA, gguf 0.17.1, stanza 1.11.0, requests, Poppler and Tesseract with Arabic data. The measured environment used Tesseract 5.3.4 and Poppler 24.02.0. Keep downloaded data and intermediates private. Upstream exports can rotate. The scripts reject changed hashes, so retain snapshots for exact reruns.

```sh
export OMP_NUM_THREADS=1
tools="$checkout/tools/arabic_nlp"
cmake -S "$tools" -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target crisp-ar test-crisp-ar test-crisp-tree eval-crisp-ar crispembed-diff-arabic crispembed-quantize
ctest --test-dir build --output-on-failure
python -c 'import stanza; stanza.download("ar", package="default_fast")'
python "$tools/fetch_corpora.py"
bash "$tools/ocr.sh"
python "$tools/corpus.py"
python "$tools/supplement.py"
python "$tools/fit.py" combined.jsonl fitted
python "$tools/fit.py" combined.jsonl tuned --sizes md lg --lr 0.0015
python "$tools/select_runs.py" selected fitted tuned
python "$tools/sweep.py" build selected results
python "$tools/eval_ar.py" build/eval-crisp-ar combined.jsonl metrics.json results/*.gguf
```

For the separate PADT evaluation, obtain [the pinned test file](https://raw.githubusercontent.com/UniversalDependencies/UD_Arabic-PADT/30c8a6fc7f16adee5b2986632d3786b56aef2e6c/ar_padt-ud-test.conllu) as `ar_padt-ud-test.conllu` under its terms. Run `python "$tools/../nlp/prepare_ud.py" eval padt . padt.jsonl` and use this file as the evaluation input, or append it to a copy of the test data after training.

## Model and precision

Each token uses ten hashed feature slots in a 32,768-row table, including an affine term, word, neighbors and up to three prefix and suffix lengths. Missing affixes use the affine row. A learned projection mixes adjacent token states, replicating sentence edges. Three classifiers share this representation. Arc scores combine a bilinear projection and a learned signed-distance bias clipped to ±32. A single-root greedy decoder prevents cycles.

Fit widths 32, 96 and 192 independently with AdamW and a cosine learning-rate schedule. Stop after two epochs without improvement in summed dev cross entropy, up to ten epochs. Compare initial learning rates 0.004 and 0.0015 for medium and large using the same development criterion. Small uses 0.004. Save only the best checkpoint. The GGUF records the digest of the training and development lines.

The conversion sweep compares PyTorch with five native stages on the existing 36-sentence panel. This measures numeric fidelity. It is independent of task evaluation. The embedding row widths support Q4_0 and Q8_0 blocks. Q4_K requires 256 values per row. Try all F16 protection combinations for the mixer, label and arc matrices, leaving both biases F32. Reject conversions below the minimum output cosine and prefer more exactly matching decoded tokens, then smaller size.

## Arabic v3 entity calibration

The [IAHLT comparison](validation/nlp/arabic-registers/README.md) reuses the v2 entity head in the continued Arabic v3 file. The decoder applies validation thresholds for each predicted type and POS group. On the official test, token F1 rose from 80.03% to 81.61% while precision fell from 86.91% to 83.66%. Older Arabic v1 and v2 files keep their original decisions.
