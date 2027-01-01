# Mixed-domain Arabic diacritization candidate

Crisp Tashkeel's shipped GGUF and defaults are unchanged. This source-only recipe keeps the v1 recurrent graph and marks head. It adds input embeddings for Arabic and common sentence punctuation and collapses whitespace with GGUF metadata. Punctuation supplies context and stays out of the training loss. The recipe includes no new corpus or release weights. The synthetic export test below checks alignment and scoring coverage. Native score parity and accuracy on real prose remain open.

## Corpus audit

Supply a local corpus and an attribution ledger with immutable edition identifiers, text checksums, and linked evidence of permission and human vocalization or review. The checker validates the manifest shape and content hashes. The reviewer must verify the licence terms cover both the text and the annotation, the provenance of each transcript or edition, and the identity of authors behind aliases. Only CC BY 4.0 and CC0 1.0 enter this recipe.

| Source | Treatment |
| --- | --- |
| Thaqalayn Arabic editions | Existing experiments pin Arabic-only editions under the published CC BY 4.0 terms. `arabic_sources.json` records al-Kāfī and the existing evaluation works. Treat missing editorial marks as partial and record human review for any candidate input. Keep existing test and control authors held out. [Terms](https://thaqalayn.com/terms) |
| Nahw Arabic Tashkeel Speech | Evaluation-only. The pinned CrispFolio text derivative protects the existing speech control. Human review of recordings supplies context for interpretation and disagreement among the readings. Existing scores apply the speech consensus rule in Crisp Diacritics. [Pinned input](https://github.com/CrispStrobe/crisp-diacritics/blob/eca51fee066d65bfac9ac5b975b65e78211ffba4/experiments/arabic-context/speech-input.json) · [Evaluation](https://github.com/CrispStrobe/crisp-diacritics/blob/eca51fee066d65bfac9ac5b975b65e78211ffba4/experiments/arabic-context/speech.md) |
| Modern MSA | Commission human annotations for first-party CC BY or CC0 prose or for individually verified recent Arabic Wikinews text under CC BY 4.0. Freeze different works and author groups for all three splits before review. Verify source and annotation rights before use. [Wikimedia licence transition](https://meta.wikimedia.org/wiki/Wikinews/License) |
| Published MSA benchmarks | SadeedDiac-25 uses a noncommercial licence. QCRI WikiNews-2024 is a review lead. The paper describes human references and restricted redistribution of its commercial training corpus. The public annotations require a separate release-licence check. [SadeedDiac-25](https://huggingface.co/datasets/Misraj/SadeedDiac-25) · [QCRI paper](https://aclanthology.org/2025.emnlp-main.846/) |

The [CrispFolio dense registry](https://github.com/CrispStrobe/CrispFolio/blob/52c911739ea809db4effea0570f5133ade675854/tool/hq_arabic_dense_supplement.json) provides six modern translations. Directly matching credited names connects Hindawi 60835807, 47360402 and 18528352 by translator, and 47360402 and 72647050 by reviewer. Keep all four together. The other two, 48246418 and 83091497, have separate credits. Preserve the [existing fit, calibration and validation assignments](https://github.com/CrispStrobe/crisp-diacritics/blob/2817583fb9c96b20c20b2f582f4d33cfba2d1bc4/experiments/arabic-context/dense.md). These editions have prior experimental exposure and partial marks. General editorial credit alone does not establish human review of individual vowels.

A usable modern training and validation corpus is still pending. Establishing review and attribution on the intended editions is a separate step from computing their hashes. Automatically generated marks without human review and noncommercial data are outside this recipe.

## Input and commands

Use a JSON manifest with `version: 2` and a `sources` array. Each source supplies `file` (a local JSONL basename), `sha256` (exact bytes), `work` (canonical work ID shared by editions), `authors` (canonical author IDs), `edition`, `attribution`, `source_url`, `licence` (`CC-BY-4.0` or `CC0-1.0`), `licence_url`, `review_method` (`human-vocalized` or `human-reviewed`), `review_url`, `marks` (`full` or `partial`), `domain` (`classical` or `modern-msa`), and `role` (`train`, `dev`, or `test`). All three splits need both domains. Supply explicit `translators`, `editors` and `reviewers` lists, using `[]` only for confirmed absence. Migrate version 1 by reviewing those credits before changing the version. Resolve aliases across all four contributor roles into a single canonical ID per person. Every linked set of works and people must stay in one split, including a translator who reviews another edition. The audit rejects duplicate bare passages within a split and matching normalized passages or eight-word windows across splits and the protected controls.

A JSONL record has `ref`, `text`, and `grammatical_endings`. An ending is a reviewer-supplied zero-based `[word, letter]` pair in the Arabic word stream. Indices count supported base letters and exclude marks, digits, punctuation, and elongation strokes. The final grammatical ending can fall before the last written letter. Use `[]` for rows without tagged endings. This example marks the tanwīn on bāʾ.

```json
{"ref":"example:1","text":"قَرَأَ كِتَابًا.","grammatical_endings":[[1,3]]}
```

Normalize passages into sentence contexts of up to 128 characters after mark removal and whitespace folding. Keep sentence punctuation, divide long excerpts at sentence or clause boundaries, and preserve the original source reference. In partial editions, mask every absent mark, including unmarked letters within marked words. Mask a lone shadda too. It specifies doubling without a vowel. Dagger alif alone provides no vowel label for this head. A supplied shadda plus vowel remains supervised. Training requires both marked examples and known absences from reviewed full editions to supervise the no-mark class.

Place the `test` and `control` CSVs from `arabic_sources.json` and `arabic_extension.json` in `CONTROL_DIR`, using their manifest keys as filenames. Include the four CSVs in [the devotional manifest](../../../../tools/diacritics/train/devotional_sources.json), each named for its work ID (`kamil-al-ziyarat.csv` and `al-kafi-vol-2-book-2.csv` through `al-kafi-vol-2-book-4.csv`). All four original paths have the same basename. The audit verifies the pinned bytes and screens every passage, including rows omitted from the earlier stride sample. This checks text reuse. Review contributors and aliases separately to exclude author overlap with external controls.

Place the pinned Nahw `ar-transcripts.jsonl` there too. The recipe reads that file's `sentence` field for leakage screening. No speech control rows enter the candidate's training or dev set. The audit performs no downloads and needs only Python's standard library.

```sh
python tools/diacritics/train/arabic_candidate.py MANIFEST DATA_DIR CONTROL_DIR audit
python tools/diacritics/train/arabic_candidate.py MANIFEST DATA_DIR CONTROL_DIR train NEW_OUTPUT_DIR
python tools/diacritics/train/arabic_candidate.py MANIFEST DATA_DIR CONTROL_DIR evaluate OUTPUT_DIR NATIVE_LIBRARY \
  --artifact baseline SHIPPED_Q8_GGUF --artifact candidate OUTPUT_DIR/arabic-q8_0.gguf
```

Run training and native evaluation on the designated worker. Compare the same blinded test passages with the shipped weights. Reports give hits and denominators per work and domain for internal letter decisions, documented grammatical endings, and other last letters. Exact-word counts use only fully supervised words from complete editions. A zero denominator records missing evidence. The test command binds the input manifest, reserved controls, and artifact digests. Source changes have no validation bearing on pronunciation or TTS quality.

Before promoting a weight, check native F32 against PyTorch on the same punctuation-bearing ID stream and measure F16 and Q8 decision stability. Verify the held-out internal and grammatical results and run the existing speech and font comparisons separately. The recipe's dev checkpoint selection uses overall label hits. Training still uses the historical fixed-width padded batches, while native text is evaluated at its observed length. Verify native results before relying on parameters chosen using dev scores.

## Check the recipe

Run the standard-library audit tests from the repository root. They use synthetic text in place of the protected controls.

```sh
python tools/diacritics/train/test_arabic_candidate.py
```

On a CPU worker with PyTorch, NumPy, requests, ONNX and gguf installed, also run the existing pilot tests and the synthetic native check. The latter fits one epoch at width 64, exports all three precisions into a temporary directory and scores two synthetic words with punctuation. It checks the reference denominators and bare text. It makes no claim about model quality.

```sh
cmake -S tools/diacritics -B dia-build -DCMAKE_BUILD_TYPE=Release
cmake --build dia-build --parallel 2 --target crispembed-diacritizer
python tools/diacritics/train/test_arabic_candidate_native.py dia-build/libcrispembed-diacritizer.so
```

To include the original pilot’s optional GGUF regression, put the three [pinned pilot files](https://huggingface.co/cstr/CrispTashkeel-GGUF/tree/78e7ed684af9add2dd2b4f2e60e8e5fd0ca88d77) in `pilot/` and use the same build. Without the variable, the four text and scoring checks run and the pilot GGUF check skips.

```sh
(cd pilot && sha256sum -c ../docs/validation/nlp/vowels/SHA256SUMS)
ARABIC_TEST_GGUF=pilot python tools/diacritics/train/test_arabic.py
```
