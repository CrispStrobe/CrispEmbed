# Arabic POS selection with native component evidence

The Cheikho audit found reference tags on alternate components in ten of 30 bare-word errors with the contextual model. Applying a lexical-base rule across all words repaired those ten decisions and lost 474 PADT decisions with the general model. This comparison learns when changing the native surface tag is useful and can also consider alternatives for single-component words. [Cheikho component audit](../cheikho-clitic-projection/README.md)

## Held-out results

| Panel | Scored tags | Released Q8 | Logit selector | Component selector | Candidate ceiling |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hindawi, reserved works | 27,997 | 26,093 | 26,090 | 26,088 | 27,796 |
| PADT | 23,537 | 22,310 | 22,317 | 22,317 | 23,436 |
| PUD | 20,747 | 16,430 | 16,436 | 16,437 | 17,912 |
| Al-Ansari classical, shared spans | 3,380 | 2,478 | 2,478 | 2,478 | |
| Al-Ansari modern, shared spans | 4,006 | 3,284 | 3,283 | 3,283 | |
| Cheikho pilot, original | 86 | 49 | 49 | 49 | |
| Cheikho pilot, vowels removed | 86 | 52 | 52 | 52 | |

The two selectors gain seven correct PADT tags and reach 94.82%, 44 tags short of 95%. The earlier splitter chooser reaches 94.93% on the same supplied-token panel. On the reserved Hindawi works the logit and component selectors lose three and five tags, respectively. [Earlier splitter experiment](../arabic-split-choice/README.md)

Even perfect selection among these proposals reaches only 86.34% on PUD. Reaching 95% there would require at least 1,798 additional words to include the reference tag among the available candidates. The strict splitter alone gains 19 PUD tags, while the component selector gains seven. These results identify candidate generation and independent modern supervision as the priorities for PUD.

Both selectors fix ten PADT decisions and break three, with a paired 95% interval of 0.000 to +0.062 percentage points. The component arm raises raw span-and-tag F1 from 94.75% to 94.77% on PADT and from 62.23% to 62.25% on PUD. On Al-Ansari both selectors fix one classical decision and break one, then each loses one modern decision. Both retain the released model's exact-match counts on Cheikho. The selectors remain experimental. [Sealed fit](fit.json) · [Paired scores and raw spans](scores.json)

The contract, dependency-tree and classical-ranking checks passed on Colab CPU. The native evaluator was built at CrispEmbed `97eb57f1854ec6ca93c606894448b6d93febe4d4` with ggml `1954f130d2ba20a40cd026b321edb61603b67906`. The fit and scores have SHA-256 `b45f9a7e5bc8f58ddc816243dc7b42656cf1ef7dfbf15e3e27e73050bf6670da` and `71dff2261aeffdd625e5dafb4a2bdb37e63d8bae5a1a79f58d5631824902612c`.

## Fit

Each word has up to five distinct alternatives to the released tag. They come from the second and third released logits, the top label from the published contextual Tafsir model, and the top labels from two C++ passes using the released model with a stricter splitter cutoff. The splitter probes raise `split.margin` by 0.5 and 1.5. The script compares every tensor byte against the released GGUF, including the split tables and syntax tensors. Base punctuation and symbol tags stay protected.

For both arms, the features include the base and proposed classes and each model's margin, scores for both tags and whether it preferred the proposal. The component arm also sees the released splitter's component count, literal-split flag, representative position and whether a non-representative component supports either tag. It has no fixed lexical-base override. The two fits use ridge regression on signed changes in correctness. A replacement gets +1 if it repairs a decision, −1 if it breaks one and zero if both tags are wrong.

The only fit labels come from the two permitted Hindawi development works. They are teacher-derived. Both folds exclude shared sentences and five-word fragments against the training partition and the other development work. Each threshold is checked with one whole work held out. We pick the threshold with the most combined gains among thresholds with nonnegative net change in both folds and prefer the stricter threshold at a tie. A model without a qualifying threshold returns the released decision. The final coefficients use both works. The receipt is sealed before the script reads the reserved Hindawi test partition or scores the other panels.

The final fit uses 50,047 proposals across 2,586 sentences. Replacing the released tag would repair 2,776 of those proposals, break 43,724 and leave 3,547 incorrect. Both selectors choose a minimum predicted utility of 0.15. In the two held-work comparisons the logit arm gains 19 and seven tags. The component arm gains 21 and nine.

PADT and PUD use the pinned supplied-token projection and the exact native byte-span check. Al-Ansari uses independent classical and modern passages and folds CCONJ and SCONJ into CONJ. The independent panel excludes passages overlapping permitted training and development texts. Cheikho uses only the 11 published pilot passages. All paired intervals use 10,000 sentence or passage resamples. The oracle counts what a reference-aware choice from the available tags could recover.

## Candidate sources for independent supervision

QuranMorph version 1.0 documents 77,429 manually annotated tokens. The bundled licence names CC BY 4.0, links to CC BY-ND 4.0 and adds a use restriction. The checked licence document has SHA-256 `72574a1b40adef7e8b1687c044c262bf5fedad9c99b16656f6f0ed96fa9ca010`. Keep that version outside the permissive training allowlist while the terms are unresolved. [QuranMorph technical report](https://arxiv.org/abs/2506.18148) · [Bundled licence at the checked revision](https://github.com/taziksh/quran-frequencies/blob/079cdc74cd494ec1b35011363288d80cae047c51/data/quranmorph/license.docx)

Arabella has a public sample interface, and a published study reports 680,000 manually annotated words of MSA. The study offers its converted benchmark by request. A dataset export and its terms are needed before intake. SALMA's CC BY 4.0 Hugging Face record contains no data files. Curras, Baladi and Nabra have publisher-declared CC BY 4.0 and context-level morphosyntax. They are candidates for dialect coverage, with source-file and annotation checks before use. [Arabella corpus](https://joarabella.org/gs.html) · [Benchmark paper](https://www.mdpi.com/2078-2489/17/10/934) · [SALMA release](https://huggingface.co/datasets/SinaLab/SALMA-Arabic_Sense_Annotated_Corpus) · [SinaLab dialect corpus terms](https://sinalab.github.io/currasat/about-en.html)

## Reproduce

Retain the pinned `ar.soft.jsonl` from the Arabic continuation workspace and the [released Q8](../../../../examples/wasm-nlp/models.json) as `baseline/ar.gguf`. The script downloads the contextual release from the pinned manifest. Preserve the [Al-Ansari archive](https://zenodo.org/records/25401656/files/arabic-seg-pos-lemma-eval-corpus-v2.0.zip) as `arabic-audit.zip`.

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m pip install gguf==0.17.1 scipy
cmake -S tools/arabic_nlp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target eval-crisp-ar test-crisp-ar test-crisp-tree test-classical
ctest --test-dir build --output-on-failure -R 'crisp-ar-(contract|tree|classical)$'
python tools/nlp/arabic_pos_evidence.py
seal=$(sha256sum ar.pos-evidence-fit.json | cut -d ' ' -f 1)
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/arabic_pos_evidence.py --evaluate-seal "$seal" --audit-archive arabic-audit.zip
```
