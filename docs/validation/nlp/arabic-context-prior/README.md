# Arabic POS with neighboring-word evidence

Adding decimal and closed-class spelling evidence improves PADT by two correct tags. PUD stays at the earlier score. This follow-up learns whether the word immediately before or after a token supports a different POS. It also checks proposals from the strict splitter pass where the preceding selector kept the released tag. [Lexical and decimal comparison](../arabic-lexical-pos/README.md)

## Training and calibration

The context model uses only the permitted teacher-labelled replay training partition. Each entry describes an Arabic center word and one adjacent Arabic word, with the neighbor direction recorded. It requires at least eight labelled examples in both the modern and literary registers. Both registers must select the same most frequent supported tag. The smaller of the two tag proportions gives the entry's reliability. An entry can propose general noun, adjective and verb labels as well as closed-class tags. The two sides must agree when both supply a proposal.

The strict splitter pass supplies a separate alternative. The setup regenerates its cutoff-only GGUF and checks it against the earlier fit. The ranker counts native votes among the ordinary, affix, cautious, strict and contextual paths. Cutoffs and vote requirements are selected on two Hindawi development works and the modern replay sample, using up to 800 sentences per fold. The exact normalized modern calibration sentences are excluded from the new counts. The parent tagger has already seen that replay material.

The context gate is chosen first. The strict gate then considers words left untouched by the context gate. Each gate must be nonnegative on all three calibration folds and add at least one correct tag in total. The selection maximizes the worst-fold gain, followed by total gain, fewer losses and stricter thresholds. The two gates preserve the earlier selector's changes and protect X, PROPN, PUNCT and SYM in both directions. All comparisons retain the native token positions.

## Evaluation

The threshold and context table are sealed before PADT or PUD scoring. The fit checks and reproduces the lexical and decimal control counts on both complete and overlap-screened inputs. The joint comparison checks gains against the earlier two-stage selector on both views of both treebanks. Raw span-and-tag F1, Al-Ansari passages and the separately licensed reviewed IAHLT morphology panel are reported independently. [Earlier two-stage selector](../arabic-dual-pos/README.md) · [IAHLT source and agreed-label projection](../arabic-name-candidates/README.md#sources-and-splits)

The fit retains 620 context entries. Neither the context gate nor the strict splitter gate meets all three calibration requirements. With both gates inactive, PADT matches the lexical control at 22,348 of 23,537 and PUD matches it at 16,445 of 20,747. Raw span-and-tag F1 remains 94.915% and 62.285%, respectively. The Al-Ansari and reviewed IAHLT transfer results also match the lexical control. All three native checks passed on Colab CPU. [Sealed fit](fit.json) · [Held-out scores](scores.json)

## Reproduce

Use the verified earlier Arabic model files, the allowable replay and the pinned Al-Ansari ZIP. Stage the three lexical experiment receipts as `ar.lexical-pos-fit.json`, `ar.lexical-pos-scores.json` and `ar.lexical-pos-evidence.json`. [Lexical receipt and input instructions](../arabic-lexical-pos/README.md#reproduce)

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m pip install gguf==0.17.1 scipy
cmake -S tools/arabic_nlp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target eval-crisp-ar test-crisp-ar test-crisp-tree test-classical
ctest --test-dir build --output-on-failure -R 'crisp-ar-(contract|tree|classical)$'
python tools/nlp/arabic_context_prior.py
seal=$(sha256sum ar.context-prior-fit.json | cut -d ' ' -f 1)
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/arabic_context_prior.py --evaluate-seal "$seal" --audit-archive arabic-audit.zip
```
