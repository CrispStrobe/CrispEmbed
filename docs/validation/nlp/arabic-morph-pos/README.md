# Candidate morphology for Arabic POS

This comparison uses the released continued Arabic Q8 checkpoint and the [Camel Morph MSA proofing database](../../camel-morph-binary-20261119/README.md) from NYU Abu Dhabi under CC BY 4.0. The database omits the Penn Arabic Treebank probability tables. The standalone C++ analyzer returns candidate morphology with lexical backoff disabled.

Use the same supplied surfaces and 16-tag mask as the [published Arabic comparison](../arabic-split-distillation/README.md). PADT and PUD are evaluation-only. We compare three fixed rules with the general model.

| Rule | When it changes a prediction |
| --- | --- |
| X consensus | The neural model predicts X and every mapped morphology analysis gives the same POS. |
| X constrained | The neural model predicts X. Choose the supported tag with the highest neural score. |
| All constrained | Choose the supported tag with the highest neural score whenever the morphology analysis supplies a complete candidate set. |

All rules retain the neural prediction when the analyzer returns no candidate, a source POS is unmapped, or the model predicts punctuation or a symbol. The results count repairs, new errors and candidate coverage. Candidate coverage for a wrong prediction estimates the number of errors that could be recovered by perfect selection among this recognizer's outputs. That estimate uses gold tags and cannot be used at inference. The test compares POS on supplied token boundaries and leaves raw tokenization, dependency parsing and the public runtime unchanged.

## Hosted results

Kaggle CPU built both standalone tools from [CrispEmbed fac4dc946](https://github.com/CrispStrobe/CrispEmbed/tree/fac4dc9461d4b44a95ab821d2715f4c689dde5ea). The released logits reproduced every native POS decision before the rules were applied.

| Supplied-token panel | Targets | Released Q8 | X consensus | X constrained | All constrained |
| --- | ---: | ---: | ---: | ---: | ---: |
| PADT | 23,537 | 22,310 (94.79%) | 22,045 (93.66%) | 21,665 (92.05%) | 20,071 (85.27%) |
| PUD | 20,747 | 16,430 (79.19%) | 16,978 (81.83%) | 17,142 (82.62%) | 16,213 (78.15%) |

The X-constrained rule repairs 712 PUD tags with zero new errors and repairs 123 PADT tags while introducing 768 errors. The paired sentence-bootstrap intervals for the change are +3.14 to +3.72 percentage points on PUD and −3.12 to −2.38 on PADT. The [aggregate receipt](morph-pos.json) records 10,000 resamples per rule.

Among the released model’s errors, the candidate set contains the reference POS for 2,329 of 4,317 PUD tokens and 569 of 1,227 PADT tokens. Restricting the count to baseline X predictions leaves 1,111 potentially recoverable PUD errors and 139 PADT errors. The reference tag distribution differs sharply across the two inventories. PUD has one X token across its published treebank statistics. PADT uses X for many names and other tokens. [PUD tag statistics](https://universaldependencies.org/treebanks/ar_pud/ar_pud-pos-X.html) · [PADT tag statistics](https://universaldependencies.org/treebanks/ar_padt/ar_padt-pos-X.html)

These fixed rules remain research baselines. Both treebanks have been used in earlier evaluation. No model or threshold was fitted using their labels. The results support an independent review of proper names, foreign items and other X cases before fitting a rule that uses morphology as evidence. The [blind IAHLT panel](../arabic-split-distillation/README.md#modern-arabic-annotation-panel) is available for that review.

## Reproduce

From the repository root, initialize the pinned ggml submodule and build the two standalone tools on a hosted worker.

```sh
git submodule update --init ggml
cmake -S tools/arabic_nlp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 3 --target eval-crisp-ar
cmake -S tools/arabic_morph -B build-morph -DCMAKE_BUILD_TYPE=Release
cmake --build build-morph --parallel 3 --target crispembed-ar-morph-cli
python -m pip install gguf==0.17.1
export PYTHONPATH=tools/nlp:tools/arabic_nlp
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/arabic_morph_pos.py build/eval-crisp-ar \
  build-morph/crispembed-ar-morph ar.gguf ar.cmorph data morph-pos.json
```

Use the [continued Arabic Q8](https://huggingface.co/cstr/CrispNLP-GGUF/resolve/534282385c96b41eda3925255e86c92f7f6634fc/followup/ar_v3_continued-q8_0.gguf) as `ar.gguf` and the [pinned proofing database](https://huggingface.co/cstr/camel-morph-msa-v1.0/resolve/d5364e04af7a40b0c9044ed127606e585be15272/proofing-bin/camel_morph_msa_v1.0.proofing.cmorph) as `ar.cmorph`. The script checks both hashes and reproduces the published control counts before writing aggregate results.
