# Arabic POS adaptation on native splitter output

The [single-pass Arabic splitter](../arabic-single-pass/README.md) improves clitic span and tag F1 on PADT and PUD. It loses two and seven written POS tags against the published Q8. This trial adapts the POS classifier to the distilled splitter's actual expanded tokens.

The native evaluator's `--pos-activations` diagnostic emits the hidden UPOS vectors and logits for all expanded tokens, with one representative index per written word. It uses the same GGML weights, supplied-word mode, and splitter as the ordinary POS evaluator. Before training, compare representative logits with `--logits` and compare the untrained F32 classifier with its analytic output.

## Matched fits

The two arms start with the dequantized release classifier and use identical permissive replay sentences. One arm trains the written POS head on the released splitter's native representations. The other trains on the distilled splitter's representations. Both evaluate with the distilled splitter. The released Q8, original distilled Q8 and untrained F32 export serve as controls.

Training combines written POS labels, a distribution-matching loss against the released written-tag logits, and a retention loss for the distilled splitter's nonrepresentative tags. The two arms use identical sampling, initialization, retention targets and optimization. Words whose released and distilled predictions disagree receive higher supervised weight. The encoder, syntax, NER and distilled splitter stay frozen.

Each arm evaluates three continuation lengths against the same three permissive development groups. A qualifying checkpoint needs positive total written POS gain, zero loss on any group and at least 99% agreement with the distilled model on nonrepresentative tags in every group. Rank the F32, F16 and Q8 classifier exports on decoded native development predictions. Carry the highest-ranked export as a comparison when an arm has no qualifying checkpoint. The two classifier tensors are the only tensors allowed to change. The fit seals both selected exports before evaluation.

The held-out comparison uses full and overlap-screened PADT and PUD written POS and literal span-and-tag F1. QCRI WikiNews and NoorGhateh supply separate clitic checks with their published segmentation conventions. All four sources are evaluation-only.

## Results

| Arm | PADT written POS / 23,537 | PUD written POS / 20,747 | PADT literal span and tag F1 | PUD literal span and tag F1 |
| --- | ---: | ---: | ---: | ---: |
| Published Q8 | 22,310 | 16,430 | 92.799% | 74.268% |
| Distilled splitter, frozen head | 22,308 | 16,423 | 93.640% | 74.823% |
| Distilled splitter, untrained F32 export | 22,310 | 16,424 | 93.647% | 74.828% |
| Head fitted on published splitter activations (F16) | 22,310 | 16,418 | 93.636% | 74.794% |
| Head fitted on distilled splitter activations (Q8) | 22,312 | 16,420 | 93.643% | 74.799% |

The two fits use 67,999 written labels and 13,562 nonrepresentative clitic targets. The released and distilled classifiers disagree on 335 training words. The 34,000-word modern sample has 37 proper-name labels. The F16 arm is the only one to clear the development gate. The Q8 arm gains three development tags in total and loses one on a reserved literary work. [Sealed fit](fit.json)

The fit on distilled activations adds four PADT tags and loses three PUD tags compared with the frozen distilled head. The untrained F32 export alone recovers two PADT and one PUD tags. The best fitted written scores are 94.80% on PADT and 79.14% on PUD. The archived written selector reaches 94.95% and 79.28% on those panels. The ranking holds after overlap screening. Screened WikiNews span and tag F1 is 50.1879% with the frozen distilled head, 50.1785% with the F16 fit and 50.1690% with the Q8 fit. All arms tie at 57.36% coarse span and tag F1 on NoorGhateh. The fitted heads stay experimental. [Full and overlap-screened scores](scores.json) · [Archived written selector](../arabic-contrast-pos/README.md)

Kaggle CPU passed the Arabic contract, classical and dependency tree tests on CrispEmbed `08a5bf2d41664a0e26011eaa4ff0c1a7dbe673d6` with the activation diagnostic applied and ggml `1954f130d2ba20a40cd026b321edb61603b67906`. The diagnostic reproduced every written logit on the 988-word panel for both splitters. The analytic F32 head's maximum absolute error against native logits was 0.00003052. Against its own fitted F32 export, the F16 head kept all 988 choices, with a maximum absolute error of 0.0172. The Q8 head changed two choices, with a maximum absolute error of 0.6538. The quantizer preserved the other 43 tensors byte for byte. [Fit and native precision receipt](fit.json)

The archived PUD selector's two largest confusion pairs involve proper names marked X or NOUN, accounting for 1,647 errors. Prioritize independently reviewed modern sentences with names and ambiguous nouns. The news packet separates contributors across training, development and test. Its annotations still need independent adjudication. [News annotation packet](../arabic-joint-review/README.md) · [Arabic source and review priorities](../../../nlp-source-priorities.md)

## Reproduce

Restore the published Arabic Q8 at `baseline/ar.gguf`, the pinned `ar.soft.jsonl` replay and the verified `distilled-3.pt` splitter from the [single-pass fit](../arabic-single-pass/README.md#reproduce). Save the [WikiNews POS reference](../arabic-wikinews/README.md#reproduce) and [NoorGhateh XML](../arabic-noorghateh/README.md#reproduce) in the working directory. Stage the checksum-pinned PADT and PUD test files in `data` for the offline evaluator.

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install gguf==0.17.1 scipy torch
cmake -S tools/arabic_nlp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target eval-crisp-ar test-crisp-ar test-crisp-tree test-classical \
    crispembed-quantize crispembed-diff-arabic
ctest --test-dir build --output-on-failure -R 'crisp-ar-(contract|tree|classical)$'
python tools/nlp/arabic_native_pos_adapt.py
seal=$(sha256sum ar-native-pos/fit.json | cut -d ' ' -f 1)
python tools/nlp/arabic_native_pos_adapt.py --evaluate-seal "$seal"
```
