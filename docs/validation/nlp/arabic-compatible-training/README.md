# Arabic splitter training with applicable rules

The [splitter coverage audit](../arabic-split-reach/README.md) found that
existing rules can individually produce 1,382 of 1,448 missing PUD
component spans. Filtering incompatible rules only at inference had little
effect. This experiment trains the scorer to choose among applicable
rules and leave appropriate words intact.

## Matched fits

Both objectives start from the same distilled splitter and use the same
training examples, features, rule inventory, dropout, optimizer and two
seeds. The permitted replay contributes literary and modern rows. The
sampler excludes exact and five-word fragment overlaps with the existing
calibration folds. It requires a target expansion and representative the
inventory can produce. It includes whole-word examples for which at least
one split is possible. It weights split supervision twice as heavily and
gives credit to all rules that yield the exact target expansion and
representative.

The replay sample includes 49,999 literary and 49,998 modern words.
Of these, 18,125 split targets and 80,409 intact targets are represented
in the fixed rules. The 1,463 remaining words have no exact output and
representative in the rule inventory. The 1,444 targets with equivalent
rules contribute a single marginal likelihood.

The dense control computes the loss over every rule. The compatible
objective computes it over the unchanged-word class and rules whose
affixes can apply to the word. Both fits use a retention loss against the
frozen distilled model with the same scoring support as their main loss.
The splitter weights can change. Every POS and syntax tensor is inherited
byte for byte from the published mixed Q8 release.

Each epoch is checked using native compatible decoding on the two Hindawi
folds and the modern replay sample. A qualifying epoch improves exact
partitions and preserves both written POS and partitions on every fold.
The selected checkpoints are sealed before the script reads PADT, PUD,
WikiNews or NoorGhateh. The modern calibration sample measures retention
on replay. The other test panels measure transfer.

## Evaluation and precision

The primary comparison runs both trained arms through the same native
compatible decoder. An ordinary-decoder run on the two treebanks shows
the impact of the decoder separately. Fit receipts preserve each seed and
the two evaluation scopes preserve the full and overlap-screened panels.

The GGUF export keeps `split.table`, `split.head` and `split.bias` in
F32, the dependency arc projection in F16 and the inherited POS and
syntax tensor types. The Q8 rewrite compares tensor types and bytes,
then checks native compatible traces on a fixed calibration panel.
This is a mixed-precision export check starting from the published Q8
parent and the fitted F32 splitter.

## Results

All twelve epochs miss the calibration gate. Every run loses written
tags on the same Hindawi development work. The native evaluator checks
the best fallback epoch from each of the four runs. The fitted rows in
this table all use compatible decoding.

| Weights | Seed | PADT written tags | PADT clitic F1 | PUD written tags | PUD clitic F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Released | — | 22,310 | 92.799% | 16,430 | 74.268% |
| Distilled, ordinary decoding | — | 22,308 | 93.640% | 16,423 | 74.823% |
| Distilled, compatible decoding | — | 22,306 | 93.645% | 16,423 | 74.826% |
| Dense objective | 270104 | 22,298 | 93.724% | 16,419 | 74.908% |
| Compatible objective | 270104 | 22,291 | 93.692% | 16,417 | 74.912% |
| Dense objective | 270105 | 22,297 | 93.725% | 16,421 | 74.902% |
| Compatible objective | 270105 | 22,298 | 93.809% | 16,418 | 74.960% |

The compatible objective improves full PUD clitic F1 over the dense
objective on both seeds and loses two and three written tags. On PADT it
loses seven written tags on the first seed and gains one on the second.
The gains in clitic quality over the frozen distilled parent come
with lower written POS on both treebanks. The ordinary-decoder comparisons
and screened results appear in the score receipt.

On screened WikiNews, the compatible runs reach 50.452% and 50.506%
span and tag F1, compared with 50.188% for ordinary distilled inference.
Both reach 58.599% coarse span and tag F1 on NoorGhateh, up from 57.362%.
These two external panels use their published clitic conventions.

All four exported GGUFs pass the 45-tensor Q8 rewrite check and match
the original native compatible traces on 15 sentences each. All three
native contracts passed on Kaggle CPU. The model weights and held-out
results are tied to the checkpoint digests in the fit receipt.

[Training calibration and selected checkpoints](fit.json) · [Held-out scores and precision verification](scores.json)

## Fixed written POS composition

Because the calibration and held-out comparisons exposed written tag
losses, the follow-up applies the unchanged [paired routing rule](../arabic-span-budget/README.md)
to every sealed checkpoint. It keeps the released trace when the
partitions agree. On a changed partition it uses the newly trained
components and assigns the released written tag to the representative.
It checks each reconstructed GGUF by SHA-256, replays its original raw
component scores and compares the composite with the previous routed
result. This is a fixed diagnostic on the same evaluation panels.

| Component partition source | PADT clitic F1 | PADT screened | PUD clitic F1 | PUD screened |
| --- | ---: | ---: | ---: | ---: |
| Prior routed distilled | 93.587% | 93.583% | 74.780% | 74.764% |
| Dense objective, seed 270104 | 93.665% | 93.650% | 74.835% | 74.822% |
| Compatible objective, seed 270104 | 93.640% | 93.625% | 74.825% | 74.811% |
| Dense objective, seed 270105 | 93.669% | 93.649% | 74.819% | 74.805% |
| Compatible objective, seed 270105 | 93.738% | 93.719% | 74.858% | 74.845% |

Every composition raises literal clitic F1 over the prior route on both
full and screened treebanks. Every raw written span and tag decision
matches the release. The full raw exact written span and tag matches
remain 22,303 on PADT and 12,125 on PUD for every composition.
The training fit falls short of a joint improvement in written POS
and clitic F1. The second Kaggle CPU job passed all three native
contracts and reproduced each sealed trained raw result before composing
the traces. [Composition and parity receipts](composition.json)

## Reproduce

Restore the pinned Arabic Q8, POS replay, distilled splitter and four
references from the [paired comparison](../arabic-paired-pos/README.md#reproduce).
The compatible trace evaluator from the [coverage audit](../arabic-split-reach/README.md)
supplies ordinary and compatible decoding on the same weights.

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cmake -S tools/arabic_nlp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target eval-crisp-ar test-crisp-ar test-crisp-tree test-classical crispembed-quantize
ctest --test-dir build --output-on-failure -R 'crisp-ar-(contract|tree|classical)$'
python tools/nlp/arabic_compatible_training.py
seal=$(sha256sum ar-compatible-training/fit.json | cut -d ' ' -f 1)
python tools/nlp/arabic_compatible_training.py --evaluate-seal "$seal"
# Stage the two receipts and the selected PT files under checkpoints/ in replay-input.
python tools/nlp/arabic_compatible_composition.py replay-input "$seal"
```
