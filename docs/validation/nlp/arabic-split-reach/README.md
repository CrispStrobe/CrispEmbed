# Arabic splitter rule coverage

The [paired routing benchmark](../arabic-span-budget/README.md) left 1,448
reference component spans missing on PUD. This audit measures which of
those spans can already be produced by the released and distilled
splitters. It also checks whether ranking compatible rules improves the
native result with the existing weights.

## Coverage audit

The scorer reads both Q8 rule inventories and verifies that they agree.
For every native written span, it enumerates all byte-preserving
decompositions the rules can apply, including leaving the word whole.
A gold component either was emitted by the [prior routed
arm](../arabic-span-budget/README.md), was individually reachable with a
different rule, requires a new literal rule, or crosses the boundaries
of the native written span. Individually reachable components can
require mutually exclusive rules on the same word. The count is an
upper bound on recall from this inventory and tokenizer.

An additional diagnostic adds up to 64 previously absent affix-edit
patterns, chosen by frequency from the permissive replay training
partition. It ignores representative choice when counting distinct
boundary patterns and requires at least two training examples per
pattern. This measures attainable byte spans. It does not fit
classifier weights or alter either GGUF. The reported counts cover
the full and screened PADT and PUD panels and the screened news and
Wikipedia subsets of PUD.

## Native compatible-rule decoding

The diagnostic filters out rules whose required prefix and suffix
cannot apply to the current token. The unchanged-word class is always
eligible. The remaining rules compete using the stored scores and
margin. The ordinary decoder scores every class and only applies a
rule after checking the chosen affixes.

Compare compatible decoding on both the released and distilled weights
using the two Hindawi calibration folds and modern replay. Select a
candidate only if it preserves both written POS and exact partitions
on every fold and improves exact partitions on at least one fold.
The held-out comparisons keep both experimental arms visible
regardless of that selection. PADT and PUD enter evaluation only.
Native flags `--compatible-component-trace` and
`--compatible-supplied-component-trace` expose the experiment through
the standalone evaluator.

## Results

| Reference | Missing in the routed trace | Reachable with an existing rule | Requires a new literal rule | Cannot fit in one native surface |
| --- | ---: | ---: | ---: | ---: |
| PADT | 719 | 698 | 18 | 3 |
| PUD | 1,448 | 1,382 | 51 | 15 |

The existing rules cover 26,754 of 26,775 individual PADT reference spans
and 20,681 of 20,747 PUD spans. This makes selection among existing
rules a much larger source of headroom than adding new rules.

The native inventory already contains 255 rules. Of 238 additional
literal patterns observed at least twice in permitted replay training,
the 64 most frequent have 850 training instances. Adding them in the
coverage audit makes 7 further PADT spans and 12 further PUD spans
individually reachable. Of those 12, 10 are in screened news and 2
in screened Wikipedia. The hypothetical larger inventory leaves
39 PUD spans that still require a literal rule and 15 that need
different native token boundaries.

Compatible decoding with distilled weights qualified on all three
calibration folds. It gained 8, 21 and 14 correct written tags and
10, 25 and 72 exact partitions relative to the release. On held-out
PADT it lost two written tags against the same distilled weights.
On PUD it tied distilled written POS. It remains below the released
written scores on both panels.

| Model and decoder | PADT written tags | PADT clitic F1 | PUD written tags | PUD clitic F1 |
| --- | ---: | ---: | ---: | ---: |
| Released | 22,310 | 92.799% | 16,430 | 74.268% |
| Released, compatible rules | 22,309 | 92.810% | 16,430 | 74.272% |
| Distilled | 22,308 | 93.640% | 16,423 | 74.823% |
| Distilled, compatible rules | 22,306 | 93.645% | 16,423 | 74.826% |

On screened PUD news, the compatible distilled decoder reaches
75.024% versus 75.018% with ordinary distilled decoding. On screened
Wikipedia it goes from 74.61498% to 74.61385%. The marginal changes
and the written POS results leave the decoder in the evaluation tool.

All three native contracts passed on Kaggle CPU. The evaluation
reproduced the released, distilled and prior routed raw results.

[Fit seal and pins](fit.json) · [Coverage and held-out scores](scores.json)

## Reproduce

Restore the native evaluator and pinned inputs from [the paired
comparison](../arabic-paired-pos/README.md#reproduce). Use the same
released and distilled Q8 pair and the prior routing receipts.

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cmake -S tools/arabic_nlp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target eval-crisp-ar test-crisp-ar test-crisp-tree test-classical
ctest --test-dir build --output-on-failure -R 'crisp-ar-(contract|tree|classical)$'
python tools/nlp/arabic_split_reach.py
seal=$(sha256sum ar-split-reach/fit.json | cut -d ' ' -f 1)
python tools/nlp/arabic_split_reach.py --evaluate-seal "$seal"
```
