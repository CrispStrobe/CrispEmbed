# Choosing between Arabic clitic splitters

The learned chooser reaches **94.93% on PADT**, up from 94.79%. It needs 18
additional correct tags to reach 95%. It also improves on the two reserved
Hindawi works and Arabic PUD. The chooser remains experimental.

## Hosted results

| Supplied-token panel | Scored tags | Released Q8 | Ordinary | Affix | Chooser | Oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hindawi, two reserved works | 27,997 | 93.20% | 93.16% | 93.07% | **93.44%** | 94.40% |
| PADT | 23,537 | 94.79% | 94.85% | 94.76% | **94.93%** | 95.29% |
| PADT, overlap screened | 23,046 | 94.74% | 94.82% | 94.72% | **94.89%** | 95.25% |
| PUD | 20,747 | 79.19% | 79.19% | 79.17% | **79.25%** | 79.39% |
| PUD, overlap screened | 20,485 | 79.18% | 79.18% | 79.17% | **79.25%** | 79.38% |

On PADT the chooser repairs 87 tags and introduces 54 new errors. Its paired
95% sentence-bootstrap interval is +0.040 to +0.240 percentage points. The
PUD gain is 13 tags, with an interval of −0.015 to +0.144 points. Raw span and
POS F1 rises from 94.75% to 94.90% on PADT and from 62.23% to 62.28% on PUD.

The PADT oracle recovers 118 of 1,227 released errors. Even a perfect
choice from these three predictions would remain below 95% on the reserved
Hindawi works and below 80% on PUD. The [CrispFolio source inventory](crispfolio-sources.md)
identifies permissive candidate text and annotation work for a broader fit.

## Training and evaluation protocol

The [released contextual POS model](../followup/README.md) supplies the frozen
tagger and syntax tensors. Two splitters trained on the same permitted 1,101,297
written tokens use ordinary feature dropout and affix-favoring dropout. The
[previous splitter replay](../replay/README.md) describes the training sources and
selection of the original checkpoints. The two chooser proposals replace only
the splitter. All 42 non-splitter tensors stay byte-identical to the released Q8.

A logistic fit scores a proposed tag when the splitter variants disagree with the
released tag. Features include each model's margin between its two highest POS
logits, the log probabilities of both proposed tags in both models, the two POS
classes and the splitter variant. The training sample contains disagreements
where exactly one tag matches the reference. At inference, the eligible
proposal with the highest score replaces the released tag if it clears the
threshold. Each proposal runs the full contextual POS model with its own
sentence expansion.

The chooser uses the two permissive Hindawi development works. Each fit holds
out one whole work and trains on the other. We remove sentences that share a
normalized sentence or five-word sequence with the training partition or other
development work. The threshold maximizes the combined gain while requiring
nonnegative change on both held-out works. Ties favor the higher threshold.
The base model and splitter recipes had already used these development works
for checkpoint selection. The reserved Hindawi test uses two different works.

The fit and threshold are sealed before either external treebank is loaded.
The chosen threshold is 0.50, which gains 60 decisions on each work in
cross-validation. Five development sentences were removed by the overlap check.
PADT and PUD are evaluation-only. Both have been used in earlier experiments.
The scored subsets exclude gold labels outside the original written-token
inventory. The overlap screen drops whole sentences with a normalized sentence
or five-word sequence shared with the permitted training or development rows.
The raw comparison uses native byte spans and requires correct boundaries and
POS. The oracle counts what a perfect choice could recover among these three
outputs and uses the reference tags only for that calculation.

## Reproduce

Restore the verified `ar.soft.jsonl`, `ar.refined.pt`, `ar.split.pt` and
`ar_v2_md-f32.gguf` from the Arabic continuation workspace and the released Q8
from the [web model manifest](../../../../examples/wasm-nlp/models.json) as
`baseline/ar.gguf`. The [training recipe](../../../../tools/nlp/V3.md) describes
how the permitted corpus was assembled. Build and train on a hosted worker.

```sh
git submodule update --init ggml
cmake -S tools/arabic_nlp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target eval-crisp-ar crispembed-quantize crispembed-diff-arabic
python -m pip install gguf==0.17.1 scipy
export PYTHONPATH=tools/nlp:tools/arabic_nlp
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/refresh_split.py ar
python tools/nlp/arabic_split_choice.py
seal=$(sha256sum ar.split-choice-fit.json | cut -d ' ' -f 1)
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/arabic_split_choice.py --evaluate-seal "$seal"
```

The [fit](fit.json) contains the cross-work comparisons, model digests and
coefficients. The [evaluation receipt](scores.json) pins that fit and reports
paired intervals from 10,000 resamples of complete sentences. The
[precision receipt](precision.json) compares both variants with their F32
references. To repeat the ordinary splitter precision check, run the commands
below. For the other variant use `ar.affix.pt` and the `ar.affix` stem.

The Colab T4 run used CrispEmbed `d4721bfcd29b2f78361f8e21661995b9075382ba`
with the evaluator and chooser in this change. The native contract and tree
suites passed. Both Q8 variants preserved all 79 reference decisions on the
precision panel with a minimum cosine of 0.9999971. The splitter arrays stayed
F32 and `arc.weight` stayed F16. All 45 tensor payloads matched between the
direct Q8 replacement and requantization from F32, for each variant.

```sh
python tools/nlp/export_v3.py ar ar_v2_md-f32.gguf ar.ordinary-f32.gguf \
  --compact ar.refined.pt --split ar.refresh.pt
build/crispembed-quantize ar.ordinary-f32.gguf ar.ordinary-requant.gguf \
  q8_0 --tensor-type arc.weight=f16
python tools/nlp/pos_parity.py build/eval-crisp-ar ar ar.ordinary-parity.json \
  ar.ordinary-f32.gguf ar.ordinary-requant.gguf ar.ordinary-q8.gguf \
  --compact ar.refined.pt --split ar.refresh.pt --diff build/crispembed-diff-arabic
```

On all 28,012 permissive development labels, Q8 and F32 differ on 38
chooser decisions. Seventeen changes are on the 1,169 tokens where a
splitter proposes a different tag in either precision. With the same
coefficients and threshold, F32 scores eight more correct tags.
The [decision precision script](decision_parity.py) replays all three exports
in both precisions and writes the [decision precision receipt](decision-parity.json).
