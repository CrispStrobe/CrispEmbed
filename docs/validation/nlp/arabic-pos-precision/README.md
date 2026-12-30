# Arabic POS precision across written words

The F16 splitter chooser reaches **94.94% on PADT**, two correct tags
above Q8 and 16 short of 95%. It ties the F32 POS control. The change in
precision has a much larger effect on numerical agreement than on
held-out POS accuracy.

## Held-out results

| Supplied-token panel | Scored tags | Q8 incumbent | Q8 chooser | All-F16 POS chooser | F16 except recurrent chooser | F32 POS chooser |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Two reserved Hindawi works | 27,997 | 26,093 | 26,159 | 26,156 | 26,159 | 26,156 |
| PADT | 23,537 | 22,310 | 22,343 | **22,345** | 22,344 | **22,345** |
| PUD | 20,747 | 16,430 | 16,443 | **16,444** | 16,442 | **16,444** |

Compared with the Q8 chooser on PADT, the all-F16 POS chooser repairs
six tags and introduces four errors. The paired 95% sentence-bootstrap
interval is −0.017 to +0.035 percentage points. Raw span and POS F1 is
94.89% in all-F16 POS and 94.90% in Q8. On PUD, both reach 62.28%
raw F1. The all-F16 POS incumbent ties the released Q8 on PADT.
[Full, overlap-screened and paired counts](scores.json)

The F16 recipe is a precision reference for the compact Arabic model.
The F32 chooser still misses 1,192 PADT labels. Those errors remain
after restoring the POS matrices to their original precision.

## Precision sweep

| POS matrix recipe | GGUF bytes | Disagreements with F32 | Correct / 28,012 |
| --- | ---: | ---: | ---: |
| Released Q8 | 12,970,528 | 36 | 24,924 |
| F16 lexical tables | 15,834,464 | 35 | 24,924 |
| F16 character layers | 13,028,128 | 28 | 24,933 |
| F16 sentence recurrent layers | 13,861,408 | 30 | 24,924 |
| F16 UPOS classifier | 13,036,992 | 29 | 24,924 |
| F16 all POS matrices | 16,849,408 | 1 | 24,929 |
| F16 except lexical tables | 13,985,472 | 17 | 24,924 |
| F16 except character layers | 16,791,808 | 27 | 24,917 |
| F16 except sentence recurrent layers | 15,958,528 | 21 | 24,933 |
| F16 except UPOS classifier | 16,782,944 | 11 | 24,929 |
| F32 all POS matrices | 25,124,480 | 0 | 24,928 |

With all other POS matrices in F16, returning any one group to Q8
increases disagreements with F32. The character group has the largest
effect in that comparison. The development accuracy selector chooses
Q8 recurrent matrices with the other groups in F16. It gains nine
correct tags on one work and ties the release on the other. The
F32 fidelity selector chooses F16 for all POS matrices. [Selection receipt](fit.json)

On the 2,372-token independent PyTorch precision probe, the maximum
native logit difference is 1.41675 for Q8, 0.02001 for F16 POS and
0.000076 for F32 POS. The four recipes carried forward to evaluation
agree with the reference on all 79 POS decisions in the older fixed
probe for each of the three splitters. The numeric diff includes masked
classifier slots, and tag agreement compares the scored POS classes.
[Fixed-probe receipt](probe.json)

## Protocol

CrispEmbed's released Q8 and the two refreshed clitic splitters supply the
same underlying weights as the earlier splitter chooser. This comparison
changes the representation of the POS matrices. The syntax, entity and
splitter payloads stay identical within each splitter arm. In particular,
`arc.weight` stays F16 and the flat splitter buffers stay F32.

The sweep quantizes all variants from the same unquantized export with
`crispembed-quantize`. The lexical variant uses F16 for both lookup tables,
the character variant uses F16 for the character recurrent and transformation
matrices, the recurrent variant uses F16 for the sentence recurrent layers
and their gates and highway projections, and the classifier variant uses
F16 for its two UPOS matrices. Two additional variants keep every POS matrix
in F16 or F32. All POS vectors retain their original precision.

The reverse comparisons start with all POS matrices in F16 and return
one group at a time to Q8. Each comparison isolates the cost of retaining
that group's Q8 representation when the other groups use F16.

We rank the compact variants by disagreement with native F32 POS on
28,012 permissive Hindawi development labels. Ties favor the smaller
file. We also select by the most correct tags across the two works,
requiring at least the released Q8 score on each work and breaking ties
by file size. The two criteria measure numeric fidelity and tagged-word
accuracy separately.
The independent PyTorch precision check uses 96 deterministically sampled
sentences per development work and records the minimum cosine similarity
and maximum absolute logit difference from `crispembed-diff-arabic`.

We export both selected recipes for all three splitters and seal their
hashes before evaluating PADT, PUD and the two reserved Hindawi works.
All chooser arms reuse the prior coefficients and threshold. PADT and
PUD are evaluation-only and have been used in earlier experiments. Their
screened scores exclude whole sentences sharing a normalized sentence
or five consecutive lexical tokens with permissible train or development
material. [Earlier splitter chooser protocol](../arabic-split-choice/README.md)

The Colab T4 run used CrispEmbed `2d35d0a7ca897540bbb384ad5252adbafce104ef`
with this evaluation change. Refreshed splitter checkpoints reproduced
their previous digests. Native build, Arabic contract and dependency
tree checks passed. POS precision comparisons ran on CPU.

## Reproduce

Restore the pinned Arabic continuation inputs, including `ar.soft.jsonl`,
`ar.split.pt`, `ar.refined.pt`, `ar_v2_md-f32.gguf` and the released Q8 at
`baseline/ar.gguf`. Restore the two refreshed splitter checkpoints, or
recreate them on a hosted CUDA worker with the existing refresh recipe.
The evaluator verifies the original training and model digests and checks
every retained tensor payload. [Source preparation](../../../../tools/nlp/V3.md)

```sh
git submodule update --init ggml
cmake -S tools/arabic_nlp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target eval-crisp-ar crispembed-quantize crispembed-diff-arabic
python -m pip install gguf==0.17.1 scipy
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/refresh_split.py ar
python tools/nlp/arabic_pos_precision.py
initial=$(sha256sum ar.pos-precision-fit.json | cut -d ' ' -f 1)
python tools/nlp/arabic_pos_precision.py --ablate-seal "$initial"
fidelity=$(sha256sum ar.pos-precision-fit.json | cut -d ' ' -f 1)
python tools/nlp/arabic_pos_precision.py --seal-accuracy "$fidelity"
seal=$(sha256sum ar.pos-precision-fit.json | cut -d ' ' -f 1)
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
for panel in hindawi padt ar_pud; do
  python tools/nlp/arabic_pos_precision.py --evaluate-seal "$seal" --panel "$panel"
done
```

For the fixed probe, run `pos_parity.py` with each of the four carried-forward
exports for one splitter. Pass `--compact ar.refined.pt`, the corresponding
`--split` checkpoint and `--diff build/crispembed-diff-arabic`.
