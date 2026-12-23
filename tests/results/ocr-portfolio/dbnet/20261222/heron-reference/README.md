# Heron reference boxes on 18 public scans

Two completed Colab T4 runs on 22 December 2026 used all 18 Wikisource
images from [the frozen page list](../layout/pages.json). Image hashes
and dimensions matched. [The first run](predictions.json) and
[the comparison with ONNX](bridge.json) gave identical Transformers
results at the recorded precision for both image processors.

## Region agreement

For each page, retain detections at a score threshold of 0.3. Pair only
identical labels, greedily in descending intersection over union (IoU),
without reusing a detection. Require IoU of at least 0.5. The median covers
matched pairs only. Agreement with a model does not measure OCR accuracy.

| Left | Right | Left count | Right count | Matches | Median IoU |
|---|---|---:|---:|---:|---:|
| Original C++ capture | Transformers, PIL | 465 | 541 | 1 | 0.582440 |
| Corrected capture | Transformers, PIL | 465 | 541 | 376 | 0.969288 |
| Corrected capture | Transformers, native pixels | 465 | 538 | 380 | 0.990932 |
| Transformers, native pixels | Transformers, PIL | 538 | 541 | 495 | 0.973522 |
| Transformers, best class per query | Transformers, native pixels | 435 | 538 | 435 | 1.000000 |
| Corrected capture | Transformers, best class per query | 465 | 435 | 367 | 0.991083 |
| ONNX | Transformers, rounded native pixels | 537 | 539 | 537 | 0.999980 |
| Corrected capture | ONNX | 465 | 537 | 377 | 0.990951 |

The [pre-fix capture](../layout/capture.json) comes from the first of
two CPU runs per page. The correction multiplies x by 640 / width and y
by 640 / height. This is a post hoc comparison. The repaired binary needs
its own replay. All model arms retain the original table and document
index labels. Both upstream and native detectors called regions on
`fr-table-tableau-france-2` and `en-table-cakchiquels-13` document
indexes and emitted no table there.

## Decoder attribution on three pages

The [stage measurements](stages.json) use native CHW input for both
Transformers on CUDA and the C++ F32 model on CPU. Compare by proposal
index, irrespective of query order. Each of the 12 runs shared 300 of
300 proposals. Peak absolute errors stayed below 0.00005 for proposal
logits, initial queries and initial reference points after sigmoid.

The [upstream decoder](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/rt_detr_v2/modeling_rt_detr_v2.py)
receives unmasked features. The C++ baseline also masks the features
passed to cross-attention. Restoring those features after proposal
projection gave the following results. Layers use zero-based indices.

| Scan | Baseline memory cosine | Restored memory cosine | Restored layer 1 hidden cosine | Layer 1 peak box error |
|---|---:|---:|---:|---:|
| en-2col-eb1911-v25-5 | 0.845800 | 1.000000 | 0.999998 | 0.516903 |
| en-2col-eb1911-v04-246 | 0.829023 | 1.000000 | 1.000000 | 0.516666 |
| en-table-climatic-26 | 0.958223 | 1.000000 | 1.000000 | 0.416065 |

Injecting upstream projected features alone or together with raw memory
left the large box errors. The last hidden cosine after restoration ranged
from 0.955712 to 0.989414. Global cosine can hide large local box errors.

The [weight audit](audit_weights.py) matched 168 GGUF decoder tensors
exactly by name and value after transposing matrices and packing QKV.
It covers all six decoder blocks and their refinement heads. Run it with
the pinned F32 GGUF and upstream `model.safetensors` as positional arguments.
It needs gguf, numpy and safetensors. The two hashes are checked first.

Run `python stage_report.py` offline to verify completeness and display
cosines. To reproduce, run `python stage_report.py --bundle`, then
`colab run --gpu T4 --timeout 300 heron-stage.py > stage.log` and
`python stage_report.py stage.log`. The probe instruments a temporary
checkout and retains only scalar comparisons.

## Replaying the box heads

The [same-input replay](heads.txt) passed C++ hidden states through the
upstream head. Each line contains a page, zero-based decoder layer and
three projections. Their four entries give peak absolute weight, bias and
linear-output differences, then the peak absolute linear output.
`replay` compares upstream and native refinement using the C++ hidden states
and previous boxes. `gold` compares against the full upstream run. `direct`
keeps the native box deltas too, isolating the inverse sigmoid and update.

On all three pages the weights and biases matched exactly. Linear-output
errors stayed under 0.00002. With identical deltas and prior boxes, layer
1 still differed by 0.516878, 0.516667 and 0.416055. Every other layer
differed by at most 0.00000012 on identical inputs. The first head can
produce deltas larger than 100, saturating the sigmoid. The next update is
sensitive to the floor used for the log odds. Transformers floors both
terms independently at 0.00001. The old runtime clamped the coordinate
with a floor of 0.000001.

Run `python head_probe.py` and `colab run --gpu T4 --timeout 300 head.py`
to reproduce the diagnostic. Retain the 18 lines beginning with `BOX `.

## Decoder repair on all 18 pages

The [repaired CPU graph](repaired.json) masks only the bias-free
proposal projection and uses the upstream inverse sigmoid for refinement.
All 5,400 proposal indices matched. Reconstruct the best class per query
from the 300 final logits and boxes before any downstream crop handling.

| Reference | Reference count | Matches among 435 C++ boxes | Median IoU |
|---|---:|---:|---:|
| Transformers, native pixels, best class | 435 | 435 | 0.999981 |
| Transformers, native pixels, standard postprocessor | 538 | 435 | 0.999981 |
| Transformers, PIL, standard postprocessor | 541 | 409 | 0.975430 |
| ONNX, rounded native pixels | 537 | 431 | 0.999520 |

Before the repair the coordinate-corrected capture matched only 367 of
435 best-class boxes. The lowest matched IoU is now 0.978810. The lowest
page cosine for final logits is 0.999986. Peak absolute errors over all
queries still reach 0.645 for logits and 0.05945 for normalized boxes.
These measurements cover decoder outputs. They do not establish OCR
accuracy, final crop order or device parity.

Run `python repair.py` offline. To rerun from the repair commit, execute
`python repair.py --bundle`, `colab run --gpu T4 --timeout 300 repaired.py > repair.log`,
then `python repair.py repair.log`. The bundle embeds the hash-checked
replacement source into the original probe.

## What remains

The upstream processor can return multiple classes per query. Selecting
only the best class on the same native pixels removes 103 predictions.
All 103 use existing coordinates at the stored four-decimal precision.
Of 88 affected boxes, 75 have one extra label, 11 have two and two have
three. None of the extra labels is a table or formula. Routing every label
separately would repeat crops. Keep one box per query while measuring
label conflicts, reading order and downstream recognition.

## Reproduce

[Transformers](https://huggingface.co/docling-project/docling-layout-heron/tree/8f39ad3c0b4c58e9c2d2c84a38465abf757272d8)
ran on a T4 with TF32 disabled. The native pixel arm builds the resize
loop and stb decoder from pinned source. It changes pixels only. The
[ONNX export](https://huggingface.co/docling-project/docling-layout-heron-onnx/tree/40bde044036bb181c130ddf6c51792187268748f)
ran on the same VM with ONNX Runtime's CPU provider. It accepts NCHW
RGB bytes and int64 target dimensions, and returns final labels, scores
and boxes. Round the native floats to bytes for both sides of that
comparison. Request a square 640 target and scale each axis once. Only
the completed runs are scored. Two earlier ONNX input-type failures
produced no usable detections.

Run these commands from this directory. Only the two `colab run` commands
require a Colab account and credits. Use the last three commands to check the
retained predictions offline.

```sh
colab run --gpu T4 --timeout 300 reference.py > reference.log
python compare.py reference.log
colab run --gpu T4 --timeout 300 --env HERON_BRIDGE=1 reference.py > bridge.log
python compare.py --bridge bridge.log
python compare.py
python compare.py --bridge
python -m unittest test_reference
```
