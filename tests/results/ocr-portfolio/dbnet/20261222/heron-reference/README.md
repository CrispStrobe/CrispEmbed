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

## What remains

The upstream processor can return multiple classes per query. Selecting
only the best class on the same native pixels removes 103 predictions
from the Transformers result. Matching this choice still leaves 98 C++
and 68 Transformers predictions unmatched. Compare encoder proposals,
query order, decoder reference points and class logits on identical input
before changing postprocessing. Measure duplicate regions and effects on
routed crops separately.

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
