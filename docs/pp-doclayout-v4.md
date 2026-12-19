# PP-DocLayoutV4 native layout — foundation (19 December 2026)

This is the separate layout stage for PaddleOCR-VL-1.8, not the existing
[PaddleOCR-VL recognizer](paddleocr-vl.md). The first native milestone is
**the complete CPU postprocessing boundary** (raw model outputs to ordered
quadrilaterals). It has a weight-free native test and a reference capture/replay
tool. There is **no qualified native neural forward engine, GGUF, public alias
or production routing change** at this stage.

## Pinned upstream contracts

- [Official Apache-2.0 safetensors checkpoint](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_safetensors/tree/129c3f7aa406953441d56d443ac6883733d69f24),
  revision `129c3f7aa406953441d56d443ac6883733d69f24` (December 3),
  `model.safetensors` SHA-256
  `93a2f6c7a0bdfe5c1d362d8494f042529fe62418967adeaa9126450a48cc38ee`.
  This is the November 29 deformation-enabled weight revision with later
  documentation-only changes. Model pin and SHA must both match.
- [Official Paddle deployment](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4)
  is the variant used in the published Britannica recipe; its model identity and
  output parity versus the safetensors checkpoint still need independent proof.
- [Transformers postprocessor](https://github.com/huggingface/transformers/blob/be298fb8854d068d0f0eeeba29bbeedafb02b909/src/transformers/models/pp_doclayout_v4/image_processing_pp_doclayout_v4.py),
  Apache-2.0, Git blob `819d629b06956dd8069180cead7a2cc1ae407031`.
  Pin the source, not a package major version: the earlier v5.24.1 implementation
  used SCC-wise cycle pruning; the current source uses first-DFS-cycle pruning
  to match PaddleX. The algorithms may produce distinct orders.
- Source/weight license and adaptation attribution: [NOTICE](../NOTICE.pp-doclayout-v4).

The config specifies RGB square bicubic resize to 800×800, 1/255 rescale
without further normalization, HGNetV2 with stride 8/16/32 feature maps, an
AIFI+FPN/PAN hybrid encoder, six RT-DETR deformable decoder layers, untied
per-layer heads, 300 queries, 25 raw classes, 10 sigmoid-space quad
parameters, dual order heads and S2R fusion with three steps. The latest
weights also predict five page geometry scalars: rectifying roll, quadrant
confidence, shear, kx and ky. Do not equate preprocessing with the older
Heron (640²) or D-FINE/OXR (960²) paths, even when reusing their operators.

## Implemented boundary

`src/pp_doclayout_v4_postprocess.{h,cpp}` accepts four row-major
float32 tensors per page (classification logits, ten quad coordinates already
in sigmoid space, relative-order logits, successor-order logits), and optional
geometry. It selects the highest 300 (or test query count) flattened
query/class scores, applies a >= threshold comparison, preserves multiple
labels on a query with one rank, defers clipping to the eventual cropper,
transforms quads to original-page pixels, and builds reading-order ranks by
removing the weakest successor edge in the first DFS cycle until acyclic,
then applying relative-order votes within and between components. The final
sort is stable by rank. All 25 raw class IDs/names are kept; the geometry
is copied even for a blank page. Bad sizes and non-finite values are rejected.

This is purposely a standalone component until the forward graph is validated.
Torch equal-score top-k tie order is unspecified; CrispEmbed specifies a
smaller-index tie break. Exact ties/near ties and accumulated vote error
must be evaluated in frozen model-output comparisons before any parity claim.

## Executable evidence

Model-free control (no ggml build, model, Python or accelerator required):

```sh
c++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror \
  src/pp_doclayout_v4_postprocess.cpp tests/test_pp_doclayout_v4_postprocess.cpp \
  -o /tmp/test-pp-doclayout-v4
/tmp/test-pp-doclayout-v4
```

This passed in the December 19 isolated checkout. The controls cover
quadrilateral scaling/enclosure, no hidden clipping, multi-label top-k and
shared rank, cycle removal, multiple components, competing roots, excluded
queries, blank pages, geometry, malformed shapes and nonfinite values.

Reference execution (development-only, not a production dependency):

```sh
pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cpu
pip install "transformers @ git+https://github.com/huggingface/transformers.git@be298fb8854d068d0f0eeeba29bbeedafb02b909" scipy pillow
python tools/pp_doclayout_v4_reference.py --binary /tmp/test-pp-doclayout-v4 \
  --output ppdoclayout-v4-evidence --batch-size 2 \
  tests/regression/images/cc0/commons_test_ocr_document.jpg \
  tests/regression/images/cc0/receipt_historical.tif
```

The Python tool downloads the exact pinned checkpoint (or accepts a local
snapshot), validates its full SHA and the original processor source Git blob,
runs original batched float32 inference, retains raw input/output tensors,
image/weights/config/runtime identities and source postprocess results, and
replays the native boundary. It fails on different detection counts, labels
or ranks, score error >1e-6, quad/enclosing box error >0.002 source pixels,
or geometry error >1e-6. A synthetic one-page replay passed locally;
150 seeded randomized reading-order cases (2–29 queries) also matched the exact pinned upstream processor methods, extracted from the SHA-verified source for a NumPy/SciPy-only replay. Actual upstream model forward execution has not yet been run in this lane.
The optional hosted workflow dispatch runs this same capture and retains
artifacts; its existence alone is not evidence.

## Remaining implementation / definition of done

1. **Weight conversion:** freeze the official safetensors and official
   Paddle deployment SHA/config/preprocessor identities; produce a complete
   tensor ledger (source names, dimensions, dtype, payload hashes, mapping,
   transpose and any batch-norm folding). Audit every source tensor and
   resulting GGUF bytes; use a distinct arch key, never the existing
   Heron/DFINE key. F32 first; F16 only after numerical replay. Do not add a
   registry alias before loader+inference consumes a verified artifact.
2. **Native forward model:** reuse audited HGNetV2 and deformable RT-DETR
   operations from existing layout engines, accounting for the different
   backbone channels/stages, AIFI/encoder projections, six decoder layers
   and untied heads. Port direct quad head, relative/successor/global-pointer
   heads, S2R closure and deformation head. Verify earliest differing
   original/native intermediates via finite/max-abs/cosine evidence at
   preprocessing, each backbone stage, each encoder/decoder stage,
   classification, quad and order tensors. Require actual target outputs.
3. **Geometry and task output:** verify orientation/shear/perspective output
   and apply the documented original rectification convention to region
   crops; keep raw quad coordinates, raw labels, order, coordinate space and
   transform provenance. Preserve all layout roles in output. Validate
   tables/formulas and marginalia for the combined recognizer pipeline.
4. **Batch & quality gates:** freeze a representative licensed held-out
   corpus including historical dense pages, blank pages, skewed documents,
   multiple columns, tables, formulas, non-Latin scripts. Validate layout
   F1/IoU, order, OCR CER/WER and missing/truncated regions, against actual
   reviewed originals; test independent Paddle-vs-Transformers parity.
   Compare single-page and batch-size 2/8/16 with matching geometry/std
   precision. Track actual valid pages/sec, crops/sec, peak VRAM, cold and
   resident warm time on CPU, CUDA/Metal/Vulkan before default promotion.
5. **Application wiring:** require explicit model identifier, SHA-pinned
   registry, ABI/CLI/orchestrator/binding/consumer gates (see
   [contributing checklist](contributing.md)). Expose quadrilaterals,
   geometry and raw roles additively; do not coerce them into old four-value
   boxes as the only result or replace the existing layout engines.
