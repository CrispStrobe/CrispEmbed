# PaddleX page and crop correction replay

[Recorded comparison](crop-comparison.json) uses the original PaddleX
`plan_page_correction`, `CropByBoxes` and `rectify_shape_crop` functions.
The test verifies two source digests before loading the reference. It
removes the dependency decorators and substitutes an empty operator base so
that unrelated PaddleX packages are unnecessary. Only the test environment
needs Python, NumPy, Pillow and OpenCV.

The gate checks rotation direction, presence of the page and crop transforms,
each matrix entry within 1e-8, and the original-page coordinates of the four
corner pixel centres within 1e-4 pixels. Width, height and every RGB8 byte
must match exactly. Plain slices use an enclosing integer box clipped to the
page on both sides. Shape masks and projective correction see the original
unclipped quadrilateral.

Fifteen explicit synthetic cases and 160 seeded variations exercise confidence,
residual tilt, right-angle rotations, shear, perspective, clipping and small
crops. The live cases use the [CC0 table](../../regression/images/cc0/simple_table.jpg)
turned 90 degrees counterclockwise and separately tilted 8 degrees. The
native F32 detector supplies the warp and quadrilaterals to both croppers.
The test requires a table on both pages, a discrete clockwise correction for
the quarter turn and a full homography for the tilt. These checks isolate the
cropper. They do not grade detector accuracy or OCR text.

Run from the repository root with the [native F32 GGUF](../pp-doclayout-v4/README.md)
assigned to `$GGUF`. Set `TMPDIR` to a directory with at least 150 MB
available for a temporary layout trace.

```sh
python -m pip install numpy==2.2.6 opencv-python-headless==4.12.0.88 pillow==13.0.0
revision=42321d9c436de6ed7f4df34ae84c472eba54da00
sources=$(mktemp -d)
for name in page_rectify.py crop_image_regions.py; do
  curl -fsSL "https://raw.githubusercontent.com/PaddlePaddle/PaddleX/$revision/paddlex/inference/pipelines/components/common/$name" \
    -o "$sources/$name"
done
cmake --build build --target test-paddle-rectify test-pp-doclayout-v4-forward
build/test-paddle-rectify
python tools/paddle_rectify_reference.py --sources "$sources" \
  --binary build/test-paddle-rectify --layout build/test-pp-doclayout-v4-forward \
  --gguf "$GGUF" --output "$sources/crop-comparison.json"
```

Omit both `--layout` and `--gguf` to run only the synthetic panel. The recorded
native probes used GCC 14.2, C++17 and `-O3 -march=native` on CPU.

## Real recognizer and placement checks

[CPU results](recognition-cpu.json) record the source and binary digests,
the layout GGUF and the pinned 1.8 F16 model. On the [batch fixture](batch-cpu.json)
scalar and continuous runs matched all 41 sampled IDs and the decoded text.
Two requests reached token 2, one hit its one-token limit, and two were
cancelled. Compatible inputs shared vision and prefill. The mixed batch
recorded 16 shared decode steps. The flat table reproduced the one-slot
output with two slots across 189 generated IDs.

The corrected [−5° tilt](tilt.json) and [+90° turn](turn.json) used the
default 0.50 threshold. Each produced the exact caption “Temperature of
Substances Over Heat” and a six-row, five-column grid, with two EOS stops
and six shared decoder steps. The detector assigned the caption the role
`text` on these pages and `figure_title` on the original. The annotated
regression checks retain these roles. Cell contents vary and are unscored.

For a separate [+5° failure case](tilt-plus5-forward.json), native F32
and the pinned Transformers graph agreed at all 37 stages. Both returned
only the table at 0.50. The highest text probability was about 0.485 and
the title probability about 0.444 on the same query. An exploratory
[run with 0.48](tilt-plus5.json) recovered the caption and grid. The
default remains 0.50. Lower thresholds can introduce duplicate labels.

Use the [live recipe](../../../docs/paddle-document.md#optional-page-correction)
for the regular checks. These captures used three threads. The exploratory
image uses the same RGB conversion and Pillow bicubic rotation with expansion
and white fill, with angle +5 and CLI options `--rectify 1 --threshold 0.48`.
Replay the captures from the repository root without loading weights.

```sh
results=tests/results/paddle-rectify
python tools/paddle_batch_validate.py --cpu "$results/batch-cpu.json"
for name in tilt turn tilt-plus5; do
  mode=homography
  if [ "$name" = turn ]; then mode=quarter_turn; fi
  python tools/paddle_document_validate.py --page "$results/$name.json" \
    --expect-correction "$mode" --require-shared \
    --structure-json "tests/fixtures/paddleocr-vl/simple-table-$name.structure.json"
done
```

[Software Vulkan](software-vulkan.json) exercised a two-request synthetic
model on Mesa lavapipe with F16 and F32 KV. Both requests produced IDs
`[3, 2]` in each run, with zero hardware counters. The larger synthetic
suite timed out on this software driver at 130 seconds. Hardware GPU
execution and throughput remain unverified. Run the separate
[hardware gate](../../../docs/paddleocr-vl.md#continuous-batching)
on an equipped machine.
