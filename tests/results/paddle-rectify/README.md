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
