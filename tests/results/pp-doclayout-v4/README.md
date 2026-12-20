# PP-DocLayoutV4 F32 forward comparison

The two reports compare the full native CPU graph with the pinned Transformers
implementation on [a table](../../regression/images/cc0/simple_table.jpg) and
[a two-column document](../../regression/images/cc0/commons_test_ocr_document.jpg).
Pillow decodes each source once, so both sides see identical RGB8. The files
include the original image, RGB, GGUF, source file, executable and trace
digests. The activation archives and model weights are excluded from Git.

These are two development fixtures. Agreement measures implementation fidelity
to the pinned safetensors model. It does not measure document accuracy, test
the separate Paddle deployment or validate the recognizer. Different JPEG
decoders may produce different RGB data. Compare RGB digests before diagnosing
inference differences.

## Reproduction

Use Python 3.12 with Torch 2.9.0+cpu, torchvision 0.24.0+cpu, SciPy, Pillow,
NumPy 2.2.6, gguf 0.17.1 and Transformers at
`be298fb8854d068d0f0eeeba29bbeedafb02b909`. Place the
[three pinned files](../../../docs/pp-doclayout-v4-weights.md) in
`$SNAPSHOT`. The converter verifies the inputs and every exported tensor.
The test binary used GCC 14.2, C++17, `-O3` and the ggml CPU and base libraries
from submodule `772cf744d2d27b18c7ccdf19a7efbf57938636ce`.

```sh
python models/convert-pp-doclayout-v4-to-gguf.py --source-dir "$SNAPSHOT" \
  --runtime --output-dir "$WORK/model"
cmake --build build --target test-pp-doclayout-v4-forward
build/test-pp-doclayout-v4-forward --preprocess
python tests/test_pp_doclayout_v4_forward.py
for image in simple_table commons_test_ocr_document; do
  python tools/pp_doclayout_v4_forward.py --snapshot "$SNAPSHOT" \
    --binary build/test-pp-doclayout-v4-forward \
    --gguf "$WORK/model/pp-doclayout-v4-f32.gguf" \
    --output "$WORK/$image" "tests/regression/images/cc0/$image.jpg"
done
```

The test enables the layout gate for the child process. The output directory
must be new. Each run stores native and original stages and a JSON report.
For a source-only capture, replace `--binary` and `--gguf` with
`--capture-only`.

## Comparison rules

The harness requires identical resized pixels, finite tensors with equal
shapes, the same 300 selected proposal locations, and stage maximum absolute
error at most 0.0001 or relative RMS error at most 0.001. Permuted proposals
are aligned by spatial index for numerical comparisons, including both axes
of each order matrix. The masked diagonal does not inflate the successor RMS
denominator. Actual final region order is compared directly, without
permutation. Region count, class and rank must match exactly. Scores and
warp parameters must agree within 0.001 and quadrilaterals and enclosing
boxes within 0.5 original pixels. A failed stage or decoded page comparison
returns a nonzero exit code.
