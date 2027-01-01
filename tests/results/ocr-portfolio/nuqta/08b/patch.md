# Nuqta 0.8B patch projection

The first measured F32 difference on the [two replay crops](isolation.md)
appeared at the vision patch projection. Both inputs matched exactly
before projection. To test the effect of rounding, the [diagnostic](../../../../../tools/nuqta_ocr_patch.py)
at `e833341be` reads the pinned BF16 projection and bias from the
original model. It flattens each output channel in the original
channel, time, height, width order. Each patch has 1,536 normalized
F32 inputs and 768 outputs. The control accumulates in float64 using
NumPy 1.26.4 with one BLAS thread. It measures arithmetic on fixed inputs
without running either vision stack again.

Maximum absolute differences over 208,896 outputs per crop are below.
The [full measurements](patch.json) include the peak locations,
values, mean absolute differences, RMS differences and provenance.
The reference manifests and F32 log hashes match the earlier Xeon
[receipts](isolation.json).

| Pair | Printed | Diacritics |
|---|---:|---:|
| Native vs original | 6.676e-6 | 6.437e-6 |
| Native vs float64 | 6.063e-7 | 5.114e-7 |
| Original vs float64 | 6.859e-6 | 6.447e-6 |
| Float64 rounded to F32 after bias vs original | 6.676e-6 | 6.437e-6 |
| Float64 product rounded to F32 before adding bias vs original | 6.676e-6 | 6.437e-6 |
| Difference between the two bias rounding orders | 4.768e-7 | 4.768e-7 |

The native peak error against float64 was over ten times smaller than
the original's on both crops. The largest disagreement with the original
stayed at patch 193, channel 306 on the printed crop and patch 106,
channel 446 on the marked crop under both rounding orders. A more precise
dot product alone would leave the peak disagreement with the original
unchanged here. The original Conv3d accumulation order remains unverified.
This test leaves the native graph and all acceptance limits unchanged.
It does not measure a downstream text effect.

## Replay

Use the [isolation inputs](isolation.md) from one verified capture per
case and the matching F32 logs and raw dumps. A compact NPZ retaining
`input.pixel_values` and `prefill.vision.patch_embed` with its adjacent
`capture.json` and `taps.json` also works. The tool checks the original
array hashes, checkpoint, log coverage, patch norms and error summaries.

```bash
for name in printed marks; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 tools/nuqta_ocr_patch.py \
    "$MODEL" "$OUT/$name/reference.npz" "$OUT/log/$name-f32.diff" \
    "$OUT/raw/$name-f32" > "$OUT/$name-patch.json"
done
```
