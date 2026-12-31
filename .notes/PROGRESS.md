# HTR-06 HeOCR handwriting lane — progress

- Branch feat/heocr-handwriting-20261231, claim pushed to main at 7bce124cb.
- Model HeOCR/heocr-reader-handwriting v1.4 ONNX (repo 59621c84, 47,218,690 bytes, sha 8cc46e52...) in /Volumes/PortableSSD/mac-offload/work/heocr-models
- Graph: 1 conv stem 80ch + 5 residual blocks (80/160/160/320/320, pool 2x2,2x2,2x1,2x1), proj 1280->512, pos table (2048,512) constant, 8 encoder layers 512d/8h/2048ff, head 55, LogSoftmax.
- Weights: convs float32; MatMul weights int8 (scale/zp) -> dequantize (q-zp)*scale, transpose to (out,in).
- Upstream decode: PIL bilinear resize width rule, scales (1.0,0.9,1.1), top-k beam 12/8 + char 6-gram LM (0.25, len 0.6, backoff 0.4) + word prior (0.10), greedy confidence picks scale, logical_with_order bidi.
- Priors: char_lm total 1512734, counts lens [0,51,797,4868,13153,21994,28073]; word total 290316, oov -14, discount -2.5; embed as GGUF metadata text heocr.priors.
- Pillow Resample.c algorithm captured (PRECISION 22, horizontal then vertical 8bpc).
- DONE: converter (31.17M params, 129 tensors, priors text embedded), runtime heocr_ocr.{h,cpp}, dump_heocr_reference.py (--float-matmul rewrite), test-heocr/diff binaries.
- F32 native vs float(dequantized-weight) ONNX ref: all 86 stages cos_min 1.0000000, logits max_abs 4.4e-5, argmax 0/223, decoded identical.
- F32 native vs real dynamic-int8 ONNX ref: cos_global >=0.9999, argmax 0/223, decoded identical, per-row cos_min dips to 0.986 at late stages (reference's own uint8 activation quant noise).
- F16 vs float ref: all stages pass (logits cos_min 0.9999974), argmax 0/223. F16 vs int8: cos_global 0.9999676, argmax 0/223, decoded identical.
- input_image matches PIL bit-exact (max_abs 0).
- Runtime does NOT emulate ORT activation quant (tried: 1e-6 upstream diff flips ~50 uint8 steps, chaotic, worse).
- Fixture: HeOCR/hebrew-handwriting-lines-v1 row 480 (CC0, DEV, writer w7839e868, physical_line a5d5ec79c6, 2129x153), GT: כמדומה לי, שרואה אני מרחוק בהרת לבנה וגדולה, ורועדת בצללי הליל…
- TODO: render_heocr_lines.py + quant sweep, engine wiring, synthetic tests, docs, HF publish, PR.
