# HTR-06 CRNN lane — progress (feat/heocr-crnn-20270101)

- Claimed in PLAN.md (HTR-06 CRNN row), worktree wt-heocr-crnn from origin/main 46e1b8afb.
- Upstream source of truth: PyPI heocr 0.4.31 wheel extracted at
  /Volumes/PortableSSD/mac-offload/work/heocr-crnn-scratch/heocr-pkg (ocr/crnn.py, convention.py, settle.py, pointed_hint.py).
- Graph facts (verified ORT shapes): 6 convs 32/64/128/128/192/192 (pools 2x2,2x2,2x1,2x1 after conv 0,1,3,5) height 48->3;
  collapse conv 3x1 -> hidden + Relu -> height 1; depthwise 1D pos conv k7 pad3 (+bias) residual add; transpose [1,T,h].
  Attention Reshape [1,T,3,heads,hd] (heads=8, hd=hidden/heads: 48 for 384d, 40 for 320d), q scale 1/sqrt(head_dim).
  LN eps 1e-5, GELU erf, final LN, head.
- Weights: fp16 storage cast->f32 except literature float32; print v1.1 + pointed/fullypointed use per-output-channel int8
  MatMulInteger (dequant (q-zp)*scale) with DynamicQuantizeLinear activations. print v1.1 alphabet missing -> from v1.0.
- Decode (upstream): input_width=ceil(w*H/h) rounded up to multiple 4 clamped [4,2048]; PIL resize BILINEAR/LANCZOS to H=48;
  input 1-gray/255. argmax tokens; softmax per frame; confidence = mean max-prob over nonblank frames; CTC collapse with
  U+05BA->U+05B9; wide-gap space >= 4/3*H/4 frames (16); round_letters; logical_with_order; samekh_in_words; canonical mark
  ordering for print/pointed/fullypointed; min_confidence gates (below -> upstream returns None, caller keeps Tesseract).
- Pointed/fullypointed: convention input 0 modern/1 biblical/2 liturgical; post-head 2-stage correction MLP per convention
  (stage1 gated by eligible_conventions [False,True,True], stage2 full1216 always), cpoints/cfloor/cmargin guard math;
  cantillation_router JSON only for auto convention selection when no convention/evidence (upstream convention.py).
- margin_y 0.05 is page-level Tesseract line-box margin (CROP_MARGIN_Y), not part of line tensor path.
- Scratch: heocr-crnn-scratch/{graph-summary.json, meta-*.json}; venv /Volumes/PortableSSD/mac-offload/work/htr11-venv.

## Checklist
- [ ] claim commit pushed
- [ ] converter models/convert-heocr-crnn-to-gguf.py
- [ ] runtime src/heocr_crnn_ocr.{h,cpp} (arch heocr_crnn, engine 32)
- [ ] wiring + CMake + bindings + synthetic test
- [ ] reference dumper + stage parity per model
- [ ] quant sweep per model
- [ ] CER panels per model
- [ ] docs/README/PLAN/HISTORY/env vars
- [ ] HF publication + registry pins
- [ ] tests, format, PR

## 2027-01-01 progress (post resume)
- All six models converted F32+F16; stage parity F32/F16 all-PASS (see tests/results/heocr-crnn/20270101/stage-parity-*).
- Quant sweep 11 recipes x 6 Rivok lines done (tests/results/heocr-crnn/20270101/quant-sweep.json).
- Panels: print/literature on ia_commons-100, modern on Rivok dev-100, pointed/fullypointed on pointed-synth-cc0-100 (cer-panel-*.json).
- Router check: native auto convention == upstream CantillationRouter on 100/100 pointed-synth lines (router-check.json).
- Wiring, synthetic test, env var docs done; format.sh --fix/--check OK; registry suites pass.
- HF publish: 6 repos staged, uploads + readbacks done, publish.json pending final rerun (anon readback done in publish8).
- Remaining: registry entries + model_hashes pins, docs PUBLISH fill, pytest suites, commit, push, PR.
