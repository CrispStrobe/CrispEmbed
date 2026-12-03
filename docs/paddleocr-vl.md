# PaddleOCR-VL (0.9B recognizer) — native port notes

PaddleOCR-VL 0.9B (v1.0), 1.5, 1.6 and 1.8 share one recognizer architecture:
NaViT/SigLIP vision tower (27 layers, 1152-d, 2-D vision RoPE + learned 27×27
position table), a projector (LayerNorm → 2×2 merge → Linear → GELU → Linear) and
an ERNIE-4.5-0.3B decoder (18 layers, 1024-d, head_dim 128, 16/2 GQA, MRoPE
16/24/24). It runs on the shared `qwen2vl_ocr` engine. The 1.8 release changes
recognizer **weights only**; its new layout model (PP-DocLayoutV4) is a separate
model and is not ported.

## 1.8 source pin

| Item | Value |
| --- | --- |
| Repository | `PaddlePaddle/PaddleOCR-VL-1.8` |
| Revision | `ca6cbfe01cd8f7a226fdc4d0fcfed35f81695e0f` |
| `model.safetensors` SHA-256 | `f81de9c1db9fa5efcc0e7b330ae139303293706c071bbaeea2b0e8cd21c66b61` (1,917,255,968 bytes) |
| Diff vs 1.6 `132c45f5` | identical `modeling_*.py`, `processing_*.py`, `image_processing_*.py`, `chat_template.jinja`, `preprocessor_config.json`, `tokenizer.json`; `config.json` differs only in key order and `transformers_version` 4.55.0→4.55.4; `added_tokens.json` lists `<|TEXT_START|>`/`<|TEXT_END|>` (101314/101315), already present in both `tokenizer.json` files. |

Convert:

```bash
python models/convert-paddleocr-vl-to-gguf.py --model PaddlePaddle/PaddleOCR-VL-1.8 \
  --revision ca6cbfe01cd8f7a226fdc4d0fcfed35f81695e0f --name PaddleOCR-VL-1.8-0.9B \
  --output paddleocr-vl-1.8-f32.gguf --dtype f32
```

The converter now records `paddleocr_vl.source.revision`,
`paddleocr_vl.source.safetensors_sha256` and the template's generation prompt
(`paddleocr_vl.generation_prompt`).

## Audit of the native path against the upstream remote code

Read from the pinned `modeling_paddleocr_vl.py` / `image_processing_paddleocr_vl.py`
(identical for 1.6 and 1.8):

1. **Vision position embedding.** `PaddleOCRVLForConditionalGeneration.forward`
   calls the vision tower with `interpolate_pos_encoding=True`, so each image adds
   `position_embedding` (27×27) resized with `F.interpolate(bilinear,
   align_corners=False)` to `(grid_h, grid_w)`. `packing_position_embedding` is
   only used when interpolation is off. Native has always added
   `packing_position_embedding[0..N-1]`. Opt-in original path:
   `CRISPEMBED_PADDLEOCR_VL_INTERP_POS=1`.
2. **Preprocessing.** Upstream `smart_resize` rescales the other side
   proportionally when a side is below 28 px, uses Python half-to-even `round`,
   has no `max(factor, …)` clamps, and resizes through transformers → Pillow
   bicubic on uint8. Native used the generic Qwen preprocessor (round-half-away,
   clamps, torchvision-style antialiased float resize). Opt-in original path:
   `CRISPEMBED_PADDLEOCR_VL_PREPROC=1`.
3. **Chat template.** v1.0 ends with `"Assistant: "`; 1.5/1.6/1.8 end with
   `"Assistant:\n"`. Native always used `"Assistant: "`. New GGUFs carry the
   template's literal; legacy GGUFs (including the published 0.9B/1.6 files) keep
   `"Assistant: "`. `CRISPEMBED_PADDLEOCR_VL_TEMPLATE_V15=1/0` forces either.
4. **Decoding.** Upstream is plain greedy (`do_sample=False`, no penalties). The
   wrapper's production default adds `no_repeat_ngram=3`; the suite measures both.

All three gates are default-off. Nothing has been promoted; see
[environment variables](environment-variables.md#paddleocr-vl-original-fidelity-gates-qwen2vl_ocr).

## Validation protocol

`.github/workflows/paddleocr-vl.yml` (`model_check=true`) on hosted CPU:

1. Pinned download, SHA-256 check, F32 and F16 conversion.
2. Per case in `tests/fixtures/paddleocr-vl/cases.json`, **freeze the original
   first**: `tools/paddleocr_vl_validate.py reference` runs the upstream remote
   code (transformers 4.55.4, F32, eager attention), records input IDs, grid,
   completion IDs, EOS/cap, raw and processed text, cold/warm timing, and in a
   separate untimed pass (which must reproduce the output) dumps every stage:
   `input_patches`, `vis_patch_embed`, `vis_layer_0..26`, `vis_post_layernorm`,
   `vis_merger_output`, `input_ids`, `mrope_positions`, `llm_embed`,
   `llm_layer_0..17`, `llm_final_norm`, `llm_logits_last`.
3. `test-paddleocr-vl-stage-diff` feeds the reference patches/ids into the
   native graph and checks every stage once, finite, `max_abs ≤ 0.002` and
   per-row `cos ≥ 0.99999`, ids/positions exact, plus first-argmax.
4. `test-paddleocr-vl-run` + `validate compare` run native preprocessing,
   tokenization and greedy decode, and report exact input-ID / completion-ID
   equality, first differing index, EOS/cap, CER/WER versus the original and
   versus gold where available, native-vs-original pixel values, and same-host
   warm timing.

Arms: `default`, `interp-pos`, `original` (interp + preproc),
`original-legacy-template`, `original-production-decode`, each for F32 and F16.

## Status

Tooling and gated native paths are written; **no model run has happened yet**.
Output quality of 1.8 in CrispEmbed is unverified. No registry alias or published
GGUF exists for 1.8; that follows only after the suite is reviewed and the
owner approves publication.
