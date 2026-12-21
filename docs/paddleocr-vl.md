# PaddleOCR-VL (0.9B recognizer) — native port notes

PaddleOCR-VL 0.9B (v1.0), 1.5, 1.6 and 1.8 share one recognizer architecture:
NaViT/SigLIP vision tower (27 layers, 1152-d, 2-D vision RoPE + learned 27×27
position table), a projector (LayerNorm → 2×2 merge → Linear → GELU → Linear) and
an ERNIE-4.5-0.3B decoder (18 layers, 1024-d, head_dim 128, 16/2 GQA, MRoPE
16/24/24). It runs on the shared `qwen2vl_ocr` engine. The 1.8 release changes
recognizer **weights only**; its new layout model (PP-DocLayoutV4) is a separate
model with a [native F32 engine](pp-doclayout-v4.md).

## Published 0.9B and 1.6 files on CPU, 21 December 2026

These older files now use upstream position interpolation by default.
Set `CRISPEMBED_PADDLEOCR_VL_INTERP_POS=0` to restore the older lookup
without changing the file. On six fixed pages, mean CER fell from
112.36% to 6.50% for 0.9B Q8 and 153.44% to 8.61% for Q4_K. Version
1.6 improved at F16, Q8 and Q4_K too. The 1.6 Q4_K table regressed
by 0.44 percentage points. See the [paired measurements](ocr-portfolio-status.md#paddleocr-vl-position-interpolation)
for all five files. All 16 additional comparisons improved on total
character error, but three of four form runs increased digit errors.
Validate amounts and identifiers separately before using extracted
values. Files marked with the `upstream-1.5` runtime profile
already enable interpolation. These measurements do not establish parity
for other processors, template variants or GPU backends.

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
4. **Patch order (found by the stage diff).** The upstream processor emits
   raster `(grid_h, grid_w)` patches; vision RoPE ids are raster
   (`arange % hw` → `//w`, `%w`) and the projector merges 2×2 from raster.
   Native always used Qwen's 2×2 merge-block order for patches, RoPE table and
   merger — self-consistent for the legacy preprocessor, wrong for raster input.
   `context::vision_raster_layout` now follows the input: raster when
   `CRISPEMBED_PADDLEOCR_VL_PREPROC=1` (and in the reference-fed stage test),
   merge-block otherwise (unchanged). The interpolated position rows are written
   in the input's order.
5. **Tokenizer dummy prefix (found by the decoded comparison).** The 1.5+
   `tokenizer.json` normalizer only maps `' '`→`▁`; it does not prepend `▁`.
   Native SentencePiece added a dummy prefix per segment (`▁User`, `▁O`)
   where the original has `User`, `O`. New GGUFs record
   `tokenizer.ggml.add_space_prefix` from the normalizer (false for 1.8);
   legacy GGUFs keep the prefix.
6. **Exact ops (found from stage-error growth).** The vision MLP's
   `gelu_pytorch_tanh` runs through CPU `ggml_gelu`, an fp16 lookup table;
   upstream evaluates it in F32. The projector `pre_norm` is upstream
   `LayerNorm(eps=1e-05)`; native used 1e-6. Opt-in:
   `CRISPEMBED_PADDLEOCR_VL_EXACT_OPS=1`.
7. **Decoding.** Upstream is plain greedy (`do_sample=False`, no penalties). The
   legacy wrapper default adds `no_repeat_ngram=3`; the upstream-profile
   checkpoints now default to 0. The suite measures actual default and explicitly
   forced 0, 3 and 8 separately.

The measurements below predate the change to interpolated positions. See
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

## Run log (hosted CPU, retained artifacts)

| Run | Source | Result |
| --- | --- | --- |
| [47125953677](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47125953677) | `1677f621` | Conversion correct (F32 `a45fbb96…`, F16 `b670d91b…`, 609 tensors, metadata incl. `"Assistant:\n"`). All five original references failed before any forward: tokenizer load needs `protobuf`. `general.source` recorded the local snapshot dir (would fail the stage identity check). Retained as initial failure. |
| [47133630699](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47133630699) | `32e172b3` | All 5 references captured. Stage diff, all cases, F32 and F16: `default` first fails at `vis_patch_embed` (fox F32 max_abs 82.05, cos_min 0.3676); `interp-pos` makes `vis_patch_embed` pass (max_abs 7.6e-6, cos 1.0) and the first failure moves to `vis_layer_0` (max_abs 13.95, cos_min 0.9611) → patch-order deviation 4. `input_ids` and `mrope_positions` exact. Native preprocessing with `PREPROC=1`: bit-exact pixel values (japanese-print, 470,400 values, max_abs 0). Input IDs differ at `User`/`OCR` → tokenizer deviation 5. Most decode arms crashed in the comparator on a non-UTF-8 native byte (fixed); the surviving japanese-print F16 arm decoded garbage (CER 1.0), as expected with the vision divergence. |

| [47144867703](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47144867703) | `fdbecd6c` | **`original` arm (INTERP_POS+PREPROC, metadata template/prefix): 4/5 cases identical to the original** — input IDs, completion IDs, text, EOS — for fox, german-line, fraktur-strip, formula, in F32 and F16. japanese-print: IDs equal, one close-call token differs at step 24 (native omits a `\n`, CER 0.0208 vs original and gold; original matches gold). `default` (gates off): CER vs original fox 0.44, formula 0.368, fraktur 0.190, german 0.074, japanese 0.021. `original-legacy-template` (`"Assistant: "`): fox 0.24, formula 0.29 → the 1.5+ template matters. `original-production-decode` (no_repeat_ngram 3) equals `original` on all 5. Stage diff (`interp-pos`): no structural divergence — every stage cos_min ≥ 0.99982; `llm_logits_last` max_abs ≤ 9.3e-4, cos 1.0, first argmax equal on all cases; strict 0.002 first exceeded at `vis_layer_6..8` (fox F32 vis_layer_8 max_abs 0.00221, rel_rms 9.4e-5), growing to rel_rms 1.65e-3 at `vis_layer_26` (ref RMS ≈ 51) → deviation 6. Warm CPU (4 threads, same host): F32 native/original fox 5.77/4.71 s, german 4.39/3.46, japanese 6.88/6.16, fraktur 11.03/12.61, formula 5.08/4.17; F16 2.6–3.6× slower than F32 on CPU. |
| [47154131370](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47154131370) | `920e5c1e` | New `original-exact-ops` arm (INTERP_POS+PREPROC+EXACT_OPS). Decoded output identical to the `original` arm on all 5 cases in F32 and F16: 4/5 identical to the original, japanese-print still omits the step-24 `\n` (CER 0.0208). Stage error drops sharply (F32, `interp-pos` → `exact-ops`): `vis_layer_8` max_abs 2.2e-3–4.2e-3 → 7.9e-6–2.9e-5; `vis_merger_output` 9.2e-3–2.4e-2 → 2.2e-5–1.3e-4 (now within 0.002); `llm_logits_last` 6.9e-4–3.7e-3 → 1.2e-5–2.2e-5; `vis_layer_26` rel_rms 1.65e-3 → 2.4e-6–1.0e-5. The only strict-budget failures left are late vision layers (first at `vis_layer_26` on 4/5 F32 cases, `vis_layer_17` on fox) plus `vis_post_layernorm`, all at rel_rms ≤ 1e-5 on activations with RMS 32–63 (F32 summation-order level); F16 adds `llm_final_norm`/`llm_layer_17` at ≤ 2.3e-3. Warm CPU F32 cost of EXACT_OPS vs `interp-pos`: +5–9 % (fox 6.80 vs 6.28 s). |

| [47167099379](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47167099379) | `9504f286` | japanese-print only, with reference per-step margins. The original's step-24 choice `\n` (23) over 96715 has margin **3.235 logits** (the smallest of the request) — far beyond native logit error (≤ 2.2e-5), so the drop is not numerical. Cause: `test-paddleocr-vl-run --plain-greedy 1` called `qwen2vl_ocr_set_generation_params`, which is TeleOCR-only and returned 0, so every earlier "plain greedy" PaddleOCR arm still ran the wrapper's `no_repeat_ngram=3`; both lines end `…テスト` + `\n`, so the trigram ban removed the second newline. Harness defect, retained; the runner now sets `CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM=0` before init for plain greedy and records it. This also shows the production default (`no_repeat_ngram=3`) itself costs a legitimate repeated newline on this fixture. |
| [47174665297](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47174665297) | `b0a73505` | First run with true plain greedy (`no_repeat_ngram` 0). **`original` and `original-exact-ops`: 5/5 cases identical to the original in F32 and F16** — input IDs, completion IDs, text, EOS; all gold CER 0 (fox, german-line, japanese-print). `interp-pos` alone (legacy preprocessing, pixel max_abs 1.34–2.0) is also 5/5 identical. `default` (gates off; metadata template/prefix active): CER vs original fox 0.50, formula 0.368, fraktur 0.232, german 0.074, japanese 0. `original-legacy-template` (`"Assistant: "`): input IDs differ by design; fox 0.24, formula 0.29, german 0.019. `original-production-decode` (`no_repeat_ngram=3`): 4/5 identical, japanese-print drops the repeated newline (CER 0.0208 vs original and gold). Warm CPU native/original, same host, 4 threads: F32 fox 5.84/4.85 s, german 4.59/3.78, japanese 7.13/6.59, fraktur 11.85/13.05, formula 5.24/4.38 (0.91–1.20×); EXACT_OPS adds 2–6 %; F16 2.5–3.2× slower than F32 on CPU. |
| [47188544152](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47188544152) | `49ff3fdf` | **1.6** (`PaddlePaddle/PaddleOCR-VL-1.6@132c45f5`, freshly converted F32/F16, same suite). `original` and `original-exact-ops`: **5/5 identical to the original** in F32 and F16 (fox gold CER 0.02 for both original and native). `default` (gates off): fox 0.24, german 0.370, formula 0.667, fraktur-strip **2.725 with no EOS** (runaway to the token cap; 31.0 s vs 11.6 s), japanese 0. Production decode (`no_repeat_ngram=3`): japanese drops the repeated newline (0.0208), others identical. The legacy native path is therefore materially wrong for 1.6 as well. |
| [47207804883](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47207804883) | `2a066f38` | Profile build (`paddleocr_vl.runtime_profile = upstream-1.5`, no env vars): **`default` 5/5 identical to the original in F32 and F16** (input IDs, completion IDs, text, EOS; gold CER 0). `legacy` (all three gates `=0`) reproduces the pre-change numbers exactly (fox 0.50, formula 0.368, fraktur 0.232, german 0.074, japanese 0) — the old path is kept and reachable. `default-production-decode` (`no_repeat_ngram=3`): japanese still drops the repeated newline. Warm CPU F32 default vs legacy: +2–11 % (fox 6.72 vs 6.60 s, fraktur 11.63 vs 10.43 s). |
| [47208191319](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47208191319) | `bd41f6af` | `no_repeat_ngram` A/B on long pages (1.8, profile build, F32 and F16 identical in every cell). **two-column-page** (448×576, 1024-token cap): n=0 (`default`) identical to the original, EOS, gold CER 0.0540 (= original); n=3 (production) CER 0.0117 vs original, gold 0.0543; n=8 identical to the original. **historical-receipt** (352×704): n=0 identical to the original, EOS, gold CER 0.0352 (= original); n=3 CER **0.2641** vs original, gold **0.2852** (8× worse); n=8 CER 0.0092 vs original, gold 0.0430. japanese-print: n=0 and n=8 identical, n=3 drops the repeated newline (0.0208). No arm looped; every profile arm reached EOS. `legacy` (gates `=0`): two-column 0.9963 vs original; receipt 2.4993, **no EOS** (runaway to the cap). Conclusion: the ban only removes legitimate repeats (receipt rows, repeated digits, line endings) on these pages and the original model does not need it; any n>0 departs from upstream greedy. Warm CPU F32 n=0/n=3/n=8: two-column 47.1/45.1/45.4 s, receipt 32.8/29.1/32.5 s (original 57.5/42.3 s). |
## Status

Owner decision (3 December 2026), implemented: the converter records
`paddleocr_vl.runtime_profile = "upstream-1.5"` for the 1.5+ family (template
`"Assistant:\n"`, no SentencePiece dummy prefix). For those GGUFs
`INTERP_POS`, `PREPROC` and `EXACT_OPS` default on (`=0` restores each legacy
path); every other GGUF, including the published 0.9B and 1.6 Q8_0/Q4_K
files, keeps the legacy default. Basis: with these gates native decodes
identically to the original on all five cases, F32 and F16, for 1.8
(47174665297) and 1.6 (47188544152); gates off reaches CER 0.50 (1.8) and a
runaway non-EOS output (1.6 fraktur-strip). EXACT_OPS changed no decoded output
on the fixtures and costs 2–6 % CPU; it is bundled for numerical parity
(stage rel_rms ≤ 1e-5). Raw strict 0.002 flags on late vision layers are
retained.

Decode policy (19 December 2026): GGUFs marked with the same
`paddleocr_vl.runtime_profile = "upstream-1.5"` now select plain greedy
(`no_repeat_ngram=0`) by default; legacy GGUFs keep their previous behavior.
The explicit `CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM=3` override restores the
legacy policy. The long-page A/B (47208191319) favours 0 for the profile
(n=3 receipt gold CER 0.285 vs 0.035; n=0 identical to the original on long
pages). The separate loop-stop and output/context bounds remain unchanged.
The full-model suite retains forced n=3 as its own arm and gates the actual
production default against the explicitly forced greedy output on identical
pixels, prompt/IDs, raw text, EOS and cap. This changes neither weights nor
the published alias. New-source hosted model replay remains pending.

Open: Q8_0/Q4_K against the frozen F32
reference; 1.8 F16 is published (run 47223724134) at
`cstr/paddleocr-vl-1.8-GGUF@b922e8c1`, byte-identical to the qualified file
(`fc609369…`), with registry alias `paddleocr-vl-1.8` (SHA-pinned); Q8/Q4 only
after their check. Republishing the 1.6 aliases with the profile is a separate decision.


## Experimental persistent decoder graph — 19 December 2026

The shared decoder already has an opt-in persistent graph for TeleOCR and
MinerU. A new default-off `CRISPEMBED_PADDLEOCR_VL_REUSE_DECODE_GRAPH=1`
reuses that path only for the upstream-1.5 Paddle profile with F16 KV storage.
Within each 256-token attention bucket it updates the token, position, cache
row index and valid-prefix mask without rebuilding the graph every token.
No quantized cache, other OCR model, or legacy default changes. This is
single-sequence graph reuse, **not continuous batching**.

The optional `decode_graph_ab` workflow-dispatch input adds a matched arm in
the pinned original-first CPU suite. Both arms enable the benchmark counter
and explicitly select plain greedy. The new comparison rejects changed
decoded IDs/raw text/EOS/cap, unstable resident repeats, silently skipped
candidate execution, or missing per-run proof of reduced graph constructions.
Record warm latency independently; no performance or GPU parity claim yet.
The candidate must remain opt-in pending actual CPU and CUDA/Metal replay.


## Owned output-state foundation — 19 December 2026

The shared Qwen2-VL family now groups all last-request output into an
`owned_result` value (raw/processed byte strings, prompt/completion IDs,
selected-token confidences, grid, effective output cap and independent
success/EOS/cap flags). The internal C++ `qwen2vl_ocr_recognize_owned` API
copies that value on success and clears the destination on failure; callers
can retain it beyond the next request or engine destruction, including
an explicitly successful blank. Existing C entry points still return their
borrowed context-owned buffers with the same invalidation contract. The
model-free ownership controls and pinned native runner verify value
isolation and matching C diagnostics. Hosted full-model replay is pending.

The legacy scalar context still requires exclusive access. Its prompt,
scratch buffers, scheduler and KV belong to that context.

## Continuous batching

Enable `CRISPEMBED_PADDLE_BATCH=1` for the [C API](../src/paddle_batch.h)
and its Rust and Dart bindings. Use one engine per device. Submit copied
images and prompts, drive `crispembed_paddle_step` from one thread and
poll or cancel individual handles from other threads. Release each handle
after reading the result. Unfinished handles become cancelled at engine
destruction. Completed results survive engine destruction.

A single model serves 1–16 active sequences with independent F16 or F32
device KV. The waiting queue holds at most twice the slot count and 256 MiB
of input pixels. Vision and prefill pack matching grids and prompt lengths
within 4096 patches and 2048 tokens per group. Decode shares the projection,
MLP and output matrices across mixed lengths. Attention, positions and
history remain sequence-local. A turn can refill slots before longer jobs end.
EOS requires the sampled terminal token 2, including at the output limit.
Limits, repetition, cancellation and errors are distinct outcomes.

For the [document path](paddle-document.md), also enable
`CRISPEMBED_PP_DOCLAYOUT_V4=1`. The real F16 CPU
[regression evidence](../tests/results/paddleocr-vl/1.8/continuous-cpu.json)
covers text, formula, cancellation, reuse and table output. Run
`bash tools/check_paddle_document.sh build NEW_DIR --require-gpu` on a GPU
build to compare the same 41 token IDs, prompts, outcomes and per-token
confidences against a forced CPU control and the pinned greedy oracle.
The absolute tolerance for paired confidences is 0.002.

`crispembed_paddle_batch_placement_v1` counts packed groups after synchronous
execution. It checks every shared vision, prefill and decode projection
(including the merger), flash attention, paired per-layer decode cache reads
and independent KV writes. A CPU fallback in any measured class or a known
software renderer fails the hardware gate. Heterogeneous document crops may
share only decode. The batch fixture requires all three phases. The counters
exclude preprocessing, host rearrangement, sampling and transfers. They
provide no throughput measurement.

The manual `gpu_check` input of the PaddleOCR-VL workflow runs from
`main` on a provisioned self-hosted runner with `crispembed-paddle` and
the matching `cuda`, `metal` or `vulkan` label. The default is `none`.
On Windows, provision Git Bash, the selected CUDA or Vulkan SDK, and a
compatible driver and compiler. The workflow places the Release test
executables and ggml DLLs together and checks the requested backend against
the observed backend for every capture.
For a short synthetic Vulkan diagnostic on a machine configured exclusively
with Mesa lavapipe, build with `-DGGML_VULKAN=ON` and run
`GGML_VK_VISIBLE_DEVICES=0 build/test-paddle-sequence --software-vulkan`.
This mode requires a software Vulkan device and zero hardware counts.
The [HTTP worker](paddle-server.md) can also serve the same native batch
from one dedicated thread. The scalar route remains the default.
