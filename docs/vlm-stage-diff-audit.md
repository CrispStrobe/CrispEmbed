# VLM stage-diff coverage audit — 20 December 2026

Scope: the non-qualifying document-VLM ports in the
[20 December shared panel](../tests/results/vlm-runtime-panel-20261220.json), plus the
already experimental Unlimited-OCR-2 engine. This is a source/receipt audit of what
`crispembed-diff` and related reference tools actually compare. It does not promote a
model, default, alias, artifact or release.

## Summary

| Port / checkpoint | Reference and comparator | Existing granularity | Gaps found | Current disposition |
|---|---|---|---|---|
| **OvisOCR2 F16** (`ATH-MaaS/OvisOCR2@cbdede82`) | `tools/dump_ovisocr2_reference.py`, `tests/test_qwen35_decoder.cpp`, `tests/test_qwen35_vision.cpp`, `tests/test_qwen35_delta.cpp`, `tests/test_ovisocr2_ffn.cpp`; actual `crispembed-diff::Ref` via shared `qwen35_compare` | **943 frozen original fields**; evals report 37 vision comparisons, 183–189 decoder stages per arm, 12 delta stages, all recurrent/full-attention cache states, logits, argmax, generated score vectors and confidence checks. Vision probes cover norm1/qkv/pooled/attention/norm2/up/activation/down at blocks 5 and 11; layer outputs cover all 12 vision and 24 decoder blocks. | Per-layer decoder FFN sub-stages are not in the 943-stage set (first-layer FFN is separately attributed); vision internal probes are only blocks 5/11; the frozen 2048-patch boundary still fails six composed norm stages. | F16 exact on the qualified `<=1024` crop profile; Q8/Q4 rejected; larger pages remain unqualified. |
| **MinerU2.5-Pro-2604 F16** (`opendatalab/MinerU2.5-Pro-2604-1.2B@d3f5e08d`) | `tests/mineru25_diff.cpp` + `tools/mineru25_validate.py reference --dump-reference`; existing receipts under `tests/results/mineru25/` | 64 stages: input patches, vision patch embed, 32 vision block outputs, merger output, input IDs, mRoPE positions, LLM embed, 24 decoder block outputs, final norm and **last prompt logits only**. | No per-layer norm/QKV/attention/FFN stages, no KV/cache states, no per-generated-position logits. New opt-in `--fine-stages` adds 360 stages (424 total) using actual HF hooks and the shared C++ graph; default 64-stage protocol is unchanged. Hosted fine-stage validation completed on the formula case (424/424 stages observed once, finite). | Strict v1 fails on 8/8 cases; v2 budget passes 4/8; the new fine 424-stage replay also exposes two sub-layer v2 exceedances (`vis_layer_18.mlp`, `vis_layer_24.mlp`) that the coarse 64-stage v2 gate passed. |
| **LightOnOCR-2-1B Q4_K/F16** (`lightonai/LightOnOCR-2-1B@be7c4131`) | `tools/dump_lightonocr_reference.py`; `tests/test_lightonocr.cpp`; `tests/lightonocr3_trace.cpp` observer | **No committed original/native stage-diff result for LightOnOCR-2.** The legacy dumper is a partial manual safetensors vision-only script (defaults to two vision layers; no real HF processor/forward hooks, no decoder or logits; now emits an explicit warning). `tests/test_lightonocr.cpp` is a smoke test; the `lightonocr3-trace` observer rejects non-profile3 checkpoints. | No fine-grained original-vs-native per-stage comparison, no all-layer vision/decoder/norm/attention/FFN/KV/logit reference for the current LightOnOCR-2 path. Matched upstream Transformers README/bf16 evidence (`tests/results/vlm-upstream-matched-20261220.json`) shows the panel form failure was the 1024-token cap (form 1.84% at 4096 and 30.76% at 1024 control), while degraded is 13.20/16.29% native vs 3.09–3.51% upstream (upstream still misses 3%). | Form failure is the cap; clean/table pages are close to upstream; degraded has a real native gap beyond upstream's near-gate 3.09–3.51%. Build a real LightOnOCR-2 trace before attributing further numerical differences. |
| **Qwen3-VL-2B** (`Qwen/Qwen3-VL-2B-Instruct`, published F16/Q8/Q4 GGUFs) | `tools/ci-heavy/qwen3vl_stage_diff.py` using real Transformers forward hooks; shared `qwen2vl_ocr.cpp` diff path | Existing script captures patch-embed/no-position, 24 vision block outputs, mRoPE positions, LLM embed, 28 decoder block outputs, deepstack post-add stages and final norm. No committed current-result receipt under `tests/results`; the script now pins the Qwen model/GGUF revisions and records hashes/versions for a future receipt. | No attention/FFN/norm sub-stages, no logits, no KV/cache or per-position decode logits. New `--fine-stages` captures 340 additional stages (6 per vision block + 7 per decoder layer) plus `llm_logits_last` and enables the shared C++ fine-stage diff path via `CRISPEMBED_QWEN2VL_FINE_STAGES=1` without changing production defaults. | Matched upstream Transformers README/bf16/GPU panel evidence (`tests/results/vlm-upstream-matched-20261220.json`, 1 MP) is 1.61% mean / 6.80% max greedy and 1.50% / 6.19% sampled (table 0.0%, form 1.84–1.88%, degraded 6.19–6.80%); fresh source `e7b348299` F16 (4.79% mean; form 8.08%, degraded 6.80%, table 10.72%) and Q8_0 (table 10.72%, same text as F16) still fail form/table/German/Kafka, and F16/Q8_0 identically diverge from upstream at table token 53. Degraded matches upstream at 6.80% and misses 3% upstream too; this is a current-source port/preprocessing/numeric gap (not explained by weight precision); do not claim stage parity until a receipt is frozen. |
| **InternVL2-1B Q8_0/Q4_K** (`OpenGVLab/InternVL2-1B@0d75ccd1`) | `tools/ci-heavy/internvl2_fresh_compare.py` + `tools/dump_internvl2_upstream_reference.py`; receipts `vlm-runtime-internvl2-fresh-20261217.json` and `gelu-erf-*` | Per-tile 217 stages on `simple_form` (7 tiles) and 109 on `simple_table` (3 tiles): patch embed, 32 vision layers, pixel unshuffle, projector output per tile; assembled `image_embeds`; LLM embed, 24 decoder layer outputs, output norm and completion-position logits. | No per-vision-layer attention/FFN/norm internals, no per-decoder-layer attention/FFN/norm stages, no KV-cache stages; stage diff is teacher-forced on fixed inputs. | F16 matches retained upstream normalized text on the two pages, but strict stage cos `>=0.999` fails from vision layer 0/17; exact-erf/F32 gates remain opt-in; upstream F32 itself averages 12.41% CER on the six-page panel. |
| **Unlimited-OCR-2 F16/Q8** (`baidu/Unlimited-OCR-2@04647c7a`) | `tools/dump_unlimited_ocr_reference.py` vision hooks; `tools/kaggle/unlimited-ocr2-q4k/panel.py` 58-stage retained-trace protocol; `src/unlimited_ocr.cpp` diff hooks | Paired same-host F16 traces: 58 typed stages per page from first prefill (12 full layer outputs, final norm, first unguarded logits, plus 16 rows of MoE router-input/expert-ID/gate/up per MoE layer); assembled vision outputs are also compared byte-for-byte. Vision reference dumper has 12 SAM blocks, neck/output, 24 CLIP layers, fused features, projector and vision features. | There is **no original intermediate gold** for the four-page trial; 58-stage comparisons are F16-control vs candidate, only first-prefill rows (not every decode step) and selected 16-row MoE projection slices (not exhaustive operators). Native CLIP debug paths mark/compare only first two CLIP layers unless `UOCR_CLIP_DBG`; decoder per-layer attention/FFN/cache sub-stages are not in the 58-stage protocol. | F16 matches the pinned original trial IDs/text; Q8 matches F16 normalized/body text 8/8 real+held-out pages but differs in 1-px boxes; CORD receipt failures also occur in the original Python stream and remain document-quality failures. |

## Earlier native evidence interpreted carefully

- **MinerU**: `tests/results/mineru25/native-parity.json` shows strict v1
  `fail(1)` on all eight cases; the magnitude-aware v2 budget passes
  `formula`, `table`, `japanese`, `arabic` and fails `receipt`, `german`,
  `layout-page`, `layout-rot90`. `layout-rot90` also fails decode on three arms.
  The 64-stage result therefore cannot be described as complete numerical pass.
  The new `--fine-stages` extension was validated on the formula case at source
  `313997405`: 424/424 stages were observed once and finite; strict v1 failed
  89 stages with first `vis_layer_19` (`max_abs 0.0020198822`), and v2 failed
  `vis_layer_18.mlp` (`rel_rms 1.01189631e-5`, `max_abs 0.00153303146`,
  `cos_min 0.999999642`) and `vis_layer_24.mlp` (`rel_rms 1.06465145e-5`,
  `max_abs 0.000788807869`, `cos_min 0.999999881`). Since the coarse
  `native-parity.json` formula entry recorded v2 pass, the finer capture found
  real sub-layer budget exceedances rather than just renamed stages.
- **Qwen3-VL**: `PLAN.md` explicitly records that full stage coverage for the
  current variant is open. Historical port fixes (default system prompt,
  `qwen3vl.*` preprocessing keys, deepstack injection one layer early) were
  validated with the old hook script and recorded in `HISTORY.md`; they are not
  a substitute for a current-source, all-stage receipt. Fresh F16/Q8_0 panel
  evidence at `e7b348299` (`tests/results/vlm-followup-20261220.json`) still
  fails form/table/German/Kafka against the matched upstream Transformers
  README/bf16 1 MP run (`tests/results/vlm-upstream-matched-20261220.json`,
  1.61% mean greedy / 1.50% sampled, table 0.0%): both native arms share the
  same first divergence from upstream greedy on table at generated token 53
  (`[15, 12984]` upstream vs `[15056]` native), form token 46, degraded token 2,
  German token 71 and Kafka token 154, while native degraded 6.80% matches
  upstream greedy 6.80% (both miss 3%). Higher weight precision therefore does
  not close the form/table/German/Kafka gap; the new fine-stage capture is the
  bounded next diagnostic. The processor-default 16M cap OOMed on T4 form
  (29.70 GiB allocation), leaving a larger-GPU default-resolution reference
  open.
- **InternVL2**: `vlm-runtime-internvl2-fresh-20261217.json` reports decoded
  exactness (identical completion IDs and normalized text) on both retained
  pages for F16/Q8_0, but strict stage failures beginning at
  `vis_layer_0_t0` (max-abs) / `vis_layer_17_t0` (cosine). The gated erf/F32
  experiments remove all `cos_min < 0.999` stages on F32/erf for the two test
  pages, while Q8 retains quantization residual and changes decoded output on
  `simple_form`. That is an explicitly gated diagnostic, not a default.
- **OvisOCR2**: `ovisocr2-model-audit.json` has 943 frozen fields, 14 native
  arms, 37 vision comparisons per arm with four raw strict-0.002 vision flags
  (calibrated backend budgets pass), and 189 stages on the native-frontend
  decoder arm. `ovisocr2-larger-inputs.json` shows the 2048-patch boundary
  passes 8/14 arms with six composed norm failures at max-abs
  `0.003945589/0.004386902` (F32/F16) while decoded IDs/text/EOS remain equal.
  This is why a larger full-page bound cannot be inferred from decoded quality
  alone.
- **LightOnOCR-2**: the resize audit contains decoded text/token-prefix
  comparisons on table and form only (bilinear and bicubic; F16/Q4_K; upstream
  decoding matches the first 1024 form tokens / all 626 table tokens).
  `vlm-runtime-audit-20261216.json` records an original CUDA F32 table/form
  replay (`table` CER 0, `form` 4096-cap CER 0.0179) and partial CPU reference
  attempts that hit their deadlines. Neither is a stage-by-stage
  `crispembed-diff` result.

## Fine-stage extension added by this lane

- `src/qwen2vl_ocr.h` gains an opt-in `fine_stage_observer` context flag.
  `src/qwen2vl_ocr.cpp` marks and emits, only when requested:
  - vision per block: `norm1`, `qkv`, `attn`, `post_attn`, `norm2`, `mlp`;
  - decoder per layer: `attn_norm`, `attn`, `post_attn`, `ffn_norm`,
    `ffn_gate`, `ffn_up`, `ffn`.
- `tools/mineru25_validate.py reference --fine-stages` adds the corresponding
  real-Transformers hooks and writes `mineru25.fine_stages=1` in the reference
  GGUF. `tests/mineru25_diff.cpp` automatically requires the 360 additional
  stages when that metadata is present (424 total), keeping old references at
  the original 64-stage contract.
- `tools/ci-heavy/qwen3vl_stage_diff.py --fine-stages` adds the same hooks for
  Qwen3-VL (340 additional stages: 6×24 vision + 7×28 decoder), also records
  `llm_logits_last` from the real forward, passes
  `CRISPEMBED_QWEN2VL_FINE_STAGES=1` to the CLI diff, and relies on the shared
  graph/name emission. The env flag is default-off and is documented in
  `docs/environment-variables.md`; it changes no production output.
- The new flag is a capture densification, not a new numerical waiver: existing
  `0.002`/`0.99999` gates and all historical failures remain unchanged.

## Practical conclusion

Existing `crispembed-diff` evidence does exist for every non-qualifying port
except LightOnOCR-2, but it is not uniformly fine-grained. OvisOCR2 and
InternVL2 already localize layer-level divergences well; MinerU and Qwen3-VL
were layer-only and now have opt-in sub-layer capture; Unlimited-OCR-2 is a
paired F16 trace with no original intermediate gold; LightOnOCR-2 still needs
a real-pinned original/native stage harness before designating a first
diverging stage.
