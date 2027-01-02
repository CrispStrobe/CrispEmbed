# CrispEmbed plan — open work

[Corpus OCR throughput programme](OCR-THROUGHPUT-PLAN.md): scoped native batching, layout, fidelity, adaptive scheduling and quality-constrained GPU benchmark tasks (2026-12-19).

## Shorter waits for ordinary CI — 26 December 2026

- Verify [#365](https://github.com/CrispStrobe/CrispEmbed/pull/365) on
  the hosted runners. Check the selected Rust and both WASM builds,
  shallow PR comparison, pinned submodules and the slim runner scan.
  Keep all build targets and full validation on uncertainty.
- Separate queue delay from job duration. Measure the effect of one
  checkout, a single comparison fetch and reuse of compiled test globs.
  Compare several runs before generalizing. Preserve release, publication
  and research runs. Keep [Lector](https://github.com/CrispStrobe/CrispEmbed/pull/363)
  and [alignment](https://github.com/CrispStrobe/CrispEmbed/pull/362) separate.

## OCR work lanes

**22 December 2026.** Claim one ID and one model/precision where a row
lists several. Use **PUB-01** for distribution, **DET-01** for
missing text regions, or **QNT-01** for quantization. Those three can run
concurrently with separate model files, reports and workers. A row is
open unless claimed, parked or marked as waiting. Priority orders the work,
not the strength of the evidence.

Read the [OCR protocol](docs/ocr-agent-protocol.md) before dispatch.
Use the [portfolio report](docs/ocr-portfolio-status.md), [alias hashes](tests/results/ocr-portfolio/registry-pins.json),
[reference index](tests/results/ocr-portfolio/reference-index.json) and
[dated results](HISTORY.md#ocr-evidence-through-22-december-2026) to select
a control. The historical 96-alias coverage table predates registry changes.
Verify the actual current file behind an alias. The [compact gates](#compact-ocr-support-and-quality-gates)
below still apply. Prefer hosted CPU. Coordinate any Colab GPU use in the claims table. Local A1000 and Kaggle GPU
runs are deferred. Keep model transfers off the local connection.

### OCR claims

Use this table for OCR in place of dated activity tables lower down.
Publish a small claim on main before starting implementation or dispatch.
Recheck main and active jobs after claiming. Reserve exact shared paths or
symbols here, including dataset paths. Keep unrelated work on separate branches.
Record the commit tested in the receipt even if the branch moves.

| ID and variant | State | Branch and base SHA | Files, symbols and artifact prefix | Job or dependency | UTC checkpoint and next action |
|---|---|---|---|---|---|
| OCR hosted gate closure | Done (PR [#484](https://github.com/CrispStrobe/CrispEmbed/pull/484); hosted runs 53274192655 WASM + 53275545112 full-cpu) | `feat/ocr-gates-20270102` from `46091bb21` | `examples/cli/main.cpp` alias resolution for `--flatten-page`/`--table-detect`, `tests/test_ocr_consumer_download.py`, `tests/regression/manifest.json`, `tests/test_wasm_ocr_line_models.js`, `.github/workflows/build-wasm.yml` | Hosted Build WASM + OCR regression dispatch | 2027-01-02 UTC. All hosted OCR runner checks green; docs/open-gates updated. |
| Salamanca CANINE CPU profile | Active | `audit/salamanca-canine-cpu-profile` from `b6b2e964b` | `src/salamanca_canine.cpp`, `tests/results/salamanca-cpu-profile/` | Colab CPU, released Q8_0 and pinned GGML | 2027-01-02 UTC. Match ONNX shape and batches, identify time spent by CPU operation, and qualify a native optimization with raw-logit and stage parity. |
| PAGE-EVAL page pipeline | Done ([docs/page-pipeline-eval.md](docs/page-pipeline-eval.md); receipts `tests/results/page-pipeline/20270102/`; PR [#490](https://github.com/CrispStrobe/CrispEmbed/pull/490)) | `feat/page-pipeline-eval-20270102` from `d5a1436d8` | `src/ocr_orchestrator.cpp` (restored `engine::waraqa`), `tools/build_page_pipeline_manifest.py`, `tools/bench_page_pipeline.py`, `tests/test_page_pipeline.py`, frozen 24-page manifest + page-cer/predictions receipts | Hosted Colab CPU runs (Arabic 12/12, Hebrew CRNN 12/12, HeOCR v1.4 3/3, UVDoc 2-page chainability) | 2027-01-02 UTC. Page-level CER is dominated by detector over-segmentation (923 regions / 248 lines); next lane is line merging + reading order before re-scoring. |
| GRC-X1 | Further validation | `feat/greek-engine-ports` at `34c1660b1` | [Compact Greek C API](models/greek_compact.md) | 2027-01-02 UTC, Colab `folio-jan2-port`. F32 and protected Q8 matched 160/160 checkpoints and 24/24 shared-library reads. Require independent scans and license review before distribution. |
| HGR-01 | Active | `feat/greek-ocr-20270101` at `ee1f8466f` | `models/*historical_ocr*`, `src/ppocrv6_ocr.cpp` historical recognizers, `historical-ocr/20270101/` | ONNX tensor replay | 2027-01-01 UTC. Verify Greek, Fraktur and Antiqua recognizers and PG-OCR, stop before distribution if native outputs diverge. |
| TESS-01 HE/FA | Further validation | `1d874411b` | [Tesseract line evidence](tests/results/ocr-portfolio/tesseract/languages/README.md) | Hebrew and Persian weights withheld | 2027-01-01 UTC. Verify punctuation and mixed scripts on independent lines before any release or changes to automatic routing. |
| NUQ-08 | Further validation | `5289f13e4` | [Native Nuqta replay](tests/results/ocr-portfolio/nuqta/native-review.json) | Explicit unified stage 14 | 2027-01-01 UTC. Isolate bounded 4B vision layer 10 and score independent scans before default selection or a consumer runtime upgrade. |
| HTR-Lector | Next comparison | `feat/lector-fraktur-review` at `4564030b` | [Scan comparison](docs/lector-precision.md#mannheim-fraktur-scans) | [Nine native readings](https://github.com/CrispStrobe/CrispEmbed/actions/runs/51942593411) | Compare separate line crops with the five-line crops and a Fraktur line model. Check Latin and earlier types on independent pages. Investigate 2B step 6 and BF16 differences across workers. Keep gates, pins and published recipes unchanged. |
| DET-01 | Active | `audit/ocr-dbnet-20261222` at `ada385480` | DBNet tests and INT-01 OCR score gate in `src/ocr_pipeline.cpp` | Layout follow-up | 2026-12-22 20:26 UTC. Preserve registered and corrected scores separately under `dbnet/20261222/layout/`. Replay fixed coordinates on the pinned pages in `layout-replay/`. Keep ordering unchanged. |
| INT-01 Heron | Active | `audit/a1000-ocr-replay-20261220` at `73f7d3367` | `src/layout_detect.cpp` Heron RGB coordinates, `tests/test_layout_detect.cpp` | DET-01 | 2026-12-22 20:31 UTC. Verify `c7beb95f6` on rectangular RGB vs CHW and frozen pages. Compare with upstream coordinates and check routed crops separately. |
| QNT-01 dot leaders | Active | `audit/ocr-qwen3vl-20261222` at `1d02d7aec` | `qwen3vl/20261222/leaders/` | Upstream attribution | 2026-12-22 21:54 UTC. Compare both loop pages and one receipt in original Transformers with the same pixels, prompts and token budgets. Record the first divergent token and repeated-dot behavior. No production changes. |
| FIX-01 FireRed | Active | `audit/ocr-firered-holdout-20261222` at `d76f567c6` | `firered/20261222/realpages/` | Private CPU | 2026-12-22 21:48 UTC. Freeze independent scans and handwritten samples with labels. Measure upstream and corrected Q8/F16 against truth and each other with matched budgets. |
| MIN-2604 | Conditional, unstarted | `feat/mineru2604-decoder-attribution-20261219`, verify base | `docs/qwen2vl-q4k-recipes.md` and new `tests/results/qwen2vl-q4k/` receipts | Respect existing reservation | Confirm ownership before dispatch |
| WARAQA-01 | Done ([#443](https://github.com/CrispStrobe/CrispEmbed/pull/443), merged `2e7cf7309`; hosted publication [#444](https://github.com/CrispStrobe/CrispEmbed/pull/444)), F16/Q6_K/Q8_0 published in `cstr/waraqa-v1-GGUF` @`4576dd70` | `feat/waraqa-hf-publish-20261231` from `2e7cf7309` | `models/convert-waraqa-to-gguf.py`, `src/waraqa_ocr.{h,cpp}`, `tools/dump_waraqa_reference.py`, `tools/render_waraqa_lines.py`, `tests/test_waraqa{,_diff}.cpp`, `tests/test_waraqa.py`, `tests/results/waraqa/20261231/` (`quant-sweep.json`, `publish.json`), `tests/test_paddle_sequence.cpp` (`exercise_waraqa`), engine 28 wiring in `src/crispembed.{h,cpp}`, `src/ocr_orchestrator.{h,cpp}`, CLI/server/`model_mgr`, `model_hashes.h`, Rust/Python/Dart constants, `docs/waraqa-ocr.md`, `docs/environment-variables.md` | Local CPU conversion, 53-stage crispembed-diff parity and synthetic GGUF; crispembed-quantize sweep; published GGUFs hash-verified on readback; `tests/test_waraqa.py` passes | 2026-12-31 UTC. Keep the gate `CRISPEMBED_WARAQA_OCR` default-off. Open gate: measure Arabic print CER on real scans against Tesseract-LSTM `ara` and Qari 2B (any 4-bit publication needs its own CER gate). |
| WARAQA-03 Qari 2B | Done ([#461](https://github.com/CrispStrobe/CrispEmbed/pull/461); hosted Colab T4) | `feat/waraqa03-qari-20270101` from `bf704788f` | `tools/bench_waraqa_panel.py` (`--engine predictions`), `tools/bench_waraqa_panel_qari.py`, `tests/results/waraqa/20270101/cer-panel-qari-{0.2.2.1,v0.3}.json`, `panel-summary.json`, `docs/waraqa-ocr.md`, `tests/test_waraqa.py` | Hosted Google Colab Tesla T4 (Colab session); 185 frozen lines | 2027-01-01 UTC. Qari 0.2.2.1 norm CER 0.1907/0.1779, 65 exact; v0.3 0.8261/0.7833 (HTML tags), 0 exact. Keep `CRISPEMBED_WARAQA_OCR` default-off. Open: 4-bit CER gate, larger hosted panel, hosted CI consumer test. |
| WARAQA-04 4-bit gate | Done (F16/Q6_K/Q8_0 + `q4_k` in `cstr/waraqa-v1-GGUF`; q4_k @`396c5268`, record `tests/results/waraqa/20270101/publish-q4_k.json`; PR [#462](https://github.com/CrispStrobe/CrispEmbed/pull/462)) | `feat/waraqa-4bit-gate-20270101` from `origin/main` | `tools/bench_waraqa_panel.py` run on the frozen 185-line panel with existing q4_k/q4_0/iq4_nl GGUFs; receipts `cer-panel-{q4_k,q4_0,iq4_nl}.json`, `publish-q4_k.json`; registry alias `waraqa-v1-q4_k` + `model_hashes.h`; docs/waraqa-ocr.md, README, HISTORY, tests | Local CPU: q4_k norm CER micro/macro 0.0229/0.0231, raw 0.0869, exact 118/185 (F16 0.0226/0.0229, 121/185); q4_0 0.0229/0.0231, 117/185; iq4_nl 0.0233/0.0235, 117/185; q4_k byte-reproducible sha `eefaa3a0…`; published private->readback->public->anonymous readback | 2027-01-01 UTC. Open: q4_0/iq4_nl unpublished, larger panel, hosted CI/WASM. |
| WARAQA-05 larger panel | Done ([#473](https://github.com/CrispStrobe/CrispEmbed/pull/473); extended panel `wikisource-arabic-print-extended-v2` frozen) | `feat/waraqa05-larger-panel-20270101` from `610944208` | New frozen extended real-scan panel `wikisource-arabic-print-extended-v2` (4 books: modern unvocalized print rum/mudh/damaa + classical tijan) under `tests/results/waraqa/20270101-v2/` + `tests/data/waraqa-panel-v2/`; receipts F16/q6_k/q8_0/q4_k vs Tesseract `ara`; `docs/waraqa-ocr.md` extended panel section, HISTORY, `tests/test_waraqa.py` `WaraqaPanelV2`; existing 185-line panel untouched | Local CPU 29 pages / 548 lines / 4 books: F16 norm CER micro/macro 0.0374/0.0399, raw 0.0605, exact 126/548; q6_k 0.0372/0.0397, 127; q8_0 0.0372/0.0397, 128; q4_k 0.0381/0.0404, 123; Tesseract-LSTM `ara` norm 0.2307/0.2382, exact 5, raw 0.2601; 246 rejected pages recorded with reasons | 2027-01-01 UTC. Open: U+06D6..U+06ED marks (census recorded: no quality-3/4 page pairs line-for-line), Qari 2B and q4_0/iq4_nl not run on v2, hosted CI consumer test. |
| WARAQA-06 Quranic marks | Done (synthetic minimal-pair mark panel `synthetic-quranic-marks-minimal-pairs-v1`; real-source re-check negative; PR [#479](https://github.com/CrispStrobe/CrispEmbed/pull/479)) | `feat/waraqa06-quranic-marks-20270101` from `064b98635` | Real-source bounded re-check receipt `tests/results/waraqa/20270101-marks/real-source-search.json`; synthetic minimal-pair panel under `tests/results/waraqa/20270101-marks/` + `tests/data/waraqa-panel-marks/`; mark-aware scoring in `tools/bench_waraqa_panel.py`; deterministic builder/renderer `tools/build_waraqa_marks_panel.py`; `docs/waraqa-ocr.md` marks section; `tests/test_waraqa.py` `WaraqaMarksPanel` | Local CPU 50 base lines -> 100 PNGs (50 clean + 50 marked), 200 inserted marks across all 24 U+06D6..U+06ED, all 24 drawable in Geeza Pro (ArialHB cmap 0/24), Waraqa alphabet 7/24; F16 raw CER 0.0526 / norm 0.0138, marked raw 0.0854 vs clean 0.0175, marks emitted 0/200 (deleted 200/200); q6_k/q8_0 marked raw 0.0851, q4_k 0.0866; Tesseract raw 0.0992 / norm 0.0352, marks 0/200; real search 108 hits / 73 quality-3/4 pages / 27 books, no line-pairable page | 2027-01-02 UTC. Real-scan U+06D6..U+06ED gate remains open; keep `CRISPEMBED_WARAQA_OCR` default-off. |
| HTR-11 medieval TrOCR | Done ([#453](https://github.com/CrispStrobe/CrispEmbed/pull/453); [record](HISTORY.md#medieval-data-trocr-medieval-script-recognizers--1-january-2027); F16/Q8_0 published in `cstr/trocr-medieval-{base,print,textualis}-GGUF` @`5e3e90c7`, `50ec3edb`, `611db8a9`) | `feat/htr11-trocr-medieval-20261231` from `894c4c55e` | `medieval-data/trocr-medieval-{base,print,textualis}` (MIT, TrOCR-base VisionEncoderDecoderModel, 384x384 RGB resample=2, 50265 vocab, CATMuS/medieval): `models/convert-trocr-to-gguf.py` (`encoder.resample`), `src/image_preprocess.{h,cpp}` (Pillow-bilinear exact), `src/math_ocr.{h,cpp}` (resample choice, UTF-8 sanitize, per-stage diff + `math_ocr_diff`), `tests/test_trocr_diff.cpp`, `tools/dump_trocr_medieval_reference.py`, `tools/sweep_trocr_medieval_quant.py`, `tools/bench_trocr_medieval_panel.py`, `tests/test_trocr_medieval.py`, `tests/test_pil_resize.cpp`, `tests/data/trocr-medieval/`, `tests/results/trocr-medieval/20270101/`, `docs/trocr-medieval.md`, `examples/cli/model_mgr.cpp`, `examples/cli/model_hashes.h` | Local CPU: F32/F16 stage parity PASS (221/169/208 stages, F32 cos_min 1.0000000, F16 min 0.9997663-0.9999761, decoded/tokens/argmax identical); quant sweep q8_0 only lossy recipe 3/3 lines + 0 argmax on all models; CATMuS test 60-line panels base/print/textualis norm CER 0.1810/0.0835/0.1320; 3 Hub repos published and hash-verified (private upload -> readback -> public -> anonymous readback), 9 registry aliases pinned | 2027-01-01 UTC. Scope was 3 models (semihybrida not converted). Open: larger CER panel/beam/LM, hosted CI consumer + WASM, JPEG decoder alignment, other seven scripts unconverted, 4-bit/Q6_K unpublished. |
| HTR-06 | Published (F16/Q8_0 on Hub; record: `tests/results/heocr/20261231/publish.json`); gates closed ([#448](https://github.com/CrispStrobe/CrispEmbed/pull/448)) | `feat/heocr-siblings-cer-20261231` from `67f777b70` | Gate closure for the published reader `HeOCR/heocr-reader-handwriting` v1.4: sibling graph check (`tests/results/heocr/20261231/siblings-graph-check.json`, table in `docs/heocr-ocr.md`: mobile v1.0 is HTR-VT 4L/256d needing converter generalization; print/modern/pointed/literature/fullypointed/table are the separate `heocr.crnn.line.v1` CRNN family 48 px 162/171 classes; scan-table-detector and flatten-uvdoc are not line readers; heocr-order absent; heocr-tess-* are Tesseract data; none converted or run) and a real Hebrew handwriting CER panel (`tests/results/heocr/20261231/cer-panel-manifest.json`, `cer-panel.json`, 100 CC0 DEV lines of HeOCR/hebrew-handwriting-lines-v1, F16 GGUF, `tools/bench_heocr_handwriting_panel.py`), plus `tests/test_heocr.py` and `docs/heocr-ocr.md`. | Local CPU: converter fails on every sibling (no sibling GGUF); 100/100 panel lines decoded, norm CER micro 0.2694 / macro 0.2634, raw 0.2687, norm_np 0.2622, WER micro 0.7330; text_clear subset 0.1789, scanner 0.0803, phone 0.2909; pytest `tests/test_heocr.py` 11 passed. | 2026-12-31 UTC. Keep the gate `CRISPEMBED_HEOCR_OCR` default-off. Next: port the mobile HTR-VT sibling (converter per-channel int8 + variable depth), an independent held-out CER panel (ivrit.ai gated), dynamic-int8 ONNX pipeline comparison, hosted CI auto-download smoke. |
| HTR-08 | Published (F16/Q8_0 in `cstr/pylaia-home-alcar-GGUF` @`7d5bf46b`; record: `tests/results/pylaia/20261231/publish.json`; [#449](https://github.com/CrispStrobe/CrispEmbed/pull/449)) | `feat/htr08-pylaia-20261231` from `0fcef6d79` | `Teklia/pylaia-home-alcar` (MIT, revision `6eb4072a`, 5,355,794 params, H=128, 130 classes) native port: `models/convert-pylaia-to-gguf.py`, `src/pylaia_ocr.{h,cpp}`, `tools/dump_pylaia_reference.py`, `tools/sweep_pylaia_quant.py`, `tools/bench_pylaia_alcar40.py`, `tests/test_pylaia{,_diff}.cpp`, `tests/test_pylaia.py`, `tests/results/pylaia/20261231/` (`stage-parity-{f32,f16}.txt`, `quant-sweep.json`, `bench-alcar40{,-samples}.json`, `publish.json`), engine 30 wiring (`CRISPEMBED_OCR_ENGINE_PYLAIA`, gate `CRISPEMBED_PYLAIA_OCR` default-off, `CRISPEMBED_PYLAIA_BENCH`) in `src/crispembed.{h,cpp}`, `src/ocr_orchestrator.{h,cpp}`, CLI/server/`model_mgr`/`model_hashes.h`, Rust/Python/Dart constants, `docs/pylaia-ocr.md`, `docs/environment-variables.md`, `tests/test_paddle_sequence.cpp` (`exercise_pylaia`) | Local CPU: converter/quantizer reproduce published bytes; PyTorch stage diff F32 21/21 cos_min 1.0000000, F16 21/21 PASS, 0/112 argmax, all 40 panel lines text-identical to PyTorch; quant sweep F16/Q8_0 9/9 lines (Q8_0 4/1472 argmax), q6_k 8/9, q4_k 5/9; 40-line HOME-Alcar panel CER micro 0.0845 (F16) / 0.0849 (Q8_0) vs Kraken PP-OCRv6 medium 0.2407 on the same lines; pytest `tests/test_pylaia.py` 10 passed, wiring suites 39 passed, `test-paddle-sequence` passes | 2026-12-31 UTC. Keep the gate `CRISPEMBED_PYLAIA_OCR` default-off. Next: hosted CI auto-download consumer check, WASM build, 6-gram character LM decoder (upstream 8.35->7.85%), larger held-out CER panel, 4-bit gate, Pillow thumbnail `reducing_gap` resize path, GPU/Metal/batching. |
| HTR-09 Muharaf Arabic | Done ([#451](https://github.com/CrispStrobe/CrispEmbed/pull/451)) | `feat/htr09-muharaf-20261231` from `0fcef6d79` | `models/convert-muharaf-to-gguf.py`, `src/muharaf_ocr.{h,cpp}`, `tools/dump_muharaf_reference.py`, `tools/render_muharaf_lines.py`, `tools/sweep_muharaf_quant.py`, `tools/bench_muharaf_panel.py`, `tests/test_muharaf{,_diff}.cpp`, `tests/test_muharaf.py`, `tests/data/muharaf/`, `tests/results/muharaf/20261231/` (`quant-sweep.json`, `cer-panel*.json`, `stage-parity-*.txt`, `publish.json`), engine 31 `CRISPEMBED_OCR_ENGINE_MUHARAF` wiring in `src/crispembed.{h,cpp}`, `src/ocr_orchestrator.{h,cpp}`, CLI/server/`model_mgr`, `model_hashes.h`, Rust/Python/Dart constants, `docs/muharaf-ocr.md`, `docs/environment-variables.md` | Local CPU conversion, 42-stage crispembed-diff parity, synthetic GGUF, quantize sweep, 100-line Muharaf test CER panel; F16 + Q8_0 published in `cstr/muharaf-arabic-ocr-GGUF` @`6f9554db` with hash-verified readback and local auto-download smoke | 2026-12-31 UTC. Keep `CRISPEMBED_MUHARAF_OCR` default-off. Open: calibrated beam + char 5-gram/neural LM + risk reranker (driver code unpublished), full 1,334-line CER, hosted CI consumer test. |
| MUHARAF-LM | Done ([#494](https://github.com/CrispStrobe/CrispEmbed/pull/494)) | `feat/muharaf-lm-decoder-20270102` from `243297cf0` | `tools/muharaf_beam_lm_reference.py`, `src/muharaf_lm.{h,cpp}`, `src/muharaf_ocr.{h,cpp}`, `tests/test_muharaf_lm.cpp`, `tests/test_muharaf.py`, `tests/data/muharaf/lm/`, `tests/results/muharaf/20270102/`, `docs/muharaf-ocr.md` | Local CPU: C++ vs Python reference parity on synthetic + committed F16 logits; bounded 100-line panel greedy vs beam+LM; tests | 2027-01-02 UTC. Reconstructed default-off CTC beam + char 5-gram LM (reference + native parity, 100-line panel raw CER 0.1710→0.1491); receipts `tests/results/muharaf/20270102/`. Open: neural char LM + risk reranker (driver/features not shipped), full 1,334-line split, hosted CI/WASM/bindings. |
| HTR-10 Genizah BLLA | Done ([#452](https://github.com/CrispStrobe/CrispEmbed/pull/452); F16/Q8_0 published in `cstr/kraken-genizah-blla-GGUF` @`9fadff2e`; record: `tests/results/genizah-blla/20261231/publish.json`) | `feat/htr10-genizah-blla-20261231` from `04564b1c8` | `models/convert-kraken-safetensors-to-gguf.py`, `src/kraken_blla.{h,cpp}` (Pillow-LANCZOS preprocessing, layer_names, `kraken_blla_diff`), `tests/test_kraken_blla_diff.cpp`, `tests/test_kraken_blla_parity.py` (17-layer Genizah-like topology + resize), `tests/test_genizah_blla.py`, `tools/dump_kraken_blla_reference.py`, `tools/parity_kraken_blla_page.py`, `tools/sweep_genizah_blla_quant.py`, `tests/data/genizah/`, `tests/results/genizah-blla/20261231/`, `docs/kraken-genizah-blla.md` | Local CPU: F32 18/18 stage PASS on 4 real crops (cos_min >= 0.9999999, 0 argmax/143,550), F16 qualified policy 18/18 PASS (cos_min >= 0.9995027) 0 argmax; full Genizah page F32 prob-map cos 1.0000000 max_abs 6.7e-6 argmax 0/2,431,800, 23/23 baselines, 1/1 region; Q8_0 argmax 64/2,431,800, 23/23 baselines; F16 + Q8_0 published with hash-verified readback | 2026-12-31 UTC. No engine id/registry alias (C ABI only). Open: `views.py` multi-view search, exact kraken vectorization/polygonization, segmentation ground-truth panel, JPEG decoder alignment, hosted CI/WASM, e03/e09 not converted. |
| HTR-06 mobile | Done ([#454](https://github.com/CrispStrobe/CrispEmbed/pull/454); F16/Q8_0 in `cstr/heocr-handwriting-mobile-v1.0-GGUF` @`5965a41f`; record: `tests/results/heocr/20270101/publish.json`) | `feat/heocr-mobile-20270101` from `209733acb` | `HeOCR/heocr-reader-handwriting-mobile` v1.0 (Apache-2.0, rev `6af35e97`, 7,321,943 params, 4 layers 256d/4h, per-channel int8 conv DQ + per-column int8 MatMul): generalised `models/convert-heocr-to-gguf.py` (graph-derived topology) and metadata-driven `src/heocr_ocr.{h,cpp}`, `tools/dump_heocr_reference.py`, `tools/bench_heocr_handwriting_panel.py`, `tests/test_heocr.py`, `tests/results/heocr/20270101/` (`stage-parity-{f32,f16,int8-reference-f32}.txt`, `quant-sweep.json`, `cer-panel.json`, `publish.json`), registry aliases + `model_hashes.h`, `docs/heocr-ocr.md`, README row | Local CPU: v1.4 F16 byte-identical (sha `29309a8e…`) and v1.4 86-stage re-parity PASS; mobile F32 58/58 stages cos_min 1.0000000 (logits max_abs 1.526e-5, 0/223 argmax), F16 58/58 PASS, dynamic-int8 ref cos_global 0.9997630 (2/223); sweep F16 9/9, q8_0 8/9 0/2274 cos_global 0.9999973; 100-line CC0 panel norm CER micro 0.1869 / macro 0.2233, WER 0.5520 (v1.4: 0.2694 / 0.2634, WER 0.7330); F16+Q8_0 published with readback | 2027-01-01 UTC. Gate `CRISPEMBED_HEOCR_OCR` stays default-off. Open: hosted CI auto-download consumer test, WASM, dynamic-int8 ONNX/Tesseract pipeline comparison, public held-out panel (no TEST split in dataset), CRNN 48 px siblings not ported. |
| HTR-06 CRNN | Done (PR [#456](https://github.com/CrispStrobe/CrispEmbed/pull/456); F16/Q8_0 published for all six `cstr/heocr-<name>-<version>-GGUF` with SHA-256 readback, record `tests/results/heocr-crnn/20270101/publish.json`) | `feat/heocr-crnn-20270101` from `46e1b8afb` | HeOCR 48 px `heocr.crnn.line.v1` CRNN family (print v1.1, modern v1.1, literature v1.0, pointed v2.0, fullypointed v1.0, table v1.2; Apache-2.0): `models/convert-heocr-crnn-to-gguf.py`, `src/heocr_crnn_ocr.{h,cpp}`, engine 32 wiring (`CRISPEMBED_OCR_ENGINE_HEOCR_CRNN`, gate `CRISPEMBED_HEOCR_CRNN_OCR` default-off), `tools/dump_heocr_crnn_reference.py`, `tools/sweep_heocr_crnn_quant.py`, `tools/bench_heocr_crnn_panel.py`, `tests/test_heocr_crnn{,_diff}.cpp`, `tests/test_heocr_crnn.py`, `tests/results/heocr-crnn/20270101/` (`stage-parity-*.txt`, `quant-sweep.json`, `cer-panel-*.json`, `router-check.json`, `panels/` manifests, `publish.json`), `docs/heocr-crnn.md`, registry aliases + `model_hashes.h`, Rust/Python/Dart constants | Local CPU: F32/F16 all-stage parity (75-76 named stages per model, cos_min = cos_global = 1.0000000, decoded identical, 0/38 argmax; convention 1/2 paths re-verified), quant sweep 11 recipes x 6 Rivok lines (F16/Q8_0 keep all decoded lines; IQ4_NL drops literature/table), 5 x 100-line CER panels (modern v1.1 held-out Rivok dev norm CER 0.0201, print/literature/pointed/fullypointed near-0 on training data), visual cantillation router 100/100 vs upstream, synthetic graph test, Hub publication | 2027-01-01 UTC. Gate `CRISPEMBED_HEOCR_CRNN_OCR` stays default-off. Open: CBS table panel is a bounded TRAIN-only development-distribution sample (150 rows, 5/6 capture kinds), held-out Wikisource panel is small (80 lines/2 books, Agadat crops not redistributed), hosted CI/WASM, `liturgical` convention only via C API. |
| HTR-06 page helpers | Done (F16/Q8_0 in `cstr/heocr-scan-table-detector-v1.3-GGUF` @`7c2eed40` and `cstr/heocr-flatten-uvdoc-v1.0-GGUF` @`687399de`; record: `tests/results/heocr-page-helpers/20270101/publish.json`; PR [#481](https://github.com/CrispStrobe/CrispEmbed/pull/481)) | `feat/heocr-page-helpers-20270101` from `6f58662fd` | `models/convert-uvdoc-to-gguf.py`, `models/convert-heocr-table-det-to-gguf.py`, `src/uvdoc.{h,cpp}`, `src/heocr_table_det.{h,cpp}`, `tools/dump_{uvdoc,heocr_table_det}_reference.py`, `tools/sweep_heocr_page_helpers_quant.py`, `tools/make_uvdoc_bent_fixture.py`, `tests/test_{uvdoc,heocr_table_det}{,_diff}.cpp`, `tests/test_heocr_page_helpers.py`, `tests/data/heocr-page-helpers/`, `tests/results/heocr-page-helpers/20270101/`, `docs/heocr-page-helpers.md`, `examples/cli/main.cpp`, `examples/server/server.cpp`, `examples/cli/model_mgr.cpp` + `model_hashes.h`, bindings, `tests/test_paddle_sequence.cpp` (`exercise_uvdoc`, `exercise_heocr_table_det`) | Local CPU: F32/F16 stage parity (table det 21/21, UVDoc 63/63 flat and bent), quant sweep F16+Q8_0 recommended, HF publication `cstr/heocr-scan-table-detector-v1.3-GGUF` @`7c2eed40` and `cstr/heocr-flatten-uvdoc-v1.0-GGUF` @`687399de` with SHA-256 readback | 2027-01-01 UTC. No engine enum/orchestrator hook (no text output). Open: hosted CI consumer smoke, WASM, Pillow-exact flatten bicubic (grid exact, image mean_abs 1.99/255). |
| HTR-06 CRNN panels | Done ([#465](https://github.com/CrispStrobe/CrispEmbed/pull/465)) | `feat/heocr-crnn-panels-20270101` from `ce864afc1` | `tools/build_heocr_crnn_table_panel.py`, `tools/build_heocr_crnn_pages_panel.py`, `tests/results/heocr-crnn/20270101/` (`panels/cbs-table-scan-lines-150.json`, `panels/wikisource-he-print-80.json`, `cer-panel-table.json`, `cer-panel-table-q8_0.json`, `cer-panel-heldout-{print,literature,pointed,fullypointed,modern}.json`, `panel-summary.json`), `tests/data/heocr-crnn-panel/` (committed CBS + Seligman crops; Agadat hashes/URLs only), `docs/heocr-crnn.md`, `tests/test_heocr_crnn.py` | Local CPU: deterministic 150-row CBS table v1.2 sample (TRAIN-only; 63 Hebrew-letter / 87 number-other, 50 scribbled rows, 5/6 capture kinds) F16 and Q8_0 norm CER 0.0055 / WER 0.0230, norm exact 147/150; independent 80-line/3-page/2-book Hebrew Wikisource held-out panel (assumption not in HeOCR training) print/literature/pointed/fullypointed norm CER 0.0175-0.0179 (modern 0.0190), norm exact 46-47/80 | 2027-01-01 UTC. Gate `CRISPEMBED_HEOCR_CRNN_OCR` stays default-off. Open: table panel not held-out (TRAIN-only dataset, no `phone photo, at an angle` stratum sampled), Wikisource panel small (80 lines; Agadat crops not redistributed), hosted CI/WASM, `liturgical` convention only via C API. |

At a checkpoint update only your claim. Move finished evidence to HISTORY,
remove the claim and retire the completed scope. Leave any unresolved work
with an explicit next test. Keep blocked work visible with its unblock condition.
See the [claim and handoff example](docs/ocr-agent-protocol.md#claim-and-handoff).

### P0 - Correct user-visible failures

| ID | Scope and first comparison | Deliverable and exit test |
|---|---|---|
| DET-01 Heron crops | Compare best-class and upstream multi-label handling against the [repaired decoder](tests/results/ocr-portfolio/dbnet/20261222/heron-reference/README.md#decoder-repair-on-all-18-pages). | Measure label conflicts, reading order and downstream OCR on real tables without duplicating crops. Replay the combined fixes separately from the coordinate-only baseline. |
| QNT-01 FireRed | Test a smaller mixed recipe protecting selected feed-forward projections. See the [paired controls](tests/results/ocr-portfolio/firered/20261222/README.md#decoder-projection-trial). | Keep the 752-position gate including holdout index 152. Require exact decoded controls, EOS, independent scans and a size advantage over Q8 before publication. |
| FIX-01 | FireRed-OCR real-page holdouts. Use the verified `firered-ocr` and `firered-ocr-f16` aliases. | Freeze independent scans and handwriting. Verify decoded tables, formulas, EOS, long outputs and sibling behavior. See the [synthetic controls](tests/results/ocr-portfolio/firered/20261222/README.md). |
| DET-01 | DBNet detection, crop geometry and reading order. Label the small form and receipt before comparing 1x and 2x scaling, thresholds and filtering. | Report candidates, rejected boxes, matched recall/precision, order and downstream edits with a fixed recognizer. Freeze matched crops for REC-01 and REC-02. Include zero-region failures. |
| REC-01 | TrOCR small printed. Isolate Pillow preprocessing on original lines, then F16 encoder with Q8/Q4_K decoder. Inspect [loader and encoder controls](docs/ocr-portfolio-status.md#trocr-isolated-line-replay). | Reproduce 14 encoder taps and score exact and case-folded lines separately. Retain the Q4_K refusal test. Require held-out line and DET-01 page wins before promotion. |
| REC-02 | PARSeq full/tiny and EasyOCR English/Latin G2. Use fixed word or line crops from Python first. Test alphabet masks and confidence on identical crops. | Resolve the outstanding English and Latin disagreements. Check German punctuation, confidence and allowlist rollback. Repeat on DET-01 boxes and report detection losses separately. |
| QNT-01 | Qwen3-VL 2B. Use the [corrected 58-tap prefill](docs/ocr-portfolio-status.md#qwen3-vl-2b). Separate position tables, vision blocks, merger, decoder and KV precision. | Explain the common Q8/Q4_K vision loss and Q4_K preamble with matched logits. Recheck all six pages and independent forms before choosing a protected tensor set. Replay the two dot-leader failures upstream and complete the skipped `fr-old-tachard-siam-102` pair separately. Share Qwen code changes with FIX-01 via INT-01. |
| ARA-01 | Qari 2B. Start with Arabic source text, script direction, image crop and prompt at F16. Compare Q8/Q4_K and restored vision only after matching inputs. | Report original vs native Arabic words, digits and first divergent token on independent lines and receipts. Require a decoded gain to justify the extra vision memory. |

### P1 - Repair remaining pipeline and precision gaps

| ID | Bounded scope | Exit evidence |
|---|---|---|
| PAD-01 | PaddleOCR-VL 0.9 and 1.6. Isolate position interpolation, image processor, tokenizer prefix and decoding. Keep source revisions explicit. | Resolve the 1.6 Q4_K table regression and three form digit regressions against the [paired controls](docs/ocr-portfolio-status.md#paddleocr-vl-position-interpolation). Preserve legacy metadata behavior. Separate any 1.6 republication decision. |
| PP-01 | PP-OCRv6 tiny/small/medium. Compare the same probability maps, axis and rotated boxes, deskew, orientation and CTC crops. | Account for the lost quantity header, Qty/2ty, confidence, kana coverage and receipt regression. Verify the tilt and recovery controls, then independent receipts. Keep exact Paddle checkpoint correspondence separate from the mirror replay. |
| IV-01 | InternVL2-1B. Reproduce current Pillow, Hermes and greedy settings before comparing exact GELU, Q8 head and mixed down projections. | Compare the matched form/table plus six pages, report width-related K-quant fallbacks, resource costs and source-relative errors. Avoid repeating the archived seven-mode sweep. |
| IV-02 | InternVL2.5 2B. Check exact GELU on current Q8 and corrected Q4_K, with legacy as a control. | Capture logits at first repetition, preserve valid repeated rows and score invoice cells and form digits with independent labels. Coordinate shared InternVL writes with IV-01. |
| H2O-01 | H2OVL 800M and 2B. Match each checkpoint to its own prompt, tiling and reference. Trace missing receipt content in F16 before attention restoration. | Determine whether the original omits the middle. Require a decoded gain and memory comparison for the larger Q8 candidate. |
| SMOL-01 | SmolDocling. Pin Transformers 4.51.3 and 4.55.4 separately. Compare Pillow and bucket boundaries on F16, Q8 and Q4. | Verify DocTags coordinates, structure, token divergence and degraded-page loops. Keep processor-specific settings scoped to matching sources. |
| TESS-01 | Tesseract LSTM. Split Arabic direction, Japanese recoder and Latin punctuation into separate claims. Match fast/best networks first. | Compare with Tesseract CLI and NumPy separately. Test mixed scripts, digits, marks, unknown classes and Japanese beams with the Italian regression as a negative control. |
| GRN-01 | Granite Vision. Compare protected Q8, mixed Q4_K and F16 at decoder block 39. Preserve the [JPEG and resize controls](docs/ocr-portfolio-status.md#granite-full-page-python-replay). | Test census heading placement, numbers and additional degraded pages. Separate source errors from precision losses. Keep Torch resizing opt-in pending evidence. |
| UCR-01 | Unlimited OCR 2. Compare fast and reference decoding beyond 16 IDs with identical caches, raw markup and clean text. | Verify long-page IDs through EOS, coordinates, repetition, peak memory and latency. Recheck Q4_K against both failed device floors. Keep existing publication restrictions. |
| DOC-01 | Claim one of olmOCR-2 7B, DeepSeek-OCR2 split/stacked, Unlimited v1, German-OCR 3.1 or LightOnOCR-2. | Compare original formatting, tiling, stop reason and ordered text. Test forms/tables and degraded print. Isolate the LightOn 1,024 vs 4,096 cap and German historical-page timeout with bounded resource logs. |
| OVIS-02 | OvisOCR2 F16. Compare cutouts and full forms at matched budgets. | Quantify lost detail, loops and ordering against the original. Quantization waits for fresh development data. Keep the 2,048-patch path experimental. |
| OVIS-03 | OvisOCR3 production geometry and memory. Numerical tuning is **parked** for the [full paper](docs/ovisocr3-parity.md#inside-vision-block-11). | Test remaining Space examples, labeled independent pages, Markdown vs plain, peak RAM and bounded cache/position limits. Preserve the strict failure. Reopen rotary, score, softmax and value tracing if a decoded regression or new target warrants it. Keep the test-only cache out of production. |

### Qualification and specialist lanes

A candidate may be evaluated independently of P0. Use a distinct ID suffix
for each checkpoint. Wait for the specified data or eligibility before a
blocked step. Release routing always goes through PUB-01 and INT-01.

| ID | Scope | Deliverable and limit |
|---|---|---|
| QUAL-01 | PaddleOCR-VL 1.8. Retain the F16 control and frozen F32 references. | Compare Q8 and Q4_K on every final position, pages and labeled layout. Resolve long-page no-repeat policy separately from conversion. Keep the 0.9/1.6 experiments isolated. |
| QUAL-02 | MiniCPM-OCR and MinerU2.5-Pro, one checkpoint per claim. | Compare F16/Q8/mixed Q4 on the same six pages and new holdouts. Audit critical tensors, digits, layout and complete deployment size. MinerU 2605 repair waits for a separate licensed corpus. |
| MIN-2604 | Conditional MinerU2.5-Pro 2604 decoder attribution on `german@7` and `layout-page`. | Same-input decoder stages and first differing logits only. Preserve the frozen receipts and skip further vision recipe sweeps. |
| QUAL-03 | GLM-OCR. Extend independent text and vision probes to one matched multimodal page prefill. | Compare F16, Q8 and Q4 from vision layer 14 through EOS. Retain clean prose and Japanese controls and score forms and degraded pages separately. |
| QUAL-04 | GOT-OCR2. Use F16-r2 as control for Q8-r2, Q4 and mixed. | Attribute strict misses, then check every final position and long-page output. Apply research terms to the exact run. |
| REF-01 | Jina OCR, Nanonets-OCR-s, Nanonets-OCR2, TeleOCR, LFM2.5-VL and Qwen2.5-VL-3B, one source per claim. | Capture original multimodal prefill, generation and EOS. Use both LFM processor pairs. Localize Qwen vision layer 14. Separate licensed research replays from supported distribution. |
| OXR-01 | OXR-1.0 and D-FINE. Keep the [exact candidate](docs/oxr-mixed-quality.md) separate from public F16/Q8/Q4-head files. | Require licensed held-out scans, region order and EOS. Metal evidence and publication decision remain outstanding. Keep candidate unpublished pending those gates. |
| LAY-01 | Surya, PP-LCNet, D-FINE and PP-DocLayoutV4. Claim one detector/classifier and label set. | Match upstream boxes, scores, angles, classes and page order. Include tilted, missed and overlapping regions, heading roles and figure coordinates. Share D-FINE labels with OXR-01. |
| STRUCT-01 | Pix2Struct base/TextCaps. Preserve RGB, RGBA and grayscale load/graph regression tests. | Score extraction and captions against task-specific labels. Check omitted digits separately. Do not rank caption output as page OCR. |
| MATH-01 | HMER and Texo-Distill Q8/Q4 first. Then PP-FormulaNet-L, BTTR, PosFormer, MixTex, pix2tex and TexTeller by model. | Score handwritten and printed expressions separately. Trace the radical and partial-derivative substitutions using teacher-forced logits. Compare normalized math meaning and literal output. |
| MUSIC-01 | Flova, SMT GrandStaff, SMT-FP, TrOMR and Transcoda. | Pin an independent SMT-FP answer. Compare notation, event order and EOS on harder scores. Test encoder restoration for Flova and decoder/head splits for SMT. Record size cost and failures even when a short score matches. |
| NEW-01 | One additional checkpoint from the [compact work order](#compact-ocr-support-and-quality-gates) per claim. Start Uzhi with the [source audit](HISTORY.md#uzhi-luma-31-compact-candidate--source-audit). | Verify actual checkpoint bytes, eligibility and companions before port work. Compare the original task and controlled Markdown run, native F16 and compact variant on labeled pages. Keep distinct checkpoint and architecture claims separate. |

### Shared evidence and delivery

| ID | Owned surface | Dependencies and exit test |
|---|---|---|
| DATA-01 | Frozen labels, splits and scorers. Use the [document evaluation contract](docs/ocr-document-evaluation.md). | Preserve development negatives. Freeze independent scans, cells, numeric fields and reading order before selecting recipes. Publish only redistributable examples. |
| BAKE-01 | [Reference inventory](tests/results/ocr-portfolio/reference-index.json), fixture repository and regression manifest. One model per path. | Reconcile PP-OCRv6 and Qwen3-VL stale captures first. Check InternVL2-1B, Qwen2.5-VL and Paddle 0.9 missing or stale manifest entries. Verify every expected tap on readback. Keep old negative controls. |
| INT-01 | Integrate shared source, quantizer, bindings, manifest and registry edits. One writer per overlapping change. | Merge model-specific patches against fresh main. Re-run affected sibling models and model-free negative tests. Update gates, listing status and rollback docs. Keep consumer pins independent. |
| PUB-01 | Eligible HF artifacts and corrected CLI aliases. Follow-up candidates after precision checks. | Check licensing, publication scope, source, digest, tensor inventory and independent outputs. Verify immutable Hub readback, empty-cache download and offline CLI. Keep old revisions reproducible. Metadata alone cannot close this lane. |
| PERF-01 | [Throughput programme](OCR-THROUGHPUT-PLAN.md), Paddle scheduler, document API and server. | Check hosted CI, per-device placement, sampler, fairness, memory hysteresis, FIFO rollback, mixed-load curves and holdout quality before release. |
| HW-01 | **Deferred** physical CUDA, Vulkan and Metal qualification by device and artifact. Use the [previous GPU evidence](HISTORY.md#windows-rtx-a1000-ocr-verification-20-21-december-2026). | Verify real placement, memory, cache types, stages and text. Include GLM Vulkan, LightOn, PP receipts and Qwen KV fallback. Keep software Vulkan labeled. |
| PACK-01 | Desktop and release packs, Windows loader fallback and CrispSorter consumption. | Verify exact digests, loader-absent startup, slim and bundled dependency scans, device inference, release manifest and resident text-worker recovery. Consumer replay waits for the selected pack. No automatic app upgrade. |

### Existing reservations and dependencies

The conditional 2604 reservation above carries forward from 19 December.
Josev final-pair calibration still needs a hosted provider with 14 GiB RAM
and 64 GiB disk. Preserve the separate non-OCR work and older source-bound
qualification records below. Check live job and branch state before resuming
any dated dispatch.

### Release v0.17.22

Prepared 24 December 2026: versions, [notes](RELEASE_NOTES_v0.17.22.md) and Dart changelog.
Remaining, in order:

1. Done: [dry run 51517054950](https://github.com/CrispStrobe/CrispEmbed/actions/runs/51517054950)
   built every archive from `424d19687`, including Linux Vulkan, both CUDA backend packs,
   Android and iOS.
   Since then the bundled ggml has changed: x86-64 Linux builds contain VNNI kernels that are
   chosen at run time, and `scripts/check-cpu-baseline.py build --built` checks them.
2. Push tag `v0.17.22` on the merge commit of #348 or a later one, not on `875bd88db`, which has
   wrong MPNet embeddings. The tag publishes the GitHub release and its files. It does not
   publish to pub.dev, crates.io or PyPI.
3. Verify the published files, then move the CrispSorter pin. The app must pass its stored
   PosFormer consent to `crispembed_accept_model_license` first, accept `libggml*.so.1`, and
   can then enable `doc-split` in release builds.

## Document-VLM gap closure — 20 December 2026

The 20 December follow-up lane is extended by
[docs/vlm-gap-closure-20261220.md](docs/vlm-gap-closure-20261220.md) and
[`tests/results/vlm-gap-closure-20261220/`](tests/results/vlm-gap-closure-20261220/README.md)
to close the remaining backend, upstream-parity, stage-intermediate,
quantization-loss and performance-evidence gaps. Acceptance gates: native CER within
2 percentage points of matched upstream, quantized CER within 5 percentage points
(and 5% relative where meaningful) of F16 with `crispembed-diff` attribution, and
all captured stages at cosine >= 0.97. Compact receipts stay in
`tests/results/vlm-gap-closure-20261220/`; full raw dumps remain in hosted
Kaggle/Colab/GitHub artifacts with hashes in the receipts. Completed in this pass: a Hub-verified 25-entry
`tools/vlm_gap_closure/` manifest and panel runner; complete CUDA-T4 and Vulkan-T4
six-page panels for GLM-OCR, PaddleOCR-VL, OvisOCR2 and LightOnOCR-2 (all 24 runs
rc 0, CER matching CPU except one PaddleOCR Kafka char on CUDA); Qwen3-VL
fine-stage diff (398 stages/image: fox control all stages >=0.97, strict 92
failures; alpha/omega pre-resize mismatch explained separately); and the real
Transformers-hooked LightOnOCR-2 degraded-page diff with opt-in
`CRISPEMBED_LIGHTONOCR2_HF_PARITY=1` (legacy 16.29% CER -> parity 4.33% vs
upstream 3.51%; Q4_K parity 5.77%, relative loss 33.26% rejected; final
norm/logits stage parity remains open). Raw LightOnOCR-2 reference/F16 dumps are
retained in a private Kaggle dataset with SHA-256 manifests. Remaining work:
other models' six-page backend panels and all-stage/quant receipts, warm timing
and peak-memory capture, MiniCPM/GLM/Unlimited stage and GPU paths, and local
Metal-M1/RTX-A1000 measurements. No default, alias, published artifact, quantizer
policy or app pin changed.

## Document-VLM pipeline follow-ups and stage-diff audit — 20 December 2026

Lane `feat/vlm-pipeline-diff-audit-20261220` (completed; claim released) audited
why the 20 December non-qualifying document-VLM panel entries failed, extended
missing stage capture opt-in, and separated fixable pipeline setup from model
limits. Evidence: [follow-up receipt](tests/results/vlm-followup-20261220.json),
[matched upstream runtime receipt](tests/results/vlm-upstream-matched-20261220.json),
[stage-diff coverage audit](docs/vlm-stage-diff-audit.md), and
[MinerU fine-stage receipt](tests/results/mineru25/fine-stage-validation-20261220.json).
The matched upstream receipt records OvisOCR2 through vLLM 0.22.1 README code,
LightOnOCR-2 through the Transformers README (`bf16`/`sdpa`/default sampling),
and Qwen3-VL through the Transformers quickstart (`dtype=auto`→bf16/`sdpa`);
the earlier initial upstream arms in the follow-up receipt were not runtime-matched
and are superseded for those comparisons.
No runtime default, alias, published artifact, quantizer policy or app pin changed.

- **Opt-in fine stages (source `313997405`):** `src/qwen2vl_ocr.h`/`src/qwen2vl_ocr.cpp`
  emit per-block vision `norm1/qkv/attn/post_attn/norm2/mlp` and per-layer decoder
  `attn_norm/attn/post_attn/ffn_norm/ffn_gate/ffn_up/ffn` only when requested.
  `tools/mineru25_validate.py reference --fine-stages` writes 360 extra real-HF
  stages (424 total) with `mineru25.fine_stages=1`; `tests/mineru25_diff.cpp`
  automatically requires all 424 for new references and keeps old 64-stage
  references unchanged. `tools/ci-heavy/qwen3vl_stage_diff.py --fine-stages` adds
  340 stages plus `llm_logits_last`; the default-off `CRISPEMBED_QWEN2VL_FINE_STAGES=1`
  flag is documented in `docs/environment-variables.md`. On the hosted formula
  case all 424 stages were observed once and finite; strict v1 failed 89 stages
  with first `vis_layer_19`, and v2 failed `vis_layer_18.mlp` and `vis_layer_24.mlp`
  that the coarse 64-stage v2 gate passed. Existing gates/receipts are unchanged.
- **MinerU pipeline vs model:** the six-page panel used generic single-image
  recognition at 1024 cap, not MinerU's native full-document layout/crop route.
  The native route at 2048 cap measures 0.85% mean / 2.68% max text CER (form
  1.88%, degraded 2.68%; all six under 3%). Independent layout/table/reading-order
  gold remains open, so document parsing is still not promotion-ready.
- **LightOnOCR-2 cap vs degraded gap:** form 28.01% at 1024 cap was truncation;
  Q4_K 4096 scored 2.85% and F16 4096 scored 1.84%, normalized-equal to matched
  upstream. The matched Transformers README run (pinned revision, bf16 CUDA,
  default `sdpa`, processor `longest_edge=1540`, official sampling `do_sample=true,
  T=0.2, top_p=0.9`) at 4096 scored 1.12% mean / 3.30% max (seed 0), 1.08% / 3.09%
  (seed 1) and 1.15% / 3.51% greedy; degraded 3.09–3.51% still misses 3% upstream,
  while native degraded is materially worse (Q4_K 13.20%, F16 16.29%). Seeded form
  at 1024 cap was 30.76% truncated. Clean/table pages are strong. A real pinned
  all-stage LightOnOCR-2 trace is still required (legacy dumper warns it is partial
  vision-only).
- **OvisOCR2 full-page fit:** the native panel forced-fit 22,320→912 patches and
  capped at 1024. The matched vLLM 0.22.1 README path (verified source/prompt,
  full-grid T4, FP16 auto-fallback and TRITON_ATTN compatibility fallback because
  unmodified default FLASHINFER fails head_dim-256 warmup on T4) scored 2.83%
  mean / 12.58% max at the official 16,384 cap, and 4.53% / 12.58% at panel 1024
  cap; table 0%, English 0.37%, Kafka 0.79%, German 1.36%, form 1.88%, degraded
  12.58%. Degraded remains 12.58% at full resolution (native fitted 28.25%), so
  the bounded ≤1024-patch crop profile stays the only qualified profile. An opt-in
  larger-page/tiled path and its numerical/gate/memory evidence remain open;
  2048-patch numerical gate still fails and Q8/Q4 stay rejected.
- **Qwen3-VL current-source gap:** fresh F16 (4.79% mean; form 8.08%, degraded
  6.80%, table 10.72%) and Q8_0 (table 10.72%, same text as F16) fail much worse
  than the matched Transformers quickstart/bf16 1 MP run (1.61% mean / 6.80% max
  greedy, 1.50% / 6.19% official sample seed 0; table 0.0%, form 1.84–1.88%,
  degraded 6.19–6.80%). F16 and Q8_0 diverge from upstream identically at table
  token 53 (and earlier on form/degraded/German/Kafka), so weight precision is not
  the explanation; degraded matches upstream at 6.80% and misses 3% upstream too.
  Run the opt-in fine-stage trace on the current source and freeze a receipt
  before any parity or promotion claim; the processor-default 16M cap OOMed on T4
  form (29.70 GiB allocation), leaving a larger-GPU default-resolution reference
  open.
- **Unchanged limits:** InternVL2 and Unlimited-OCR-2 upstream-model/receipt
  failures remain model/document-quality limits as recorded; #287 remains blocked
  on Paddle checkpoint identity; #297 awaits owner review; no blocked/failing PR is
  merged. All hosted follow-ups cover only the frozen six development pages.

## Diacritic restoration — 24 December 2026

Add vowel points and accents to Hebrew, Arabic and Ancient Greek as character
labelling, so that no letter can change. CrispFolio is the first consumer
([its lanes](https://github.com/CrispStrobe/CrispFolio/blob/main/docs/PLAN.md)),
CrispOffice follows. [Measurements, corrections and rules](docs/diacritics.md)
apply to every lane. Claim one ID in the state column before starting.

| ID | State | Bounded scope | Files | Exit evidence |
|---|---|---|---|---|
| DIA-01 | Done ([record](HISTORY.md)) | Committed scorer and frozen panels: held-out biblical books, Mishnah, Arabic news, classical prose and Qur'an, Greek by unseen authors. | `tools/diacritics/{panels,score}.py`, `tests/results/diacritics/` | [Tables](docs/diacritics.md#measurements). |
| DIA-02 | Merged; full parity on Linux, contract test also on Windows ([record](HISTORY.md)). Open: the contract test on macOS, which runs on `main` only | Shared ggml engine for character taggers: embedding, bidirectional LSTM or GRU, attention, experts, label heads. Converters for Nakdimon v2 and Ichkil 0.3. C ABI with labels and probabilities. | `src/diacritizer.{h,cpp}`, `models/convert-diacritizer-to-gguf.py`, `tests/test_diacritizer.cpp`, `tools/diacritics/` | Same labels as ONNX Runtime on frozen inputs at F32, largest logit difference reported. Contract test without weights on Linux, macOS and Windows. |
| DIA-03 | Done: [Nakdimon](https://huggingface.co/cstr/nakdimon-GGUF) and [Ichkil](https://huggingface.co/cstr/ichkil-GGUF) are published and in the registry ([record](HISTORY.md)) | Q8 and F16 files, CLI, Python, Rust and Dart wrappers, registry entries with hashes, publication with cards that name the training data. | Registry, wrappers, `hf_readmes/` | Panel scores per precision from DIA-01. Published files read back and hashed. |
| DIA-04 | Bible alone: goal missed, 69.9 against 69.8 % ([record](docs/diacritics.md#measurements)). Next with the Mishnah: DIA-06 | Train a Biblical Hebrew and Aramaic model on the Leningrad Codex in the public domain, with the Nakdimon layout so that DIA-02 runs it. Whole books held out. | `tools/diacritics/train/` | Clear win over lookup plus Nakdimon (69.8 % of words) on held-out books. Otherwise record the result and publish nothing. |
| DIA-05 | Tagger trained and measured ([record](docs/diacritics.md#measurements)): 92.7 % alone against 91.4 %, and 96.9 % in CrispFolio against 84.8 %. [Published](https://huggingface.co/cstr/ancient-greek-accents-GGUF) and in the registry. The engine writes graves and reads letters that have marks ([measured](docs/diacritics.md#greek-as-it-is-printed)). Stoicheia was not compared | Ancient Greek. Compare Stoicheia (Apache-2.0, 405M) with only the diacritic plane masked, a small tagger in the DIA-02 layout, and lookup by the previous word (91.4 %). Use a Stoicheia fold that has not read the test texts. | `tools/diacritics/greek/` | Words right on the same unseen authors, with size and time. Decides whether Stoicheia is ported (new lane). |
| DIA-06 | Trained and measured ([record](docs/diacritics.md#measurements)): 76.0 % of the Bible words in CrispFolio, 72.0 % without a model. [Published](https://huggingface.co/cstr/older-hebrew-points-GGUF) (Q8, 12 MB) and in the registry. On Rashi and the Jerusalem Talmud, [rules are better](docs/diacritics.md#measurements) by 12 to 14 points. Trained on Rashi and the Jerusalem Talmud as well: 76.5 and 76.8 % alone, against 83.4 and 68.5 % of the rules, and better than the rules alone when both are used. [Published](https://huggingface.co/cstr/rabbinic-hebrew-points-GGUF) beside the older one and in the registry; CrispFolio uses both (FD-22 there). Sifrei Devarim (82,158 words, CC0 at Sefaria) is not used: it is one of the "Sefaria Vocalized Editions", and what its notes ascribe to Dan Beeri is the punctuation, so nobody says who or what pointed it. Second version, also trained on 628,118 words of pointed legends from Project Ben-Yehuda ([a dataset](https://huggingface.co/datasets/NHLOCAL/project-ben-yehuda), CC0): 79.6 % of Rashi, 77.6 % of the Jerusalem Talmud, 81.4 % of the Mishnah and 70.9 % of the Bible alone, better than both earlier models on all four. Open: more of the 10.8 million pointed words there, by authors who died by 1955. Medieval poetry there needs a look at who pointed each edition, and when they died. A third version, trained on 382,774 more words (editions of Metsudah Publications under CC BY and more prose of Project Ben-Yehuda), is better on all panels: Rashi 80.8 %, Jerusalem Talmud 78.4 %, Mishnah 81.7 %, Bible 72.0 %; [published](https://huggingface.co/cstr/rabbinic-hebrew-points-GGUF) under the same name and in the registry | Rabbinic and medieval Hebrew. The Mishnah after the Kaufmann manuscript is in the public domain and frozen as a panel in DIA-01. Train on it with DIA-04 and look for more texts with a clear licence. | `tools/diacritics/train/` | Licence table, then scores on held-out tractates. |
| DIA-07 | Panel frozen: five books of Van Dyck's Bible (1865, public domain, 20,419 words). Ichkil has 87.3 % of the words right, CATT 82.0 %, its encoder alone 81.8 % ([record](docs/diacritics.md#measurements)), so nothing is ported. Open: poetry, and older prose than this | A panel of pointed classical poetry or prose that is not in Tashkeela and has a clear licence. Looked at on 26 December: [hadith-data](https://huggingface.co/datasets/fawazahmed0/hadith-data) (CC0, seven collections, 2.6 million words, over 80 % of them pointed) names nobody for the points and is no test for Ichkil, which learnt from hadith; [SadeedDiac-25](https://huggingface.co/datasets/Misraj/SadeedDiac-25) is CC BY-NC-SA, so at most for measuring, once its overlap with Tashkeela is known; [Arabic-Poetry-Scansion](https://huggingface.co/datasets/nizarun/Arabic-Poetry-Scansion) is CC BY-NC-SA too; [arabic-poetry-diacritized](https://huggingface.co/datasets/fuaf24/arabic-poetry-diacritized) names no licence; [hadith-kg](https://huggingface.co/datasets/emadjumaah/hadith-kg) (CC BY) describes its text as plain Arabic. Pointed works on Arabic Wikisource are still to be looked at. | Receipts only | A port follows only if one beats Ichkil on unseen classical text. |
| DIA-08 | How sure Ichkil and Nakdimon are is measured and fitted ([record](docs/diacritics.md#how-sure-a-model-is)); CrispFolio shows it, and its readers choose among the readings. The engine gives doubtful words [other readings](docs/diacritics.md#other-readings-of-doubtful-words). The Arabic analyser does [not help](docs/diacritics.md#does-an-arabic-word-analyser-help-to-choose) to choose among them. Open: one reading by the words around it | Top readings per word with calibrated probabilities. Arabic candidates restricted by the Camel Morph analyser in `src/arabic_morph.*`, which knows MSA only. | `src/diacritizer.*` | Calibration on the DIA-01 panels. Default off until words improve. |
| DIA-09 | After 03 | DictaBERT-large-char-menaked (CC BY 4.0, 1.2 GB) on the existing BERT encoder, for modern Hebrew only, keeping all vowel letters. | Converter and heads | Parity with the original, win over Nakdimon v2 on its test set. |
| DIA-10 | Done ([CrispOffice PR 585](https://github.com/CrispStrobe/CrispOffice/pull/585)): Ichkil and Nakdimon in Studio, selection or document as one undo step that keeps formatting, in pure Dart (`packages/crisp_marker`). Older Hebrew stays with the rules there, which are [as good](docs/diacritics.md#measurements). It lists the words where the model is not sure, with up to two other readings: 9 to 18 % of the words hold 59 to 77 % of all wrong ones ([measured](https://github.com/CrispStrobe/CrispOffice/blob/claude/amazing-darwin-j4gmep/packages/crisp_marker/README.md#doubtful-words)). Also for Greek, where the model is only as good as the rules but shows its doubts: 8.9 % of the words with 59.6 % of its errors, and the second or third reading is right for 77 % of those. (An earlier figure here, 83 % of the errors, came from a sample that cut words at consonants.) Which acutes are graves is a rule in Dart there. Open: the Mishnah | For Arabic and modern Hebrew the model's own doubt finds more wrong words than its disagreement with the rules. For Greek and the Mishnah, agreement of both tells which words are right: 94.5 to 95.8 %. | CrispOffice | Share of wrong words among those shown, and of all wrong words that are shown, on the Mishnah and Greek panels. |

Not planned: seq2seq or general language models as the engine, ONNX Runtime in
an app, training on Tashkeela, predicted cantillation or recitation marks.

## Waraqa Arabic printed-line OCR — 31 December 2026

Small permissive line reader for printed Arabic (`ieasybooks-org/waraqa`, Apache-2.0, 11.78M params), for CrispFolio and CrispEmbed. Same eligibility rule as the HTR lanes.

| ID | State | Bounded scope | Files | Exit evidence |
|---|---|---|---|---|
| WARAQA-01 | Done ([#443](https://github.com/CrispStrobe/CrispEmbed/pull/443), merged `2e7cf7309`; hosted publication [#444](https://github.com/CrispStrobe/CrispEmbed/pull/444)) | Waraqa v1 CTC line recognizer: ONNX->GGUF converter (F32/F16, alphabet/line_height/max_width metadata, folded BatchNorm), native runtime mirroring upstream preprocessing (OpenCV-compatible INTER_CUBIC/INTER_AREA resize to height 64, `1 - gray/255`, 16 blank pad columns, max width 2048) and greedy CTC + logical reading order, engine 28 `--ocr-engine waraqa` behind `CRISPEMBED_WARAQA_OCR=1`, unified `-m` model path, additive C API, CLI/server/model registry, Rust/Python/Dart constants. Published F16/Q6_K/Q8_0 GGUFs to `cstr/waraqa-v1-GGUF` @`4576dd702241ac12a2798625b6d1be7d503b165a` with pinned SHA-256 registry entries and aliases `waraqa-v1` (F16 default), `waraqa-v1-f16`, `waraqa-v1-q6_k`, `waraqa-v1-q8_0`. | `models/convert-waraqa-to-gguf.py`, `src/waraqa_ocr.{h,cpp}`, `tools/dump_waraqa_reference.py`, `tools/render_waraqa_lines.py`, `src/crispembed.{h,cpp}`, `src/ocr_orchestrator.{h,cpp}`, `examples/cli/main.cpp`, `examples/cli/model_mgr.cpp`, `examples/cli/model_hashes.h`, `examples/server/server.cpp`, `tests/test_waraqa{,_diff}.cpp`, `tests/test_waraqa.py`, `tests/test_paddle_sequence.cpp`, `tests/results/waraqa/20261231/` (`quant-sweep.json`, `publish.json`), `docs/waraqa-ocr.md`, `docs/environment-variables.md` | Synthetic GGUF contract cases pass in `test-paddle-sequence`; step-by-step ONNX parity via `tools/dump_waraqa_reference.py` + `test-waraqa-diff` (53 stages; F32 all cos_min 1.0000000, logits max_abs 3.1e-5, text equal, 0/65 argmax mismatches; F16 also PASS) on the Qari comparison fixture; crispembed-quantize sweep on 9 lines in `tests/results/waraqa/20261231/quant-sweep.json` (`q6_k` 12.3 MB 0/844 argmax mismatches, `q8_0` 1/844, 4-bit 9-11/844 with stage rows below 0.999); published files read back from the Hub and hash-checked, q6_k/q8_0 quantize commands reproduce the published bytes, aliases decode `أبجدية عربية`; `test-waraqa` prints text, visual order and timing; `tests/test_waraqa.py` wiring checks pass. |
| WARAQA-02 | Done ([#459](https://github.com/CrispStrobe/CrispEmbed/pull/459); panel measured locally, Tesseract-LSTM `ara` baseline included; Qari 2B measured in WARAQA-03) | Real-scan Arabic print CER panel for Waraqa v1 F16, `q6_k`, `q8_0` against Tesseract-LSTM `ara` on independently scanned Arabic Wikisource proofread pages (9 quality-3 pages, 3 books, 185 line crops, including tashkeel, ornate Quran brackets and a dagger alif); reusable benchmark script, frozen manifest and receipts; hosted Colab/Kaggle reserved for heavier panels (Qari 2B, 4-bit, larger split). | `tools/bench_waraqa_panel.py`, `tests/results/waraqa/20270101/` (`manifest.json`, `panel-summary.json`, `cer-panel-{f16,q6_k,q8_0}.json`, `cer-panel-tesseract-ara.json`), `tests/data/waraqa-panel/` (185 PNG crops), `docs/waraqa-ocr.md` panel section, `tests/test_waraqa.py` (`WaraqaPanel`) | Local CPU 1 Jan 2027, 185 lines: F16 norm CER micro/macro 0.0226/0.0229, 121 exact, raw CER 0.0861; `q6_k` 0.0227/0.0230, 120 exact, raw 0.0860; `q8_0` 0.0226/0.0229, 121 exact, raw 0.0860; Tesseract-LSTM `ara` 5.5.2 `--psm 13` norm 0.1383/0.1394, 8 exact, raw 0.2420. 19 tested pages rejected with reasons recorded in the manifest. | 2027-01-01 UTC. Keep the gate `CRISPEMBED_WARAQA_OCR` default-off. Open: 4-bit publication CER gate, larger hosted panel incl. U+06D6..U+06ED marks, hosted CI auto-download consumer test. |
| WARAQA-03 Qari 2B comparison | Done ([#461](https://github.com/CrispStrobe/CrispEmbed/pull/461); hosted Colab T4 measurement) | `feat/waraqa03-qari-20270101` from `bf704788f` | Qari 2B comparison on the frozen 185-line panel: predictions-engine ingestion in `tools/bench_waraqa_panel.py`, hosted runner `tools/bench_waraqa_panel_qari.py` (card prompt, PEFT key remap for transformers 5.x), receipts `tests/results/waraqa/20270101/cer-panel-qari-{0.2.2.1,v0.3}.json` + `panel-summary.json`, `docs/waraqa-ocr.md`, `tests/test_waraqa.py` | Hosted Google Colab Tesla T4 (Colab session; L4 allocation timed out), 1 Jan 2027, 185 lines: Qari-OCR 0.2.2.1 VL-2B norm CER micro/macro 0.1907/0.1779, WER 0.1690/0.1565, 65/185 exact, raw CER 0.3479; Qari v0.3 VL-2B norm CER 0.8261/0.7833 (HTML structural tags in every line), 0 exact, raw 0.9360; per-line predictions and timings in receipts; `tests/test_waraqa.py` passes | 2027-01-01 UTC. Keep `CRISPEMBED_WARAQA_OCR` default-off. Open: 4-bit publication CER gate, larger hosted panel incl. U+06D6..U+06ED marks, hosted CI auto-download consumer test, Qari v0.1 / prompt-ceiling variants not run. |
| WARAQA-05 larger panel | Done ([#473](https://github.com/CrispStrobe/CrispEmbed/pull/473); extended panel `wikisource-arabic-print-extended-v2`) | `feat/waraqa05-larger-panel-20270101` from `610944208` | Second frozen real-scan panel, book-disjoint from WARAQA-02: 29 quality-3/4 Arabic Wikisource `Page:` pages of أربعة كتب (rum 1951 8 pages/173 lines, mudh 1956 11/240, damaa 1914 8/90, tijan 2/45), 548 crops, U+06D6..U+06ED census, receipts `tests/results/waraqa/20270101-v2/`, crops `tests/data/waraqa-panel-v2/`, `docs/waraqa-ocr.md`, `tests/test_waraqa.py` | Local CPU 548 lines: F16 norm CER 0.0374/0.0399 raw 0.0605 exact 126/548; q6_k 0.0372/0.0397, 127; q8_0 0.0372/0.0397, 128; q4_k 0.0381/0.0404, 123; Tesseract `ara` norm 0.2307/0.2382, 5 exact; 275 pages evaluated, 246 rejects recorded | 2027-01-01 UTC. Open: U+06D6..U+06ED marks (no quality-3/4 page pairs line-for-line), Qari 2B/q4_0/iq4_nl not run on v2, hosted CI. |
| WARAQA-06 Quranic marks | Done (synthetic minimal-pair panel `synthetic-quranic-marks-minimal-pairs-v1`; bounded real-source re-check negative; PR [#479](https://github.com/CrispStrobe/CrispEmbed/pull/479)) | `feat/waraqa06-quranic-marks-20270101` from `064b98635` | Bounded re-check of ar.wikisource ns=104 quality>=3 (`insource:/[ۖ-ۭ]/`: 108 hits, 73 quality-3/4 pages, 27 books; specimen geometry mismatches) and Quran editions/open datasets; frozen synthetic minimal pairs (50 base lines from WARAQA-02/v2, 100 PNGs, 200 insertions, deterministic word-end insertion rule, Geeza Pro pixel-diff glyph verification, per-mark counts, Waraqa alphabet 7/24); receipts `tests/results/waraqa/20270101-marks/{manifest,panel-summary,real-source-search,cer-panel-*}.json`, crops `tests/data/waraqa-panel-marks/`, `tools/build_waraqa_marks_panel.py`, `tools/bench_waraqa_panel.py` mark metrics, `docs/waraqa-ocr.md`, `tests/test_waraqa.py` `WaraqaMarksPanel` | Local CPU 100 lines (50 clean + 50 marked): F16 raw/norm CER 0.0526/0.0138 (27/73 exact), q6_k 0.0524/0.0138 (27/73), q8_0 0.0524/0.0138 (27/73), q4_k 0.0535/0.0138 (26/72), Tesseract 0.0992/0.0352 (19/35); all 200 reference marks emitted 0/200 (deleted 200/200), marked raw exact 0/50; clean raw 0.0175 vs marked 0.0854 (F16) | 2027-01-02 UTC. Real-scan mark gate open; synthetic is not real-scan provenance; keep `CRISPEMBED_WARAQA_OCR` default-off. |
## Medieval manuscript HTR — 25 December 2026

Handwritten text recognition and layout segmentation for medieval manuscripts
(targeting diplomatic transcription of sources such as `manuscripta.at`).
CrispFolio is the first consumer ([its lanes](https://github.com/CrispStrobe/CrispFolio/blob/main/docs/PLAN.md)).
Only permissive/redistributable weights (Apache-2.0, MIT, CC-BY-4.0) are
eligible; non-commercial research weights (such as `stanford-oval/churro-3B`,
Qwen Research License) are excluded.

| ID | State | Bounded scope | Files | Exit evidence |
|---|---|---|---|---|
| HTR-01 | Done ([record](HISTORY.md#medieval-manuscript-htr--25-december-2026)) | Kraken PP-OCRv6 recognizers (`small-models-for-glam/kraken-ppocrv6-{tiny,small,medium}`, Apache-2.0): extend converter (`RepDWConv` algebraic fusion, UUID-prefixed safetensors, `kraken_meta` codec/height) and `src/ppocrv6_ocr.cpp` (`input_height` from metadata, `invert_rgb` normalization, right-context padding, masked SE/SVTR attention, NFD CTC decode). Preserve Paddle `H=48` BGR path bit-identically. | `models/convert-ppocrv6-to-gguf.py`, `src/ppocrv6_ocr.cpp`, `tests/test_ppocrv6_kraken.py` | Exact Python↔C++ numerical parity (logit max abs < `1e-4`, cosine `1.000000`, identical decoded text) on synthetic and real `tiny`/`small` checkpoints; Paddle `H=48` BGR path untouched. |
| HTR-02 | Done ([record](HISTORY.md#medieval-manuscript-htr--25-december-2026)) | Medieval TrOCR recognizers (`LaMOP/TrOCR_Manicule_2026_Latin_Medieval`, `magistermilitum/tridis_v2_HTR_historical_manuscripts`, MIT): extend `models/convert-trocr-to-gguf.py` (zero-PyTorch safetensors loader, HF `VisionEncoderDecoderModel` special-token precedence, `decoder.scale_embedding`/`activation_function`/`layer_norm_eps`, `encoder.rgb_input`/`layer_norm_eps`, `trocr.byte_level_bpe`, dual `embed_tokens` collision resolution, tied `lm_head` deduplication, 1D F32 under `--fp16`) and `src/math_ocr.cpp` (GPT-2/RoBERTa Byte-Level BPE UTF-8 detokenizer, ViT RGB PIL-resize path, ViT single-CLS batch offset fix, per-stage `layer_norm_eps`, `CRISPEMBED_TROCR_BYTE_LEVEL_BPE=0` & `CRISPEMBED_TROCR_RGB=0` gates). | `models/convert-trocr-to-gguf.py`, `src/math_ocr.cpp`, `docs/environment-variables.md`, `tests/test_trocr_medieval.py` | Synthetic `Manicule` (asymmetric cross-attn, tied head) & `tridis_v2` (stale embed table, explicit head) F32 encoder parity `cos>=0.9999999`, `max_abs=1.67e-6`, exact medieval UTF-8 (`In p̃ncipio ſcriptū æternū ꝑ`), RGB preservation & kill-switches; real `LaMOP/TrOCR_Manicule_2026_Latin_Medieval` F16 (638.3 MB) 12L ViT parity `cos=0.9999997` and verbatim Latin/accented UTF-8 decode. |
| HTR-03 | Done ([record](HISTORY.md#medieval-manuscript-htr--25-december-2026)) | Kraken BLLA baseline/region layout segmenter (`small-models-for-glam/kraken-blla-base`, Apache-2.0, ~1.3M VGSL CNN+BiLSTM): converter (`blla.mlmodel` protobuf → GGUF `kraken_blla`), native runtime (`5×Conv+ReLU+GN(32)` + separable horizontal/vertical `BiLSTM(32)` + `1×1` sigmoid head + baseline/region vectorization + column reading order), C ABI (`crispembed_blla_*`). | `models/convert-kraken-blla-to-gguf.py`, `src/kraken_blla.{h,cpp}`, `src/crispembed.{h,cpp}`, `CMakeLists.txt`, `tests/test_kraken_blla.cpp`, `tests/test_kraken_blla_parity.py` | Exact forward-pass parity against Python VGSL (`cos=1.0000000`, `max_abs=8.345e-7` at F32; `cos=0.9999937` at F16), model-free two-column/marginalia/separator unit tests, and end-to-end BLLA → Kraken PP-OCRv6 two-column folio smoke test. |
| HTR-04 | Done ([record](HISTORY.md#medieval-manuscript-htr--25-december-2026)) | `ENC-PSL/Medusa0.2Line-4B` (CC-BY-4.0, Qwen3.5-4B line-level medieval HTR): zero-PyTorch streaming BF16/F16/F32 converter (`models/qwen35_medusa02_profile.py`, `models/convert-qwen35-ocr-to-gguf.py --profile medusa02-4b`, format 7), grouped-GDN (`key_heads=16, value_heads=32`) support across `decoder_cpu`, `graph_kv_decoder`, and `ggml_pipeline`, Medusa text-before-image chat template + `\p{M}` pretokenizer + `CRISPEMBED_MEDUSA_HTR=1` gate. | `models/qwen35_medusa02_profile.py`, `models/convert-qwen35-ocr-to-gguf.py`, `src/qwen35_{frontend.h,tokenizer.cpp,delta.cpp,linear.cpp,decoder.cpp,graph_kv_decoder.cpp,ocr_gpu.cpp,ocr.h,ocr.cpp}`, `tests/test_qwen35_medusa.{cpp,py}` | Grouped-GDN prefill + multi-step cached decode parity `cos=1.000000000`, `max_abs<=3.28e-7` across `decoder_cpu`, `graph_kv_decoder`, and `ggml_pipeline`; real `ENC-PSL/Medusa0.2Line-4B` F16 (8.5 GiB) and sub-3 GB Q4_K (`2.6 GiB` / `2.728 GB`, `v.*=Q8_0`, decoder+embed=`Q4_K`) both achieve 0.00% CER verbatim medieval Latin & Old French transcription (`mean_conf=0.9752`/`0.9576`, `12.0s`/`13.7s` on 4 CPU threads). |

### Handwriting follow-ups — 31 December 2026

Extends the HTR lanes above with the small permissive line recognisers found in the
Hebrew and Arabic survey (report: `research-htr-candidates-20261231.md` outside the repo).
Same rule: permissive/redistributable weights only.

| ID | State | Bounded scope | Files | Exit evidence |
|---|---|---|---|---|
| HTR-05 | Done ([record](HISTORY.md#kraken-ppocrv6-named-aliases-and-real-handwriting-benchmark--31-december-2026)) | Published `cstr/kraken-ppocrv6-GGUF` rev `5da1fff7` (F16 tiny/small/medium ~0.69M/~3.24M/~15.92M params, Apache-2.0, Zenodo 21788403/21788405/21788410) and registered aliases `kraken-ppocrv6-{tiny,small,medium}` with SHA-256 pins; real-handwriting benchmark on 40 `Teklia/HOME-Alcar-line` (MIT) medieval Latin lines (mean CER tiny 0.2565 / small 0.2397 / medium 0.2290; no LM/beam). | `examples/cli/model_mgr.cpp`, `examples/cli/model_hashes.h`, `docs/kraken-ppocrv6.md`, `README.md`, `tests/test_kraken_ppocrv6.py`, `tests/results/htr/kraken/20261231/` | Aliases pinned and verified; benchmark JSON committed. Corrected the earlier H=128 note: kraken checkpoints are H=96. Open: no 4-bit quant published; only 40 lines, one benchmark. |
| HTR-06 | Published (F16/Q8_0 on Hub; record: `tests/results/heocr/20261231/publish.json`) | HeOCR Hebrew readers: port `HeOCR/heocr-reader-handwriting` v1.4 (Apache-2.0, HTR-VT+CTC, 64 px, 55 classes, dynamic int8, 3-scale beam + 6-gram LM + word prior, bidi logical order); siblings mobile v1.0, print v1.1, modern v1.1, pointed v2.0, literature v1.0 not yet graph-checked. | `models/convert-heocr-to-gguf.py`, `src/heocr_ocr.{h,cpp}`, `tools/dump_heocr_reference.py`, `docs/heocr-ocr.md`, `tests/test_heocr*`, `tests/results/heocr/20261231/` | 86-stage ONNX parity F32 cos_min 1.0000000 / F16 PASS, F32/F16 9/9 text and 0/2274 argmax; quant sweep recommends F16 + Q8_0; Apache-2.0 notices kept; publication handoff (no HF credentials), Hebrew handwriting CER and sibling readers still open. |
| HTR-06 | Done ([#448](https://github.com/CrispStrobe/CrispEmbed/pull/448); record `HISTORY.md#heocr-sibling-graph-check-and-handwriting-cer-panel--31-december-2026`) | HeOCR Hebrew readers: published `HeOCR/heocr-reader-handwriting` v1.4 (Apache-2.0, HTR-VT+CTC, 64 px, 55 classes, dynamic int8, 3-scale beam + 6-gram LM + word prior, bidi logical order) on `cstr/heocr-handwriting-v1.4-GGUF`; sibling graph check of mobile v1.0, print v1.1, modern v1.1, pointed v2.0, literature v1.0, fullypointed v1.0, table v1.2, scan-table-detector v1.3 (+ heocr-order absent, flatten-uvdoc UVDoc, heocr-tess-* Tesseract); 100-line Hebrew handwriting CER panel on CC0 DEV rows. | `docs/heocr-ocr.md`, `tests/results/heocr/20261231/siblings-graph-check.json`, `tests/results/heocr/20261231/cer-panel{,-manifest}.json`, `tools/bench_heocr_handwriting_panel.py`, `tests/test_heocr.py` | 86-stage ONNX parity F32 cos_min 1.0000000 / F16 PASS, F32/F16 9/9 text and 0/2274 argmax; quant sweep recommends F16 + Q8_0; sibling graph check: none matches the v1.4 HTR-VT contract exactly (mobile needs converter generalization; print family is a separate CRNN architecture), none converted or run; CER panel norm micro 0.2694 / raw 0.2687 / norm_np 0.2622 (100 lines, 0 encoded failures). |
| HTR-07 | Blocked, licence gate | `cyttic/hebrew-ocr-android` (Hebrew TrOCR-CTC): HF card YAML front matter says `license: cc-by-nc-sa-4.0`, while the body text claims MIT for their own files (`mlm_tiny_int8.onnx` and `dictabert_vocab.txt` are derived from `dicta-il/dictabert-tiny`, CC BY 4.0). Source repo `github.com/cyttic/android-hwrg` returns 404, so the MIT claim cannot be confirmed from a code licence. Files: `line_int8.onnx` 105.87 MB (TrOCR-base ViT encoder + 2-layer transformer CTC head, 198 classes, pixel_values B×3×384×384 in [-1,1], cols B int64, log_probs B×288×198, dynamic int8 except ViT layer-2 MLP fc2 fp32), `line_large_int8.onnx` 331.94 MB (TrOCR-large 24 layers, layer-0 MLP fc2 fp32), `charset.json`, `heb_char6_kn.bin.gz` 19.08 MB (char 6-gram KN LM), `mlm_tiny_int8.onnx` 60.49 MB (DictaBERT-tiny CC BY 4.0 reranker), `dictabert_vocab.txt`. Do not port or publish until the author clarifies the HF-YAML NC tag vs MIT body text. | docs note | Unblock condition: author clarification or a separately licensed source (encoder-decoder TrOCR is a different graph from this CTC head). |
| HTR-08 | Done ([record](HISTORY.md#pylaia-home-alcar-medieval-latin-line-ocr--1-january-2027)) | `Teklia/pylaia-home-alcar` (MIT, 5.36M, 4 conv blocks + 3x bidirectional LSTM + CTC, H=128, 130 classes) as a Latin CRNN-CTC baseline: converter, native runtime (engine 30, `CRISPEMBED_PYLAIA_OCR` default-off), PyTorch-stage diff harness, quantize sweep, 40-line HOME-Alcar panel vs Kraken PP-OCRv6, published `cstr/pylaia-home-alcar-GGUF` (F16 + Q8_0). | `models/convert-pylaia-to-gguf.py`, `src/pylaia_ocr.{h,cpp}`, `tools/dump_pylaia_reference.py`, `tests/test_pylaia{,_diff}.cpp`, `tests/test_pylaia.py`, `tests/results/pylaia/20261231/`, `docs/pylaia-ocr.md` | 21-entry stage diff F32 cos_min 1.0000000 / F16 PASS (0/112 argmax, text identical); quant sweep F16/Q8_0 9/9 lines; 40-line home-alcar CER micro 0.0845 F16 / 0.0849 Q8_0 vs Kraken PP-OCRv6 medium 0.2407 on the same lines (greedy, no LM). |
| HTR-09 | Done ([record](HISTORY.md#muharaf-arabic-handwriting-line-ocr--31-december-2026)) | `sdkv2/muharaf-arabic-ocr` (4.25M CNN-Transformer-CTC with height attention pooling; backbone CER ~0.170 greedy, 0.1331 full pipeline on Muharaf test). Licence cleared: MIT per the HF model card (`license: mit`); weights/code MIT, training dataset Muharaf is CC-BY-NC-SA-4.0 and not redistributed. Converter, native runtime (engine 31 `CRISPEMBED_MUHARAF_OCR` default-off), PyTorch-intermediate 42-stage diff, quantize sweep (F16 + Q8_0 published in `cstr/muharaf-arabic-ocr-GGUF`), bounded 100-line Muharaf test CER panel (greedy CTC raw CER 0.1710 F16/Q8_0, PyTorch 0.1713). | `models/convert-muharaf-to-gguf.py`, `src/muharaf_ocr.{h,cpp}`, `tools/dump_muharaf_reference.py`, `tests/test_muharaf*`, `tests/data/muharaf/`, `tests/results/muharaf/20261231/`, `docs/muharaf-ocr.md` | Licence cleared (MIT); F32/F16 stage parity 42/42; F16 + Q8_0 published and hash-verified; 100-line CER panel. Open: beam + 5-gram/neural LM + risk reranker driver unpublished, full 1,334-line CER. |
| HTR-10 | Done ([record](HISTORY.md#kraken-genizah-blla-segmenter--1-january-2027)) | `isaacmg/kraken-genizah-segmenter` (Apache-2.0, kraken 7 TorchVGSL BLLA fine-tune of the kraken-blla-base family; released `ktivseg_e10.safetensors`; 6 convs + GN(32) + 4 separable BiLSTMs, RGB H=1800, 4 classes): safetensors+`kraken_meta` converter (`blla.layer_specs`/`layer_names`), Pillow-LANCZOS kraken 7 preprocessing and `kraken_blla_diff` in `src/kraken_blla.{h,cpp}`, PyTorch-hook dump, real-crop stage parity and full-page BLLA parity on a public-domain Genizah page, quantize sweep, published `cstr/kraken-genizah-blla-GGUF` (F16 + Q8_0). | `models/convert-kraken-safetensors-to-gguf.py`, `src/kraken_blla.{h,cpp}`, `tools/dump_kraken_blla_reference.py`, `tools/parity_kraken_blla_page.py`, `tools/sweep_genizah_blla_quant.py`, `tests/test_kraken_blla_diff.cpp`, `tests/test_kraken_blla_parity.py`, `tests/test_genizah_blla.py`, `tests/data/genizah/`, `tests/results/genizah-blla/20261231/`, `docs/kraken-genizah-blla.md` | Licence Apache-2.0; F32 18/18 stage PASS on 4 real crops (cos_min >= 0.9999999, 0 argmax/143,550), F16 qualified policy 18/18 PASS (cos_min >= 0.9995027); full Genizah page F32 prob-map cos 1.0000000 max_abs 6.7e-6 argmax 0/2,431,800, 23/23 baselines 1/1 region; F16 + Q8_0 published and hash-verified. Open: `views.py` multi-view, exact kraken vectorization, segmentation GT panel, JPEG decoder alignment, hosted CI/WASM. |
| HTR-11 | Done ([#453](https://github.com/CrispStrobe/CrispEmbed/pull/453); [record](HISTORY.md#medieval-data-trocr-medieval-script-recognizers--1-january-2027)) | `medieval-data/trocr-medieval-{base,print,textualis}` are MIT on the HF cards and eligible through the existing TrOCR converter; `dh-unibe/trocr-medieval-*` return 401 (gated) and are excluded unless access is granted. Ported 3 models (`base`, `print`, `textualis`): `encoder.resample=2` metadata + Pillow-exact bilinear preprocessing, UTF-8 sanitisation, PyTorch-hook 221/169/208-stage diff, quantize sweep (F16 + Q8_0 published), CATMuS/medieval test CER/WER panels, 9 registry aliases. | `models/convert-trocr-to-gguf.py`, `src/image_preprocess.cpp`, `src/math_ocr.cpp`, `tools/`, `tests/results/trocr-medieval/20270101/`, `docs/trocr-medieval.md` | Stage parity PASS F32/F16 (cos_min >= 0.999), quant sweep q8_0 3/3 lines + 0 argmax, CATMuS test panels (60 lines each), published hash-verified GGUFs. |
| HTR-12 | Reference only, excluded | Non-commercial or unusable sources: MiDRASH Geniza 01 (Zenodo 17931017 / 18732245, 23 MB Kraken mlmodel, CC BY-NC-SA 4.0, CER ~0.24 on religious pages), BiblIA (Zenodo 5167263, CC BY-NC-SA 4.0; HTR-United lists CC BY-SA 4.0), Vilne Yiddish (CC BY-NC-SA 4.0), CATMuS Medieval (check licence) and the 10 of 21 Hebrew handwriting datasets marked non-commercial or research-only. Tikkoun Sofrim published no weights or ground truth (Dataverse doi 10.34894/THXK32 holds papers only). HTR-United Hebrew/Yiddish entries are ground-truth data, mostly NC/SA, usable for training only after review. Dicta's OCR/HTR is proprietary (web/API); only its NLP models (DictaBERT etc.) are open and already handled under DIA-09. | docs note | Licence quotes recorded; no integration or training on excluded sources. |

## Historical documents beside Kraken and OCR-D — 28 December 2026

The goal is the page quality of Kraken 7.3 and of OCR-D's Eynollah workflow
without Python, Java or a server. Both are Apache-2.0. The Eynollah weights are
Apache-2.0 on Hugging Face and CC BY 4.0 on [Zenodo](https://zenodo.org/records/21381102).
Every new path starts behind a gate and is compared with the original program on
the same pages, first by stage and then by decoded text.

| ID | State | Bounded scope | Files | Exit evidence |
|---|---|---|---|---|
| HTR-05 | Done ([record](HISTORY.md#kraken-line-images-and-right-to-left-order--28-december-2026)) | Line images of Kraken 7.3, masked and straightened: `crispembed_line_image`. The ridge filter, path tracing and seam outlines are not ported, because on detected lines they [gain nothing measurable](tests/results/htr/kraken-lines/README.md) over a box | `src/kraken_line_image.*` | Same bytes as Kraken. CrispFolio reads corrected outlines with it |
| HTR-06 | Right to left done (same record) | `crispembed_blla_set_right_to_left`, and `CRISPEMBED_BLLA_KRAKEN_ORDER` for left-to-right pages. Open: a neural order, only when a trained model with a clear licence exists | `src/kraken_blla.cpp` | Equal to Kraken on nine pages |
| HTR-07 | Text lines done ([record](HISTORY.md#old-printed-books-with-eynollahs-models--28-december-2026)) | Eynollah text line and main region models run in ggml, with column-aware reading order. Open: use of the regions, since [masking extra lines](tests/results/htr/eynollah/README.md#line-detection) did not pay, and facing-page text at the scan edge | `src/eynollah_seg.*`, `src/ocr_reading_order.h` | A page-edge crop that removes extra lines and loses none |
| HTR-08 | Done (same record) | Eynollah CNN-RNN recogniser and `--ocr-engine eynollah`. Open: download by name (CC BY 4.0), slanted lines through `crispembed_line_image`, reading without the black-and-white pass | `src/eynollah_ocr.*` | Character errors no higher on the pages of the receipt |
| HTR-09 | Done | PAGE export with baselines and the [OCR-D processor](tools/ocrd/README.md) | `src/page_xml.*`, `tools/ocrd/` | [Results](tests/results/htr/eynollah/README.md#page-xml) |
| HTR-10 | Done ([record](HISTORY.md#fine-tuned-kraken-models--28-december-2026)) | Training round trip: corrected lines to PAGE XML, `ketos train`, conversion ([guide](docs/kraken-fine-tuning.md)). Open: speed, 0.70 s per line against 0.51 s in Kraken on one thread, 0.31 against 0.17 s on four; and whether PaddleOCR models should leave the ggml graph on processors | `src/ppocrv6_ocr.cpp`, `docs/kraken-fine-tuning.md` | Wide lines no slower than in Kraken, same text |
| HTR-11 | Parked | Kraken party (Swin and a small Llama, whole pages with line prompts) | none | Revisit when 05 to 08 are measured |

Not planned: ocrd_calamari (GPL-3.0), cor-asv-ann (TensorFlow 1), the Java
post-correction of ocrd_cis, a trainer in ggml.

## Compact OCR support and quality gates

This plan governs new OCR adoption and promotion of existing models and
precisions. Keep historical test results and model cards available as evidence.

- **License eligibility.** Require the exact weights, inherited components and
  any required helper code to permit the intended use and distribution in the
  EU. Exclude research-only weights, including TeleOCR and its existing
  quantizations, and geographically incompatible weights, including HunyuanOCR.
  Remove excluded models from supported/default selection and new publication
  work. Retain their prior research receipts. Check OXR, Surya 2/2.5 and both
  NVIDIA models against their exact terms before promotion. Indra remains
  source-analysis only until its weight terms permit the intended use.
- **Artifact budget.** Require less than 3,000,000,000 bytes for the complete
  Q4_K package, including required vision weights, projectors, companion models
  and task-specific weights. F16 or Q8_0 can serve as references and can qualify
  when the complete package also fits. Record exact byte counts and measure peak
  RAM and VRAM separately. Defer Qianfan-OCR from this compact lane. Its full
  BF16 checkpoint is 9.48 GB and we have no verified sub-3 GB Q4_K conversion.
- **Quality.** Treat a model, precision and task profile as **experimental-only**
  for any document class where it exceeds 3% character error rate (CER) on a
  held-out page or returns an incomplete result. A mixed-page average cannot
  hide a failing class. Untested classes and unmeasured variants are
  **unqualified** for default selection. Mark the status in the registry, CLI
  and server model listings, and consumer/default routing. Preserve explicitly
  qualified scopes. For document parsing, also score reading order and table
  structure on independently annotated pages.
- **Attribution.** Compare pinned upstream and native output on identical page
  pixels, prompts, resize budgets and stop settings. Separate upstream quality,
  native port fidelity and quantization loss. Use original dumper tensors and
  `crispembed-diff` for the first differing stage and decision logits. Report
  raw completion and per-page scores alongside aggregate scores. Execute builds
  and inference on Kaggle CPU or GitHub CI, with authorized hosted GPU runs where
  needed. Keep heavy inference off the Windows notebook.

| Work order | Models and deliverable |
|---|---|
| 1. Qualify existing native work | Finish **MinerU2.5-Pro-2605** and **LightOnOCR-3-0.8B**, then **LightOnOCR-3-1B**. MinerU 2605 F32/F16 matched 8/8 decoded cases and Q8/mixed Q4 matched 6/8 with layout changes. Resolve the current precision, document-completion and consumer gaps before registering another default. Replay **OvisOCR3** on the official document Markdown task with separately frozen gold. Its existing plain OCR two-column failure remains experimental-only. |
| 2. Add compact candidates | Start with **Uzhi-OCR-Luma-3.1** on degraded scans. Its upstream BF16 weights are 1.71 GB and it is based on the OvisOCR3 architecture. Next evaluate [**Soma-1X-lite**](docs/soma-1x-lite-qualification.md), [**Granite Docling V2 500M and 2B**](docs/granite-docling-v2-qualification.md) for DocLang, and **Infinity-Parser2-Flash** for structured parsing. The Granite V2 2B third-party Q4_K_M pair is 2.064 GB including its projector and still needs quality and native checks. Verify each complete package and compare against PaddleOCR-VL 1.8 and GLM-OCR before promotion. |
| 3. Cover distinct compact workflows | Complete **Nemotron 3.5 Parse** from its native frontend through C-RADIO and the decoder. Evaluate **Nemotron OCR v2** as a PP-OCR alternative for region-level text and reading order, counting all three model components. Include **Surya 2 and 2.5** only after license eligibility is established, and distinguish them from the existing Surya detector. |
| 4. Cover remaining exact checkpoints | Assess **Falcon-OCR**, **LightOnOCR-1B-1025**, **PaddleOCR-VL 1.5**, **MinerU2.5-2509** and **MinerU2.0-2505** for an eligible sub-3 GB artifact and a distinct benchmark or compatibility need. Keep already registered **Unlimited-OCR**, **PaddleOCR-VL 1.6/1.8**, **MiniCPM-OCR**, **LightOnOCR-2**, **MinerU Pro 2604**, **GLM-OCR** and **OvisOCR2** as pinned controls. Include **OXR-1.0** where its terms allow. |

Use the [document evaluation contract](docs/ocr-document-evaluation.md) and
[existing qualification evidence](docs/ocr-benchmark-expansion.md) to freeze the
page splits, task settings and scorers. Use
[Real5-OmniDocBench](https://huggingface.co/datasets/PaddlePaddle/Real5-OmniDocBench),
[olmOCR-bench](https://huggingface.co/datasets/allenai/olmOCR-bench) and
[OmniParseBench](https://huggingface.co/datasets/datalab-to/omni_parse_bench) as
separate benchmark tracks. The 3% CER gate uses the paired held-out OCR results.

## Active qualification continuation — 3 December 2026

[The current actual-results and executable handoff](docs/validation/qualification-20261203/STATUS.md)
records completed evidence, exact open PRs and queued hosted-admission blockers.
It supersedes earlier pending-run prose in this continuation.

The user authorized parallel progress across the six current follow-up areas.
Baseline is main `bb0e7a7eb5d1315c9baa4941bd5e5a09415653b3`, released runtime
v0.17.21. Three bounded source-only agent lanes run in isolated worktrees;
builds, corpus/model/reference execution and platform qualification stay on
GitHub Actions or authorized Kaggle resources. No broad `ci:full`, automatic
model publication, runtime release or unqualified default flip is part of this
claim. Existing gates and rejected alternatives remain intact.

| Lane | Branch | Concrete completion gate |
| --- | --- | --- |
| PP-OCRv6 | `qual/ppocrv6-20261203` | Corrected tiny activation reference, declared full-page corpus, decoded/error and detector/recognizer confidence evidence with immutable sources |
| Release consumers and Arabic mobile | `qual/release-mobile-20261203` | v0.17.21 release-byte/installed-consumer controls and standalone Arabic iOS/Android package/consumer evidence; report unsupported platform boundaries |
| GPU residency | `perf/gpu-residency-20261203` | Identify the actual CPU-fallback operator before proposing a default-off placement correction; preserve exact outputs and unresolved Ovis residual/default boundary |
| Roadmap reconciliation and MoGe-3 | `coord/qualification-20261203` | Current-state precedence and closed-task corrections; complete-model M0 reference/input/source protocol and actual hosted evaluation or precise external blocker |

Actual bounded results now returned:

- Release/SDK [PR276](https://github.com/CrispStrobe/CrispEmbed/pull/276): all16
  release identities, three desktop PCS consumers (67/67 each head,6/6 decoded),
  and iOS Simulator/Android emulator complete ABI3 plus installed-SDK consumers
  pass. Physical devices remain unqualified; SDK publication is separate.
- Actual CrispSorter app modules pass21/21 controls at pinned app169de567 and
  runtime0.17.21 in [47006062939](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47006062939).
  Retained licence/embedding/OCR assertions pass without an app repin. This does
  not qualify the complete UI, embedding numerical parity or physical devices.
- PP-OCR [PR279](https://github.com/CrispStrobe/CrispEmbed/pull/279), aligned
  hosted47008561846, passes scalar/accepted-graph observer
  neutrality and the unchanged tiny gold floor/text. Default-bucket pages have
  authored3-line CER/WER0 and receipt42-region CER0.022113/WER0.171429.
  Recognition confidence remains unavailable(-1); CTC diagnostics do not make
  it a calibrated production score. The source-bound lane report retains prior
  harness/geometry failures and limits.
- GPU [PR278](https://github.com/CrispStrobe/CrispEmbed/pull/278) preserves one
  accepted but still provider-queued probe. No actual operator attribution or
  production placement correction exists; do not submit a duplicate attempt.
- MoGe-3 complete third-party Apple evaluation passes its supported lower-token
  profile below. Original Microsoft parity, native M1–M5 and mesh quality remain.

These successful calls are retained without repeat execution. Exact-head PR
checks/review and integration are separate from the recorded hosted results.

Main source `7f7fb6a44ab7fe756615956581b52b884cdfca46` is now verified green:
13 push workflows plus scheduled OCR regression47026341965, all62 check/workflow
states. Q8 and registry-default PCS pass67/67 across all four heads, decoded6/6;
fullstop is reached and passes. The [verified source receipt](docs/validation/qualification-20261203/main-verified.json)
keeps scheduled OCR execution distinct from push events. GPU admission remains
blocked at04:27:48 UTC; no operator or placement fix is claimed.

Integration evidence (normal merges, no repeated model calls):

| PR | Reviewed head | Exact-head checks | Main merge |
| --- | --- | ---: | --- |
| [276](https://github.com/CrispStrobe/CrispEmbed/pull/276), release/mobile | `f86dd1d73ecfcb8f50d05b02bd10cee5189f913b` |37 green after settling|`fcb559310ee07055813fd80fe3afd45d94aa512a`|
| [278](https://github.com/CrispStrobe/CrispEmbed/pull/278), GPU diagnostic/handoff | `3402bc52a8c31bf31ddfc3596d66d1d985058844` |30 green after settling|`2a4b6d170f4408cfb65d85bbf8730b2e66447e41`|
| [277](https://github.com/CrispStrobe/CrispEmbed/pull/277), roadmap/app/MoGe | `ad4eeef8f75da3307dd139d88a586e4e9e1d0adf` |2 green after settling|`fa983beea3691f138bce455772df97365f8d640f`|
| [279](https://github.com/CrispStrobe/CrispEmbed/pull/279), PP-OCR | `f172faae997643420f546b40aaf492314e041c0c` |50 green after settling|`7f7fb6a44ab7fe756615956581b52b884cdfca46`|

The integrated default-off PP-OCR CTC mean recognition probability path,
[PR281](https://github.com/CrispStrobe/CrispEmbed/pull/281), now has actual bounded
qualification evidence. Frozen producer `ef14de1adea11ed1b75b87a801eb0836a65b2c88`
completed six cases: original/OFF/ON text, logits, existing heads and native
CTC decisions are exact across92 panels per arm. Maximum score/emission errors
are2.97601e-7/3.57767e-7 against unchanged original CTC on the same logits,
below1e-6. Receipt CER/WER errors remain unchanged. The capture nevertheless
remains failed at its trailing harness image-load control, before its forward;
preserve that negative and the separate static-guard failure.

The singleton [retained-native continuation47045893823](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47045893823)
passed its mandatory model-free gate and all three previously unrun controls:
scalar/fused batch API behavior and the unchanged routine tiny graph-gold.
It used the authenticated producer binaries and fixed weights/reference/input,
with exact complete source-tree and ggml closure; no native rebuild or six-case
replay. See the [combined source-bound evidence](docs/validation/ppocrv6-confidence-20261203/README.md).
PR281 passed65 exact-head check/workflow states after60 seconds of settling and
merged normally as `3296b68c72e3b61740fb3fce88f791d3a583568f`. Fetched main has
the exact qualified source tree. Its actual push punct-parity job passes Q8 and
registry-default PCS67/67 across all four heads and6/6 exact decoded cases;
fullstop is reached and passes. The [source/log/count receipt](docs/validation/qualification-20261203/pcs-main-3296-result.json)
keeps this terminal job distinct from all14 main push workflows, now verified
green after settling. Legacy also passes on this runner, without erasing its
recorded losses.

The merged [CI-only PR282](https://github.com/CrispStrobe/CrispEmbed/pull/282)
adds relevant main-push CTC unit coverage and freezes the same accepted
PCS/fullstop inputs by immutable revision and actual-file hash before unchanged
comparisons. The old Q8/fullstop direct-fetch runtime identities were not logged;
new pins do not retroactively authenticate that run. See the [accepted-byte
identity proof](docs/validation/qualification-20261203/pcs-gate-model-identities.json).
PR282 passed14 exact-head states after settling and merged normally as
`d53e496d3bc6072fe583bb36ba7eb93a65de64aa`. Its [pinned push receipt](docs/validation/qualification-20261203/pcs-main-d53-result.json)
verifies all three actual revisions/hashes/sizes and Q8/default strict67/67 across
all four heads with6/6 EXACT decoded; fullstop is reached and passing. All14
states across its three push workflows are green after settling. The earlier
full source verification is62 green states across14 push workflows; the one
unacquired macOS counter job passed at the same source/profile on its first actual
execution after a job-only retry. Only final documentation admission remains.
No PPOCR qualification replay,
model generation, baseline/tolerance change, release or default promotion.
Calibration and broader backend/tier qualification remain separate. The same GPU
request is still provider-queued at10:25:29 UTC, without operator/model results;
no duplicate is authorized.

Canonical PCS diagnosis is resolved by the mixed-precision artifact shipped
with v0.17.20: current `pcs` and q8_0 are strictly gated. The old q4_k-imatrix
artifact's recorded loss remains explicit and hash-bound. Historical PCS and
W7/PR235 pending statements below are dated evidence, not current assignments.
Do not repeat their consumed panels to update a checkpoint.


PP-OCRv6 tiny preserves horizontal CTC steps on scalar and GGML CPU. The
ordered Vulkan graph and direct batched depthwise convolution restore tiny,
small and medium line output on Windows. Use the
[recognition benchmark](PERFORMANCE.md#pp-ocrv6-vulkan-recognition-24-november-2026)
as the crop baseline for full-page qualification. The corrected tiny
activation archive and bounded CTC probability evidence are already retained
above; do not regenerate consumed references. Independent Paddle-backbone,
broader corpus/backend quality and calibration remain separate.

## Fewer CI jobs — 25 December 2026

A job waited 60 to 110 minutes for a machine and then ran for 0 to 5. The two WASM
workflows and Rust crates now have one job each ([guide](docs/ci-selection.md)), 3
instead of 10 for a change of the library, and none of them waits for another. Next:

- Build and inpainting have no job before the builds and none after them any more. A
  pull request waits once for Linux and Windows instead of two or three times in a
  row. macOS and mobile still wait after Linux; look at the times after some days.
- Lint (documented variables), Secret scan, Model-free controls and Model download
  metadata are jobs of seconds on Linux. Run them as steps of one job, each reported.
- The five ordinary workflows check `main` once a day. The other workflows still repeat
  on a push to `main` what the pull request ran; look at which of them can do the same.

## Fewer jobs in the GitHub queue — 26 December 2026

Jobs of about a minute wait 10 to 35 minutes for a machine, so what counts is how many
there are ([rules](docs/ci-selection.md)). One job now builds all three Android ABIs, one
runs the small OCR regression checks, and changes to Python tests that no lane runs start
none of the ordinary workflows. Open:

- Leaving out all Python tests and tools for WASM and Rust would save their runs for only 4
  of the last 150 merges, too few for a second set of rules.
- Compare the waits over a week before and after, not single runs.
- The workflow path filters cannot follow the lanes more closely: they apply to the
  `ci:full` label as well, which has to start everything.
- 11 of the last 25 merges had the same tree as the tested pull request. Their runs on
  main stay, since they fill the caches and main must be checked completely.

## Word alignment follow-ups — 24 December 2026

awesome-align and SimAlign are ported ([guide](docs/word-alignment.md)). Open:

- Run `tests/word_align_backends.py` on CUDA and Vulkan. Metal has the CPU's error
  rate, but took 4 to 8 times as long on GitHub's virtual Mac: time it on a real one.
- `CRISPEMBED_ENCODER_REPACK` on Arm: ggml has kernels there too. Measure speed and
  cosine to F32 as in PERFORMANCE.md, then decide the default.
- Encode many sentence pairs per graph; every sentence is one graph now, and threads
  waiting for each other take about 16 % of the CPU time at 4 threads.
- `window` compares sentences, or pieces of four words where a text has no `.`, `!` or
  `?`. On long ja-en texts with marks, MiniLM is better by pieces (74.2 to 61.7), at 400
  words hardly (64.9 to 63.0), and the other pairs are better by sentences. Neither the
  number of links nor their scores show which way is better, so both would need another
  sign, such as how well the sentences match.
- Without marks, awesome-align is up to two points worse by pieces than by links on zh-en
  and ja-en.
- Vectors that applications stored with `all-mpnet-base-v2` before the MPNet fix
  ([record](HISTORY.md)) do not match new ones and have to be computed again. Say
  so in the notes of the release that contains the fix.

## MoGe-3 native geometry runtime — 20 November 2026

Bounded M0 complete-model execution now passes on actual Apple MPS at the
checkpoint-supported1,200-token lower budget, FP32,256×192,0/1/3 refinement
steps. All569 depth tensors load strictly; depth/points/masks/cameras and memory
are retained in the [actual receipt](tests/results/moge3/apple-supported-profile-20261203.json).
This is third-party reference execution, not native ggml, original-Microsoft
numerical parity or improved mesh quality. M1–M5 remain pending; the earlier
64-token result is smoke-only and the macos-14 pre-execution refusal is preserved.

The [MoGe-3 design and implementation plan](docs/moge3.md) adds the requested
ViT-L ggml/Metal geometry lane for CrispMesh. Treat Apple execution as feasible
and keep MoGe-3 an active candidate; the upstream macOS blocker is its
FlexGEMM/Triton implementation dependency. Third-party Apple support does not
establish native CrispEmbed parity or reconstruction quality.

| Work item | State | Next action and acceptance |
| --- | --- | --- |
| MoGe-3 source/design and M0 Apple reference | Complete third-party depth graph executed at1,200 tokens with0/1/3 steps on MPS; all569 tensors strict | M0 remaining: original-Microsoft numerical parity and reconstruction input/gold. M1: FP32 conversion/dense native graph; M2–M5 remain as designed. |

Follow the plan's M0–M5 sequence: complete-model evaluation; FP32 GGUF and dense
ggml graph; CPU sparse refiner and camera recovery; measured Metal acceleration;
standalone native C/Rust integration through external-depth replay; selective
precision reduction only after full FP32 comparison. Preserve FP32 voxelization,
exact active coordinates, ties-to-even rounding, occupied-only pooling and saved
upsampling maps. Rebuild topology after geometry updates and validate focal/shift,
mask and cropped-camera conventions alongside depth.

The design records exact reviewed source revisions and the existing SAM library
packaging pattern. Native M1–M5 remain pending. No native MoGe API,
model alias, performance result, default, release or consumer pin is added by
this documentation change.

## Free OCR model priorities from ParseBench 2 — 18 November 2026

The [updated OCR expansion roadmap](docs/ocr-benchmark-expansion.md#parsebench-2-model-priorities--18-november-2026)
records the supplied ParseBench 2 snapshot, score/architecture tradeoffs, exact
license boundaries and native/publication gates. This is a planning update;
existing model owners and frozen protocols remain in place.

Finish **LightOnOCR-3-0.8B** and **MinerU2605** document/precision/artifact and
consumer qualification first, then the already integrated experimental
**LightOnOCR-3-4B** quality lane. Evaluate **KDL-Frontier-Parser-nano-v2** in a
separate optional AGPL lane after its exact grants/provenance are resolved.
**Infinity-Parser2-Flash** is the next permissive prototype if it demonstrates
a distinct benefit; **Nemotron 3.5 Parse** follows as a separate compact-backend
project. Defer **Infinity-Parser2-Pro** pending a measured server workload and
resource budget. See the [execution queue](#permissive-ocr-queue) for the bounded
next actions and preserved existing lanes.

The roadmap distinguishes published upstream pipeline scores from native
CrispEmbed results and reflects v0.17.19 LightOn0.8 progress and the later
LightOn4B source-aligned audit without promoting either beyond its evidence.
No model execution, default, registry, runtime release or app pin changes are
part of this documentation update.

## W7 completion ownership — 18 November 2026

Remaining work is paired Quds integration and the final merged consumer pin.
PR139 has three actual Office check failures: footer PAGE compatibility and
seven editor raster goldens. Resolve those failures without weakening assertions
or goldens, normally integrate the current139 source into stacked153, then
merge/pin the reviewed153 path. Its sealed historical evidence is not current
integration proof. Preserve all342sealed identities.

CrispCloud [draftPR271](https://github.com/CrispStrobe/CrispCloud/pull/271)
at `b01676d4` carries the guarded unmerged153 candidate; main still pins6245a695.
Actual signed ARM64 Runner/native-worker and normal30second startup pass at
44279211190, including signatures, sandbox/library validation and cleanup.
Final pin, manual-provider UI activation and Mac grammar remain unqualified.
Settings/manual registration stay default OFF with no automatic downloads.

F16/Q8/Q4 CPU and real CUDA assessments are complete and rejected under the
original numerical/discrete gates. The isolated AVX2/F32 development candidate
passes prepared/rawtext gates at44284405910/source `41195dc4`; it remains OFF
and unpromoted. No accepted quantized profile or broad speed result exists.

Completed Linux PR237/publication, ARM64 component/signed-app startup, finite
96-case coverage and quantization/optimization evidence are in [HISTORY](HISTORY.md),
[PERFORMANCE](PERFORMANCE.md) and the
[source-bound execution receipt](docs/validation/native-spacy-w7-20261118/owner-execution/results.json).
Preserve original W6 5/30,22/30/eight misses and new panel14/40,24/40/sixteen
misses. Never rerun either consumed grammar panel or native acceptance split.
F32 remains accepted; runtime/app release and provider activation remain open.

## Closed worksheet and native-spaCy merge checkpoints

PR235 andPR236 are merged and included in released runtimes. Their dated
pre-merge tasks have moved to [the historical record](docs/closed-worksheet-checkpoints.md)
with evidence intact. Do not treat those queued checks or merge steps as
current work. Model/platform/consumer qualification remains separately scoped.

## Arabic language support

Before releasing the classical frame changes, independently review first-person
أوحي after relative ما and ambiguous possessive nouns. Evaluate projected
stem POS separately from document UPOS on new, unselected prose.

Follow the [CrispFolio source priorities](docs/nlp-source-priorities.md) for compact v3. Close the POS gap on Arabic, Ancient Greek, Hebrew and Persian with disjoint, reviewed work-level tests. Review ambiguous titles and adjectives in disjoint Latin prose before promoting the [Latin editions candidate](docs/validation/nlp/latin-editions/README.md). Collect independent Arabic POS labels with explicit guidance for PROPN, X and NOUN. The [IAHLT calibration](docs/validation/nlp/arabic-registers/README.md) improved entity recall while lowering precision. Check multiword entity boundaries on independent documents. Test literal clitic splits against reviewed component boundaries. Extend the equal-update Greek comparison with separately annotated narrative and particle usage from disjoint authors. Extend the [three-seed Hebrew comparisons](docs/validation/nlp/replay/README.md) with equal update budgets and independently annotated historical genres before changing defaults.

The [five-language pipeline](docs/nlp-tasklist.md) is enabled in desktop builds. Before a stable release, expand independent Classical Arabic evaluation and review low attachment scores on PADT. Obtain adjudicated multiword entity spans for Greek, Latin and Persian. Qualify Biblical and Rabbinic Hebrew separately. The original Arabic v1 small Q4_K tag change on case 22 remains open.

### Data constraints from 19 November 2026

Product constraints (owner): the Quds app binary carries only MIT/MPL-compatible
code; language resources are published by us on Hugging Face/GitHub under their
own licences and downloaded by the user inside the app as **data** (no downloaded
executable code; WebAssembly inside a WebView only as a fallback; no Python
runtime); no paid data. Consequences for this repository:

- No licence-clean Arabic treebank exists for a native spaCy-style model:
  PADT (Stanza/UDPipe) is CC BY-NC-SA, UD Arabic-NYUAD needs the paid LDC Penn
  Arabic Treebank, the Camel Treebank and QALB are internal-research-only without
  redistribution, UD Arabic-PUD (CC BY-SA, 1,000 sentences) is evaluation-only.
- Candidate port, owner decision pending: CAMeL Tools weights (CAMeLBERT-MSA
  disambiguator, UD/CATiB biaffine parsers, NER; tagged MIT/Apache, trained on
  LDC/QALB data; morphology database GPL v2 kept out of the binary). Same shape as
  the spaCy transformer port.
- Licence-clean alternative: train our own heads (synthetic-error detector on
  permissive text with an MIT encoder such as XLM-R base; or silver-annotated
  tagger). Compute fits free Kaggle GPU quota; data is the bottleneck.
- Spelling and rule-based grammar live in Quds:
  [Arabic proofing roadmap](https://github.com/CrispStrobe/quds_office_suite/blob/feat/arabic-proofing-20261119/docs/roadmaps/arabic-proofing.md)
  (AyaSpell under MPL 1.1 first).
- Morphological analysis is covered licence-cleanly by Camel Morph MSA v1.0
  (CC BY 4.0 data, see below) with a native MIT port of the camel_tools analyzer;
  the GPL v2 `calima-msa-r13` database is not used.

### Morphology — native Camel Morph MSA (done on `feat/camel-morph-msa-20261119`)

`src/arabic_morph.{h,cpp}` ports the
camel_tools 1.6.0 MorphologyDB/Analyzer (MIT) to C++ with a
`crispembed_ar_morph_open/analyze/free` C ABI (standalone target
`tools/arabic_morph`). The Camel Morph MSA v1.0 database (CC BY 4.0) is data,
published as `cstr/camel-morph-msa-v1.0` (`full/` and `noprob/`, the latter
without the Penn-Arabic-Treebank-derived `lex_logprob`/`pos_lex_logprob`).
Exact against camel_tools on all 9,571 UD Arabic-PUD + stress words in NONE,
NOAN_PROP and ADD_ALL backoff and on the noprob DB; receipts in
[the validation README](docs/validation/camel-morph-msa-20261119/README.md).

Quds Office integrated the noprob bundle (Quds PR #189, native FFI isolate and
WASM worker). Provenance caveat for every variant: the lexicon was seeded from
CALIMA-Star/SAMA and reworked by hand (paper); noprob removes only the
treebank-derived numbers.

### Morphology — binary proofing database (`feat/arabic-morph-binary-20261119`)

A versioned, memory-mapped binary format
([spec](docs/arabic-morph-binary-format.md)) holds the analyzer's database
reduced to the 24 features the Quds proofing rules and lemma identity need
(`diac lex root pos`, the clitics, the inflectional features and `source`).
`models/convert-camel-morph-db.py` builds it from the pinned noprob database,
byte-identically on every run, and it is published as `proofing-bin/`
(12.2 MB) at `cstr/camel-morph-msa-v1.0@d5364e04`.

The analyzer is templated over the text and binary databases, so both paths
coexist behind the same API (`CRISPEMBED_AR_MORPH_MMAP=0` reads the file into
the heap instead of mapping it). ABI 2 adds the batched
`crispembed_ar_morph_analyze_compact` (binary buffer, optional dedup); the
JSON ABI is unchanged.

The profile projection is exact against camel_tools on all 9,571 PUD and
stress words in NONE, NOAN_PROP and ADD_ALL backoff (1,704,695 analyses in
ADD_ALL), through both the JSON and compact ABIs.

Natively the binary database loads in 0.11 s (text: 1.2 s), with 13 MB RSS
after load instead of 233 MB. Through Quds' Dart API, throughput is about
2.5–4× the JSON path. The WASM heap is 16–19 MB instead of 320 MB.
[Receipts](docs/validation/camel-morph-binary-20261119/README.md).

Open:

- hosted CI runs of the new contract test on Windows (`MapViewOfFile`) and
  Linux;
- iOS and Android packaging of the standalone library;
- the full-feature text bundle stays heap-parsed; a binary `full` variant is
  only worth building if a consumer needs gloss or bw;
- camel_tools' disambiguators (MLE/BERT) are not ported; see the context
  disambiguator below instead.

### Morphology — context disambiguator (`feat/arabic-morph-disambig-20261120`)

A bigram HMM over the analyzer's own candidates, trained by EM on raw Arabic
Wikipedia (CC BY-SA 4.0) with no annotated data, ranks analyses in context
(`crispembed_ar_morph_disambiguate`, ABI 3, default-off behind
`CRISPEMBED_AR_MORPH_DISAMBIG`; [format](docs/arabic-morph-disambig-format.md),
trainer `tools/arabic_morph/disambig_train.py`). On UD Arabic-PUD
(evaluation only) top-1 UPOS rises from 47.0% (noprob order) to 77.9%, equal
to the PATB-trained `full` ranking; lemma 90.4% (full 88.2%). Published as
`cstr/camel-morph-msa-disambig@07fd9e65` (`bigram-v1/`, 4.5 MB, CC BY-SA 4.0).
[Receipt](docs/validation/camel-morph-disambig-20261120/README.md).

Open:

- a trigram or richer tag set (case/state) needs sparse EM counts (the dense
  trainer table does not scale past ~5k tags);
- hosted CI of the new contract test on Windows/Linux (this PR).

## Active work in flight — native spaCy, 18 November 2026

| Lane | Owner/branch | Current boundary | Next gate |
| --- | --- | --- | --- |
| German spaCy CPU/F32 | `feat/native-spacy-w7-20261118` in both repositories | W6 acceptance/grammar evidence preserved; bounded Linux package reproduction/install and current Python/Dart operational consumers independently audited complete | Immutable hosted publication/download readback, portable dependencies and other platforms/devices; manual provider stays default off |
| German spaCy ggml engine, precision and NER | `feat/spacy-default-ner-20261118` | ggml+SGEMM engine is the default (`CRISPEMBED_SPACY_GGML=0` keeps scalar); exact on 1,776/1,776 UD German GSD sentences on macOS arm64 and Linux AVX2 (6–7× faster); F16 changes 3/1,776 (reproduced by original spaCy) and stays gated, `CRISPEMBED_SPACY_GGML_UPCAST` gives F16 storage at F32 speed; opt-in NER (`CRISPEMBED_SPACY_NER`, separate `ner.gguf`) matches 1,758/1,758 original entities; [audit](docs/validation/native-spacy-ggml-20261118/README.md) | Rebuild and requalify the W7 package/capsule at this source before it carries the new default; publish `ner.gguf` with readback; Quds entity view; optional senter port only if a sentence-only consumer appears |
| spaCy v2: English, French and more languages | `feat/spacy-en-v2-20261118` | v2 profile (converter, runtime, C-ABI dispatch): en_core_web_sm 2,077/2,077 EWT texts and fr_core_news_sm 416/416 GSD texts exact vs original spaCy incl. entities; [audit](docs/validation/native-spacy-v2-20261118/README.md) | Published: EN/FR bundles with v2 capsules for Linux x86-64/arm64 and macOS arm64 ([receipts](docs/validation/native-spacy-en-fr-distribution-20261118/README.md)); open: Windows v2 capsule (C++ exception across the C ABI on a wrong model hash), iOS SDK rerun, requalify bundles if the post-#247 converter output is to be published; transformer pipelines: fr_dep_news_trf exact (#247/#252), en_core_web_trf (2,077/2,077 EWT texts, 1,905/1,905 entities) and de_dep_news_trf (977/977 GSD texts) exact on macOS arm64 in #253, hosted Linux x86/arm and macOS benches pending; Latin (LatinCy la_core_web_sm 3.9.8, MIT: custom tokenizer plus seven custom components, separate senter, parser hidden 128/maxout 3) and Hebrew (DictaBERT-joint, CC-BY-4.0, non-spaCy heads through the same C ABI) not started (first attempts stopped before any commit); Arabic: see below |


The [W7 continuation](docs/validation/native-spacy-w7-20261118/README.md) now
implements immutable Linux packaging and freezes actual dependency/loading/cleanup
controls. It preserves the native/model bytes and both consumed panels.

The [paired W7 local completion](docs/validation/native-spacy-w7-20261118/completion-20261118/paired-completion.json)
now authenticates 25 package controls, two byte-identical full-input package
builds, immutable installation, 21 current Python controls and its 102-pair
operational run, plus 17 compiled Dart controls and the corrected-source
installed worker's eight operational cases. The retained evidence passes an
independent 1,031-check Python/package audit and a separate Dart coordinate,
source and dependency audit. These are source-bound engineering checks; neither
consumed linguistic panel was rerun.

The [complete remote reconciliation](docs/validation/native-spacy-w7-20261118/completion-20261118/source-refresh.json)
records all 245 CrispEmbed and 191 Quds branches, 217 and 154 fetched PR heads,
and recent PR metadata. Main `be20e497` (worksheet PR #235) is included at
`d18efcaf`, preserving the accepted spaCy archive, implementation and previous
receipts. Quds main is already included; all 342 sealed W6 sources match.
The independent Office PR #154 remains outside this candidate. The updated
[continuation instructions](docs/validation/native-spacy-w7-20261118/CONTINUE.md)
supersede the historical ENOSPC/pending-consumer handoff. Next: immutable hosted
publication and empty-cache consumer readback, then separately declared
portable/dependency and platform/device qualification. Both PRs remain draft
for that broader distribution work.
The [concurrent completion](docs/validation/native-spacy-w7-20261118/resume-20261118/completion.json)
and strict source mapping are preserved alongside this closure: 341 direct
source paths plus the historical lockfile alias, and 22 frozen native files.

The user requires incremental remote checkpoints and local validation without
querying or waiting for Actions. Preserve all unrelated paths/defaults. This
optional standalone NLP lane does not change runtime releases or app pins.
The [W5 source refresh](docs/validation/native-spacy-20261117/resume-w5-source-snapshot.json)
inventories all fetched branch/PR heads and independently audits the retained
acceptance artifacts. The consumed eight-case native acceptance was not rerun;
the accepted native library and model remain unchanged throughout W6.

W6 includes Quds main `6245a695`, including the newer German phrase-completion
and correction-formatting work. The protocol was amended for that baseline
before qualification; the original
[86-case panel](https://github.com/CrispStrobe/quds_office_suite/tree/846fc0371b23bf4a84542db7a3f24eee2d8609dd/docs/validation/native-spacy-w6-20261117)
and thresholds remain unchanged. Candidate `da18e29c` and its `84b4120c` seal
precede the [first qualification result](https://github.com/CrispStrobe/quds_office_suite/blob/3a8bca4f8f8744bbb0fbd6809a700b5768d5ceba/docs/validation/native-spacy-w6-20261117/qualification-first.json).
It adds 17 exact corrections over the updated deterministic baseline. All 22
corrected rechecks have no further finding: 18 preserve a compatible lexical
reading and four conservatively abstain. Eight missed errors remain recorded;
this authored finite panel does not establish general German grammar coverage.

The [current handoff](docs/validation/native-spacy-w6-20261117/README.md) links
73 package, 869 German, 75 editor-proofing, 36 editor-integration, one run-edit,
ten actual-native editor and nine icon-rendering checks, plus three earlier
browser import controls. The manual grammar provider API remains default off;
Studio does not register it automatically. W7 must qualify target packages,
device behavior and release/distribution separately from the bounded Linux
x86-64/AVX2, de-DE, CPU/F32 result.


## Rust DAT RGB buffers and output ownership — 14 November 2026

Bounded fix `fix/rust-dat-buffer-safety-20261114` starts from `a4996aebe`.
The unchanged safe Rust method passes a three-byte slice for an 18-byte image
into the actual native/public process; a test-only length guard reproduces the
entry without performing an out-of-bounds read. It now checks positive signed
RGB dimensions and minimum slice length before FFI, validates native-provided
output dimensions/count before slice creation, and holds a matching-free RAII
owner before the native call, including nonnull error outputs.

One focused actual-Rust control reuses the DAT fixture and real sys declarations.
It covers 48 valid scale/prefix/tile arms, zero-entry invalid/short/overflow cases,
malformed returned geometry, allocation/NULL/nonnull-error ownership, immutable
inputs/owned output copies and unchanged legacy/opt-in blend results. Existing
native/Python controls remain enabled. Output scale is never assumed to be 2x;
Result/tile/default/gate/ABI behavior is retained. No learned-model quality or
native exception qualification follows; aborting Rust allocation failure is not
made recoverable. The focused control and 67 related/CI-selection controls pass,
with all 255 workflow pins intact; independent review reran the Rust and 11
shared DAT/Python controls successfully. No Pix2Struct ownership, dependency, release/default or consumer
pin change belongs here.

## Python DAT RGB buffers and output lifetime — 14 November 2026

Bounded fix `fix/python-dat-buffer-lifetime-20261114` starts from `419a42280`.
An independent baseline probe through the actual DAT process/public wrapper
allocates an output but calls its matching free zero times after a NumPy copy
exception. A guarded short-input probe also passes three RGB values for an
18-value image. The Python method now reuses positive-dimension/signed-RGB/minimum
input validation, checks positive returned dimensions and signed RGB output count
before array views, and frees every returned pointer in `finally`.

The existing DAT fixture now tracks actual output malloc/free and public init/free
wrappers. Eleven controls retain the five native gate/oracle tests and add six
Python controls: variable returned scales, oversized RGB prefixes, dtype/strides,
invalid input before FFI, malformed/error/NULL/allocation-failure results,
view/copy/reshape cleanup, tile forwarding and context free idempotence. Returned
geometry is native-provided, never assumed to be 2x. The blend gate/default/model
graph is unchanged; no additional model-quality or native exception qualification
follows from these model-free binding controls. All 11 and 74 related/CI-selection
controls pass, with all 255 workflow pins intact; independent review reran the
11 focused controls successfully. No ABI, Pix2Struct ownership,
dependency, release/default or consumer pin change belongs here.

## DAT tiled blend coverage candidate — 14 November 2026

Bounded fix `fix/dat-tiled-blend-coverage-20261114` starts from `e0de0885d`.
The actual DAT process, with a nearest-neighbor forward oracle, turns constant-200
96x64 input into a tiled 192x128 image with 1,920 wrong channel values (max absolute
error 200; mean 5.2083). The earliest stitch divergence is 636 zero-weight pixels
and four positive totals below the legacy normalization floor. The single-pass
path preserves the oracle. The [pinned upstream DAT reference](https://github.com/zhengchen1999/DAT/blob/1645c64fad7c94d94abd090bd1319eec1f26f7cc/basicsr/models/dat_model.py)
uses direct forward or context-crop chop stitching, not this native Hann blend.

Per CLAUDE, the corrected path is default-off behind
`CRISPEMBED_DAT_POSITIVE_TILE_BLEND=1`; unset/empty/off words keep legacy output.
It retains positive legacy Hann interior weights, covers true outer endpoints,
uses uniform weights for degenerate output overlaps, recovers float-rounded
interior zeros and normalizes any positive total. The oracle then has zero wrong
channels/max/mean error; zero-weight count is zero, minimum weight 7.4855e-7.
Per-axis overlap preserves every prior positive-step schedule. Widened rounding
and signed padded-RGB bounds reject unsafe geometry before image processing;
legacy tiled configurations with nonpositive steps return an error, avoiding
zero-step division. Single-tile arithmetic/model forward remains unchanged.

Five tiny actual-process/public-wrapper controls cover gate-off byte preservation,
72 constant/gradient oracle arms over scales 1–4, odd/padded/one-axis/tiny inputs,
fixture-only small splits, interior-weight equality, cancellation and geometry
boundaries without giant allocations. All five and 54 CI-selection controls pass,
with 498 documented variables and 255 toolchain pins intact; independent review
reran the five focused controls successfully. No model-specific visual quality, upstream
chop parity, all model-feature arithmetic or native exception behavior is qualified.
TODO before any default promotion: real DAT image/ground-truth A/B with retained
legacy output and visual/numerical evidence. No model graph, ABI, Pix2Struct
ownership, dependency, release/default or consumer pin change belongs here.

## Python InstructIR RGB buffers — 14 November 2026

Bounded fix `fix/python-instructir-buffers-20261114` starts from `553461332`.
Independent guarded baseline probes through the actual public wrapper show a
three-byte RGB input reaching an 18-byte native image call and one native image
remaining live after a NumPy copy exception. InstructIR now reuses the checked
positive-dimension/signed-RGB/minimum-buffer guard and frees returned output in
`finally`. Oversized RGB prefixes, uint8 conversion and logical strides remain.

The existing same-size restoration fixture now includes the actual InstructIR
public wrappers, n_tasks query and tracked model-free lower sink. Seven controls
cover input/error/copy/reshape cleanup, owned outputs, all seven task values and
unchanged forwarding/native error behavior for invalid task IDs. Native lower
errors free the wrapper allocation internally; Python only frees pointers actually
returned to it. This qualifies the binding contract, not model quality, all padded
feature arithmetic or native C++ allocation/exception behavior. All seven and
77 related/CI-selection controls pass, as do all 255 workflow pins; independent
review reran the seven focused controls successfully.
No Pix2Struct ownership, native ABI, model, dependency, release/default or consumer
pin change belongs here.

## Python Restormer/AdaIR RGB buffers — 14 November 2026

Bounded fix `fix/python-restormer-adair-buffers-20261114` starts from `5309789f0`.
Guarded baseline probes show both methods pass short RGB buffers into native
processing and leave one malloc image live after a NumPy copy failure. Both now
check positive C-int dimensions, signed RGB count and minimum array size, and
release returned images in `finally` on native error or view/copy/reshape failure.
Existing dtype conversion, logical strides, oversized RGB prefixes and same-size
output remain; other restoration methods retain their exact-size input policy.
Restormer documentation now describes native automatic tile defaults (128/16),
while zero/negative/explicit values continue to be forwarded unchanged.

Six focused controls use actual public wrappers and tracked model-free lower
sinks. They distinguish AdaIR's internal lower-error cleanup from Restormer's
returned error allocation, check defensive nonnull error pointers, verify owned
output copies and preserve the existing 13 restoration controls. This qualifies
binding input and matching-free behavior, not inference quality or all native
tile/padded-geometry arithmetic and exception paths. All six and 77 related/CI-
selection controls pass, as do all 255 workflow pins; independent review reran
the six new and 13 existing restoration controls successfully.
No Pix2Struct ownership, native ABI, model, dependency, release/default or consumer
pin change belongs here.

## Rust vision OCR raw buffers — 14 November 2026

Bounded fix `fix/rust-vision-raw-buffers-20261114` starts from `fdb681547`.
The safe Granite Vision/LightOnOCR recognition methods passed arbitrary slice
pointers into native image loops. Guarded baseline probes confirm both pass a
three-byte slice for an 18-byte image. A shared checked-count helper now rejects
nonpositive dimensions, unsupported channels, signed index overflow and short
slices before FFI. Native grayscale/RGB/RGBA and all oversized prefixes remain
supported; only LightOn applies the additional grayscale-to-RGB count bound.

The focused actual-Rust control reuses the Python lane's tiny public-C wrapper
fixture with guarded lower sinks and the real sys declarations. It covers
invalid/short/overflow no-FFI cases, pure scalar count boundaries without giant
allocations, exact/excess prefixes, channel bytes, source immutability, prompts
and unchanged borrowed text copying/UTF-8/NULL/empty results. This qualifies binding
input and ABI behavior, not inference quality or all native resize intermediates.
The focused control and 61 related/CI-selection controls pass, with all 255
workflow pins intact. Independent review reran the Rust and five Python controls
successfully.
No Pix2Struct ownership, native ABI, model, dependency, release/default or consumer
pin change belongs here.

## Python vision OCR raw buffers — 14 November 2026

Bounded fix `fix/python-vision-raw-buffers-20261114` starts from `8a6a4639e`.
Granite Vision and LightOnOCR copied the supplied byte length while their native
backends index the declared image size. Guarded baseline calls pass three bytes
for an 18-byte image. Both raw methods now validate positive C-int dimensions,
channels 1/3/4, the native signed index bound and minimum buffer byte size before
copying the required prefix. LightOn additionally checks its RGB intermediate
size for grayscale input; Granite retains its grayscale sample-only bound.
Oversized data and bytes-like typed/strided views preserve logical byte order.

Five focused controls reuse the existing binding/test helpers and a tiny public-C
wrapper fixture with model-free lower sinks. They cover supported channels,
exact/excess prefixes, typed/positive/negative-stride views, invalid/short/overflow
rejection before native calls, Granite prompt forwarding and unchanged borrowed
Unicode/null/empty/strict UTF-8 behavior. This qualifies binding input/ABI behavior,
not inference quality or every native preprocessing arithmetic intermediate.
All five and 64 related/CI-selection controls pass, as do all 255 workflow pins;
independent review reran the five focused controls successfully.
No Pix2Struct ownership, native ABI, model, dependency, release/default or consumer
pin change belongs here.

## Morphology scratch allocation failures — 14 November 2026

Bounded fix `fix/morph-scratch-allocation-failure-20261114` starts from `fd1873731`.
The three large-horizontal-kernel scratch vectors can throw after raw morphology
masks are allocated. Guarded baseline probes show escaped `std::bad_alloc` and
two/three leaked masks through dilation/erosion/opening/closing. Dilation now
releases its two masks and returns NULL on that exception, allowing existing
caller cleanup and table no-grid status handling to run.

The existing tiny actual-morphology fixture injects each scratch vector allocator
boundary: 18 direct-operation and six table grid/HTML failure arms, plus prior
calloc failures, unchanged source bytes, small-kernel success and geometry checks.
This only translates scratch `std::bad_alloc`; it does not contain every C++
exception or qualify other table vector allocations. Compile-only controls cover
normal and `-fno-exceptions` syntax. All 11 focused and 65 related/CI-selection
controls pass, with all 255 workflow pins intact; independent source/test review
found no blocking issues. Exception-disabled builds retain their prior
vector OOM behavior, and browser/runtime OOM recovery is not qualified.
No ABI, Pix2Struct ownership, model, dependency, release/default or consumer pin
change belongs here.

## Blank table images — 14 November 2026

Bounded fix `fix/native-table-parser-blank-input-20261114` starts from `30583195e`.
The actual detector creates a 2x2 grid/HTML from a white page because whole-image
projection valleys become cell boundaries; uniform dark pages similarly produce
an invented 1x1 table. It now rejects exactly uniform grayscale images before
thresholding and empty packed foreground before morphology. Nonuniform content
keeps the existing threshold/geometry rules; this is not a general table-quality gate.

The existing tiny morphology fixture now uses the actual scalar Otsu body too.
Seven focused controls cover uniform dark/light levels and tiny/normal axes,
nonuniform empty foreground, faint single components and 225/250-level ruled/borderless content,
actual calloc failures and scoped mask cleanup. Existing nonuniform all-foreground
heuristics are retained. All seven and 65 related/CI-selection controls pass;
independent review reran the seven controls successfully. All 255 workflow
toolchain pins pass.
No ABI, Pix2Struct ownership,
model, dependency, release/default or consumer pin changes belong here.

## Table morphology allocation failures — 14 November 2026

Bounded fix `fix/native-table-parser-morph-allocation-20261114` starts from `f233b3be5`.
Horizontal/vertical erosion can return NULL on scratch allocation failure, but
the table detector passed those results directly into projections. Guarded
baseline replays reproduce both NULL projection paths. The detector now stops
on either failure and owns all returned masks with the matching morphology free;
line masks are still released before borderless dilation.

Three focused controls reuse the existing tiny fixture with the actual detector,
projections, morphology source and HTML entry. Each actual calloc position is
faulted across ruled/borderless grid and HTML calls: currently 40 failure arms
cover nine/eleven positions, with no NULL projection or live allocation left.
Valid 2x2/4x4 outputs and the pre-dilation mask lifetime are preserved. A caught
projection exception also releases masks already returned to table code; this
does not qualify exception safety inside morphology's own C++ allocations.
All three focused and 65 related/CI-selection controls pass; independent review
reran the focused controls successfully, and all 255 workflow toolchain pins pass.
No models, dependencies, ABI, Pix2Struct ownership, release/default or consumer
pin change belongs here.

## Native table parser metadata guards — 13 November 2026

Bounded fix `fix/native-table-parser-metadata-20261113` starts from `3f4c911d6`.
A guarded baseline replay shows NULL grid input and overflowing HTML dimensions
reaching the detector. Both native entrypoints now reject NULL pixels, nonpositive
axes, signed area/word-padding overflow and unsafe vertical-window indexing before
processing. Grid failures clear each supplied count and retain the existing
0-success/-1-failure contract. Projection centers use algebraically equivalent
subtraction-based midpoints to avoid overflowing index sums.

Four focused controls reuse the tiny table fixture with actual HTML entry,
escape/trim, grid-status and midpoint code, plus guarded detector/OCR sinks.
They check internal/public rejection without detector calls, optional/failed
counts, valid escaped HTML/grid results and exact scalar limits near INT_MAX
without large allocations. All four and 111 related/CI-selection controls pass;
independent source/test review found no blocking issues. The raw-pointer API still
requires callers to supply the full image buffer; it cannot validate backing length. No models, dependencies,
ABI, Pix2Struct ownership, release/default or consumer pin change belongs here.

## Rust table parser input and status contract — 13 November 2026

Bounded fix `fix/rust-table-parser-buffer-safety-20261113` starts from `bed5ed994`.
Both safe Rust table APIs forwarded short grayscale slices to native grid reads.
They now share the existing grayscale preflight plus checked native `width+31`
word padding before FFI, retaining all valid extra-byte prefixes. HTML cleanup
has a matching RAII owner before the unchanged lossy UTF-8 copy. The public C
header now correctly describes grid status as 0 success/-1 no grid; implementation,
ABI and Rust return handling are unchanged.

The focused actual-class test reuses the Python table fixture, including actual
public wrappers, matching free and the internal grid status implementation with
a guarded detector. It checks input/overflow rejection with no calls, prefix
bytes, Unicode/empty/null/lossy output ownership, constructor/context lifetime and
native/Rust grid success/failure. The matrix and 110 related/CI-selection controls
pass; independent review and focused reruns found no blocking issues. No large
boundary allocations, models, new dependencies, Pix2Struct ownership,
release/default or consumer pin change belong
here.

## Python table parser inputs and HTML cleanup — 13 November 2026

Bounded fix `fix/python-table-parser-buffer-safety-20261113` starts from `bba18cc30`.
A short grayscale buffer reached native parsing; strict UTF-8 decoding failures
retained the allocated HTML, and repeated destructor calls freed the same context
twice. The binding now validates positive dimensions, signed area and native
`width+31` padding bounds before conversion/FFI, rejects short inputs and preserves
oversized prefixes and logical uint8/stride behavior. HTML release runs in a
`finally` block, context destruction is idempotent, and NUL model paths reject
before loading while optional/Path model inputs retain their intended behavior.

Six focused controls compile the existing public wrappers and actual matching
string-free implementation against a guarded tiny parser sink. They cover actual
pixel prefixes, Unicode/null/empty HTML, malformed UTF-8 and output-copy exceptions,
no-call invalid metadata and constructor/destructor behavior. All six and 104
related/CI-selection controls pass; independent review and focused rerun found no
blocking issues. No dependencies, model build/inference, native algorithms/ABI,
Pix2Struct ownership, release/default
or consumer pin change belongs to this fix.

## Python scan cleanup images and error cleanup — 13 November 2026

Bounded fix `fix/python-scan-cleanup-input-output-20261113` starts from `e1ced558c`.
All three Python image methods forwarded two-channel arrays to native code that
reads three values for non-grayscale pixels; a guarded replay reproduces those
calls. A failed NumPy output copy also left the native image allocated. The class
now shares one grayscale/RGB/RGBA loader with signed byte-count checks before
copy/FFI, preserves uint8 and logical-stride behavior, accepts Path inputs and
rejects NUL model paths before library initialization. Native images are released
on errors or malformed geometry as well as copy failures; valid output growth is
preserved.

Seven focused Python controls reuse the prior tiny native fixture and check
actual pointer bytes, channels, metadata, params, optional Pillow file loading,
no-call invalid paths and output ownership. All seven and 97 related/CI-selection
controls pass; independent review and focused rerun found no blocking issues.
The existing Rust fixture only gains a reusable builder. Native algorithms, ABI
and Pix2Struct ownership are unchanged;
no model build, dependencies, release/default or consumer pin change belongs here.

## Rust scan cleanup buffer and error handling — 13 November 2026

Bounded fix `fix/rust-scan-cleanup-buffer-safety-20261113` starts from `f3de37557`.
All four Rust image methods forwarded unsupported two-channel data to native code;
the native grayscale conversion reads three values for non-grayscale input.
Short slices and signed byte-count overflow were also unchecked. The class now
validates positive dimensions, channels 1/3/4, signed input/RGB counts and minimum
buffer lengths before FFI, retaining valid extra-byte prefixes. NUL-containing
model paths return `Err` instead of panicking before initialization.

Image output has matching RAII cleanup even on reported failure or malformed
geometry. Checked returned RGB dimensions reject invalid sizes before reading,
while valid growth after deskew remains allowed. A focused actual-class/public-C
wrapper test covers real parameter conversion/layout, supported channels and
prefixes, invalid input with no native calls, constructor errors, copied outputs,
error pointers, malformed geometry and enlarged output. The matrix and 78
related/CI-selection controls pass; independent source/test review and focused
rerun found no blocking issues. Native algorithms and parameter semantics are
unchanged; this interface work is not a complete internal
arithmetic audit. No model build/inference, native ABI, release/default, consumer
pin or Pix2Struct ownership change belongs to this fix.

## Rust Pix2Struct RGB and explicit RGBA inputs — 13 November 2026

Bounded fix `fix/rust-pix2struct-rgba-input-20261113` starts from `a16d1cfbc`.
The Rust generator advertised RGBA but passed its bytes to an RGB-only native
API: a two-pixel fixture sent alpha as the second pixel's red channel. Existing
`generate` now documents RGB and validates positive dimensions, signed RGB index
bounds and sufficient bytes before FFI; every valid RGB-prefix case remains,
including buffers whose size could also describe RGBA. The explicit new
`generate_rgba` drops alpha without compositing, then delegates with a live local
RGB buffer. Both methods ignore trailing bytes according to their named format.

A focused actual-method/public-C-wrapper test checks distinct native pixel bytes,
ambiguous and oversized RGB prefixes, explicit RGBA/extras, one-pixel inputs,
invalid/overflow/short inputs with no FFI, token forwarding and native failure.
The matrix and 77 related/CI-selection controls pass; independent source/test
review found no blocking issues. No model build or inference, native ABI/ownership,
release/default or consumer
pin change belongs to this input fix; the separate owned-output design remains
outside it.

## Python Pix2Struct RGB input safety — 13 November 2026

Bounded fix `fix/python-pix2struct-rgb-safety-20261113` starts from `4f610a0b4`.
`generate_raw` forwarded a two-byte buffer for a three-byte RGB pixel and used
buffer element count instead of byte count: a nine-element uint16 view copied
only nine of its eighteen bytes. The binding now checks positive C-int dimensions,
signed RGB index bounds and sufficient byte count before native access. Valid
oversized-buffer prefix behavior is preserved, and noncontiguous views are copied
in logical order. Five typed-native controls cover these cases plus unchanged
Unicode/null/empty results and token-limit forwarding. All five pass; 36 related
native-interface/binding and 54 CI-selection controls also pass. Independent
review and focused rerun found no blocking issues. Native code, output signatures,
legacy output handling, release/default and consumer pins are unchanged.

Separate follow-up: Pix2Struct's public malloc-owned output description disagrees
with its actual shared static string and no-op free. A safe ownership redesign
needs separately named owned generate/free APIs and compatibility tests; changing
the legacy free in place would endanger older Python bindings. That redesign and
per-context/thread result lifetime remain outside this bounded input fix.

## Rust grayscale buffer validation — 13 November 2026

Bounded fix `fix/rust-grayscale-buffer-safety-20261113` starts from `6d45a6725`.
The safe Rust dewarp/TPS/skew/CC APIs passed undersized slices to native image
routines and multiplied signed dimensions without validation. A guarded baseline
fixture confirms all four call native code with five bytes for a six-pixel image.
The shared preflight now rejects nonpositive dimensions, signed pixel-count
overflow and short buffers before allocations or FFI. Existing return types and
valid oversized-buffer prefix behavior remain. Dewarp validates returned geometry
against allocated capacity and truncates a valid smaller result consistently.

The focused test compiles the actual Rust helper/methods and raw declarations
against production C wrappers with guarded lower routines. It checks zero native
calls for invalid inputs, exact/prefix valid inputs, native failure behavior,
malformed output dimensions and smaller outputs. The full matrix, eight CC,
nine renderer and 54 CI-selection controls pass. Independent source/test review
found no blocking issues. No model build or inference, new native ABI, release,
default or consumer pin change belongs to this fix.

## One-shot OCR renderer allocator ownership — 13 November 2026

Bounded fix `fix/ocr-render-result-ownership-20261113` starts from `19dd173c7`.
Python's successful render attempted to load Linux libc even on other platforms;
a controlled missing-libc replay reproduces the exception and unreleased native
output. Dart/Rust/CLI/server also freed the library's output through caller-side
allocators. The new `crispembed_ocr_render_free` keeps that allocation with its
owner. All native consumers use it; dynamic bindings fail before rendering on
older libraries without the export. Python no longer requires unrelated pipeline
symbols, and output copies/decode failures run matching cleanup.

Nine focused controls pass with exact production C wrappers/public headers,
a deterministic renderer-backend stub and actual Python/Rust methods. They cover
Unicode three-region packing, format dispatch, empty output/input, renderer and
allocation failures, decode/copy errors and old-runtime behavior. These test the
interface and allocation lifecycle, not backend rendering quality. Direct Dart
3.9.4 Linux x64 execution passes all 14 equivalent cases, including supplementary
Unicode, the complete 48-byte record layout and invalid-UTF8 exception cleanup.
Existing eight CC, five preprocessing, 13 restoration and 12 ABI/OCR controls pass;
independent source/test review found no blocking issues. No model build/inference,
release, default or consumer pin change belongs to this fix.

## CC result allocator ownership — 13 November 2026

Bounded fix `fix/python-cc-result-ownership-20261113` starts from `fb2177558`.
CC result arrays were allocated in the native library, then freed through
Python's hard-coded Linux libc, Dart's allocator or Rust's libc. The new public
`crispembed_cc_detect_free` keeps deallocation with the allocating library;
Python, Dart, Rust, CLI and server callers use it. Dynamic bindings resolve it
only when CC detection is invoked and fail before detection on older libraries,
leaving unrelated preprocessing usable. Dart also reads the complete native
result struct instead of its incorrect manual stride. Native result allocation
failure now releases intermediate regions and leaves the output count zero.

Focused tests compile the exact production C wrappers against public headers,
substitute the lower detector/allocator, and exercise actual Python and Rust
methods with three regions, empty/error/allocation failure and matching cleanup.
All eight ownership controls pass, including the actual Rust method linked to
the same C fixture. Direct Dart 3.9.4 Linux x64 execution passes nine cases:
three exact regions with 48-byte stride, matching deallocation/owned output,
empty/failure modes, input copy exception and older-runtime rejection. An initial
fixture-extraction compile error was corrected without changing production code.
Five preprocessing, 13 restoration, 12 ABI/OCR binding and 54 CI-selection controls
also pass; independent review found no blocking issues. No model build or
inference, release, default, model or consumer pin change belongs to this fix.

## Python grayscale preprocessing buffers — 13 November 2026

Bounded product lane `fix/python-preproc-input-20261113` starts from
`45fa452ec`. All seven grayscale `CrispPreprocess` methods passed NumPy data
pointers directly to contiguous `uint8_t*` native APIs, ignoring strides and
dtype. Two ordinary strided/transposed views reproduce 14 wrong-pixel subcases.
The repair normalizes logical pixels to contiguous uint8, validates positive
C-int dimensions and exact grayscale element counts before native calls, and
bounds dewarp's reported output geometry by its caller-owned `w*h` allocation.
Failure fallbacks return owned normalized images. Five focused controls cover
all seven methods, negative strides, conversion, unchanged caller storage,
invalid buffers and bounded output geometry. All five pass, as do 13 restoration,
eight existing OCR binding and 54 CI-selection controls. Independent review and
a focused rerun pass; the existing model-free controls workflow includes the new
test. Native pointer/capacity semantics were checked in `src/crispembed.h` and
`src/dewarp.cpp`; no local native build or model inference was needed.
This is a Python interface fix; no native algorithm, image-quality, release or
default change. The existing
Linux-specific CC result deallocator is a separate issue outside this lane.

## Python SAFMN and TBSRN restoration dispatch — 13 November 2026

Bounded lane `fix/restoration-input-validation-20261113` starts from
`c380f7a77b86b050e1dcc1f23eeaba489e5d6e69`. SAFMN signature setup accessed
TBSRN symbols, processing passed a SAFMN context into TBSRN before SAFMN,
and destruction freed the same context through both engines. Two isolated,
typed-ctypes SAFMN controls reproduce the initial setup failures; the TBSRN
valid-path control passes before the repair.

The fix confines SAFMN setup, processing and deallocation to its own C ABI.
Both wrappers validate positive C-int dimensions and exact RGB element counts,
reject invalid returned dimensions before reading native storage, return owned
copies and free native images after copy failures or non-null error outputs.
TBSRN retains its distinct seven-argument ABI and reported fixed text-line
output dimensions; SAFMN retains its nine-argument ABI and scale query.
The SAFMN docstring now describes its actual environment-controlled tiling.

All 13 model-free restoration controls pass, including the prior SwinIR/SCUNet
controls and engine-isolated SAFMN/TBSRN callbacks. Eight existing OCR binding
controls and all 54 CI-selection controls also pass, and an independent source
review/focused rerun found no blocking issues. The existing controls workflow
already executes this test file. Hosted execution and real model inference remain separate; no native implementation, image-quality claim,
release, default or consumer pin change belongs to this Python dispatch repair.

## Python SwinIR and SCUNet restoration wrappers — 13 November 2026

Bounded product lane `fix/python-restoration-wrappers-20261113` starts from
`6ef1ac806`. `CrispSwinirSr(model_path)` failed immediately because its exported
class was empty. `CrispScunet.process` called the SwinIR function with undefined
tiling arguments instead of its own five-argument C ABI; displaced SwinIR methods
and unreachable SCUNet code had been combined in the SCUNet class.

The repair restores each existing native API to its matching Python class,
including SwinIR scale/tiling and output dimensions, same-size SCUNet RGB output,
correct load diagnostics and matching context/image deallocation. Both wrappers
reject nonpositive/out-of-C-int dimensions and incorrect RGB element counts
before native reads. Returned arrays own copies and native images are freed even
on copy errors, malformed SwinIR dimensions or reported native failure.

The initial seven focused controls reproduced one failure and eleven subcase
errors. All ten final `tests/test_restoration_bindings.py` controls pass using
typed ctypes callbacks that expose only the selected engine's symbols, check
actual argument arity and invalidate freed storage. Eight existing OCR binding
controls and all 54 CI-selection controls also pass. An independent source review
and focused test rerun found no blocking issues. The existing model-free controls
workflow now runs these tests when the binding or test changes; its concurrency
is unchanged. The fix is integrated; hosted execution remains pending. No model
inference, image-quality claim, native ABI/default, release or consumer pin change
belongs to this Python dispatch repair.

## Authored full-Q6 versus Q4 quality screen — 13 November 2026

The [completed six-arm Kaggle screen](docs/lighton4b-authored-q6-q4-quality.md)
at `90914b674` reuses the exact observed runtime and retained Q4/Q6 models.
Both profiles produce identical 182/296/199 token lists/text and all EOS on the
three new authored 512×512 pages; the invoice has 16/16 cells exact. No Q6 quality
gain is observed. Frozen v1 content edits remain 12/4 for prose, 0/0 invoice and
56/15 accented dispatch; independent decoded/image review attributes the
prose/dispatch residuals to added Markdown presentation markers, not wrong
transcribed text. The post-hoc formatting diagnostic does not replace the
unchanged primary scores or create a new acceptance gate. All 1,354 vocabulary
rows pass actual finite/greedy checks. Earlier saved vision/input stages match;
first saved decoder-layer 0 differences have RMS 0.003982–0.004267 and max absolute
0.201206–0.224107. The initial unsupported-size setup failure remains retained.

Next separately bounded quality work requires representative licensed scans;
source/operator parity and public-consumer/platform coverage remain independent.
Do not repeat these completed forwards for report checks or infer qualification,
speed, default, alias, release or app-pin promotion from this clean-print tie.

## CI selection invariant repair — 13 November 2026

Bounded test-only lane `fix/ci-selection-pr232-20261113` starts from merged
PR232 source `d317fc3b1b89b46d6325d3d888fc126cc5f8229d`.
The [Build static guards](https://github.com/CrispStrobe/CrispEmbed/actions/runs/43389616193/job/131766140662)
and [OCR WASM selector](https://github.com/CrispStrobe/CrispEmbed/actions/runs/43389616189/job/131766140512)
fail the same obsolete concurrency invariant in all five ordinary workflows.
Commit `0905f3b38` added final Markdown path exclusions; `4914f2df1` subsequently
changed workflow grouping to workflow/ref and cancellation to non-tag push/PR
runs, while the test still required the previous per-run main/manual grouping.
This deterministic failure is unrelated to the registry pagination change.

The repaired invariant checks the existing exact group and cancellation
condition, all ten event/ref combinations per workflow, ordered Markdown
exclusions including re-included contract paths, and mixed docs/code admission.
All five failures reproduce before the repair; all 54 selection/routing/filter/
aggregate tests pass afterward. Workflow files and concurrency remain unchanged.
Hosted validation of the corrected test commit remains pending; retrying the
old source cannot fix this failure. No build/model batch, runtime release,
default, registry pin or consumer version changes belong to this lane.


## Registry tree pagination — 13 November 2026

Bounded tooling lane `fix/model-hash-pagination-20261113` starts from
`ebbe3ee70`. The original `tools/fetch_model_hashes.py` reads only one tree
page: a two-page offline fixture reproduces the missing second-file hash and
size. The corrected reader follows the Hub's `Link` continuation convention,
retries each page independently and returns a tree only after all pages succeed.
Continuation links must retain the same HTTPS Hub endpoint after resolving legitimate repository redirects; malformed links,
duplicate next relations, cycles, invalid JSON/pages and permanent continuation
failures abort rather than produce a partial header. Authenticated redirects
also require the HTTPS Hub origin before constructing the next request.

All eleven focused `tests/test_registry_pin_contract.py` controls pass, including
existing complete registry/pin identity checks and canonical repository redirects. The existing OCR regression
Tier 0 job already runs this file; hosted PR execution and a live scheduled
registry scan remain pending. No live tree scan, pin regeneration, model
transfer, runtime/release/default or workflow change belongs to this lane.
The pagination contract follows the [upstream Hub reader](https://github.com/huggingface/huggingface_hub/blob/main/src/huggingface_hub/utils/_pagination.py).

## Existing desktop candidate consumers — 13 November 2026

The [first packaged-consumer run](https://github.com/CrispStrobe/CrispEmbed/actions/runs/43309558037)
passed both Linux targets and macOS. Windows stopped before artifact download or
compilation because the controller's worktree byte hash differed from its Git
blob. A focused Git fixture reproduces this with `core.autocrlf=true`: the
checkout is clean but Python source becomes CRLF. The Windows job now configures
`core.autocrlf=false` and `core.eol=lf` before all three source checkouts. Raw-byte
identity and complete-tree cleanliness checks remain strict. The regression
restores exact source bytes while preserving explicitly byte-pinned CRLF fixture
data. The subsequent Windows-only retry below exercises this correction.

The [Windows-only retry](https://github.com/CrispStrobe/CrispEmbed/actions/runs/43311042289)
passed that controller check and cryptographic archive validation, then stopped
at the header/source raw-byte comparison. Inspection of the original producer
archive proves its header is the entire Git LF-to-CRLF transformation: committed
header 110852 bytes/1813 LF/no CR; package 112665 bytes/1813 CRLF/no bare LF or CR.
The raw archive and header-member SHA-256 values match the producer manifest.
The consumer now permits only this whole-file transform for the Windows header,
after rechecking the raw manifest/member hashes and exact committed source bytes.
It records both raw header hashes and the transformation without modifying the
header, archive, manifest or hashes. Mixed endings, lone CR, other byte changes
and non-Windows mismatches remain failures. A hosted retry remains pending;
the already passed Linux/macOS targets do not need repetition for this change.

The [next Windows-only consumer](https://github.com/CrispStrobe/CrispEmbed/actions/runs/43313165931)
passes archive/source/header validation and all four actual native C controls.
Rust then exits 101 while linking libc's build script: the tool selected from
Git's shell PATH is the Unix `link.exe`, which rejects MSVC arguments. No Rust
semantic control or application qualification ran. The Windows consumer now
selects `link.exe` adjacent to the configured MSVC `cl.exe` and passes its exact
path through `CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER`. Its hash and selection
rule are retained without host paths. Decoy-PATH and missing-tool regressions
pass; a hosted Windows retry remains pending. Source/archive checks and the
already passed Linux/macOS targets are unaffected.

The manual-only `desktop-ocr-candidate-consumer.yml` adopts the existing
[desktop producer 43302121233](https://github.com/CrispStrobe/CrispEmbed/actions/runs/43302121233),
workflow/tooling `841179b848f8d3aa15e44dd2d5aea65070c82f71` and runtime
`2d2ab3275022e095f4a8f580e276bb2e3aa3f59c`. It selects one desktop target
(Linux x86_64 by default) or all four; it does not dispatch producers, rebuild
native libraries, publish, or run mobile/WASM/model batches. The existing PR228
validator runs from the exact producer-tooling checkout against a separate exact
runtime checkout. The controller revision is separately retained; only the
validator child receives the producer-tooling checkout's `GITHUB_SHA` identity.
Both complete source trees are revalidated after the controls.

The bounded controls link the real packaged C library and compile the actual
source-pinned Rust wrapper using external outputs and a locked dependency set.
They exercise missing-model native failure, failed-plus-legacy-empty rejection,
non-NULL legacy empty compatibility, and native NULL-request to empty recovery.
Rust prebuilt link metadata must name the verified package. No native function
is mocked. These sources have not been compiled/executed in this preparation;
hosted execution is pending. A recognized blank page, decoded OCR, GPU execution,
and the full CrispSorter application/error/export boundary remain unexecuted.
The legacy empty control is not evidence of positive blank-page recognition.

The new workflow needs normal default-branch registration before manual dispatch.
The ten focused source-only controls pass; their files remain under
`tools/ci-heavy` so this preparation does not request the ordinary build matrix.

## Next immutable release version synchronization — preparation only

After qualification, select the next unused version and update `VERSION`, then
run `python scripts/sync-version.py` on the final release source. It updates
`crispembed/Cargo.toml` (package and crispembed-sys dependency),
`crispembed-sys/Cargo.toml`, `python/pyproject.toml`,
`python/crispembed/__init__.py` and `flutter/crispembed/pubspec.yaml`. The optional JavaScript manifest is absent.
The two workspace package versions in `Cargo.lock` also need synchronization,
preserving the locked libc version/checksum. CMake reads `VERSION` directly;
Gradle and both podspecs derive their versions from the Flutter pubspec.
`CRISPEMBED_SOVERSION` stays 0 for this additive diagnostic change.

Manual version metadata currently outside the sync script includes
`CRISPEMBED_VERSION_STR` in `.github/workflows/ocr-render.yml`,
`.github/workflows/ocr-stream-writer.yml` and
`tests/windows_utf8_paths/CMakeLists.txt`. The Python `__version__` export in
`python/crispembed/__init__.py` now matches `VERSION`; `sync-version.py` updates
it and `bump-version.sh` includes it in the release commit. Three model-free
regressions cover the current export, future synchronization/idempotence and
the actual bump commit in a disposable repository. Add the new Flutter changelog
heading and versioned release notes with
the actual qualification limits. Keep frozen historical receipts and pinned
consumer fixtures unchanged.

Do not run `scripts/bump-version.sh` during preparation: it also commits and
creates an annotated tag. No version or release tag is changed here. Existing
v0.17.19 assets stay immutable. Current candidate binaries embed the old version
and source identity; they cannot be relabeled as a new release. Once gates close,
seal the final version-synchronized source and produce only its required release
matrix once, with fresh hashes and consumer readbacks before any app lock repin.

## Desktop candidate archive preparation — 12 November 2026

The release workflow has an explicit default-off `desktop_only` dispatch option
to avoid duplicating independent mobile build qualification. With `cpu_only=true`
it produces the four Linux x86_64/arm64, macOS arm64 Metal and Windows x86_64
archives; `cpu_only=false` additionally attempts the existing Linux/Windows
CUDA and Windows Vulkan variants. A scoped manifest hashes the actual archives
and members, requires all four desktop archives, records optional GPU coverage,
and rejects mobile archives. Every release upload is disabled for this dispatch
mode, including dispatch on a tag ref. Default dispatch and tag-push behavior,
full manifest coverage and concurrency configuration remain unchanged.

Desktop-only dispatch additionally requires a full `runtime_source_commit`.
Every desktop producer checks out and verifies that exact commit and its ggml
gitlink, allowing reuse of the mobile candidate source
`2d2ab3275022e095f4a8f580e276bb2e3aa3f59c` without rebuilding mobile assets.
The manifest generator remains on the workflow revision: `source_commit` names
the actual runtime checkout, while `workflow_source_commit` names the workflow
and manifest tooling checkout. Ordinary release modes ignore this input.

Fresh archive validation supports these two identities only through explicit
`tools/ci-heavy/successor_assets.py --desktop-candidate` together with the
reviewed `--runtime-source-commit` and a separate `--runtime-source-root` checkout.
Both runtime and workflow checkouts must have their exact expected HEAD and
complete clean Git trees, including initialized, exact, recursively clean
submodules, untracked files and ignored files. There is no desktop source path
allowlist: vendored sources and future build inputs are covered automatically.
The consumer reads its public header, Python bindings and C test source from the
exact runtime checkout, then revalidates both complete trees before execution.
The release recipe, manifest generator and validator remain in the separate
exact workflow checkout. The expected runtime
pin, run identity, generator hash, full four-archive desktop inventory and
selected archive/member hashes are checked before extraction. The consumer
receipt retains both sources. Full native/WASM validation keeps its original
single-source contract and rejects desktop manifests without this opt-in.

The historical successor orchestration workflows still require their original
full native/WASM producer identities and are not desktop-candidate workflows.
For a separately authorized hosted desktop consumer, first invoke the validator
with `--run`, `--kind native`, a desktop `--artifact`, a fresh `--output`,
`--desktop-candidate`, `--runtime-source-commit` and `--runtime-source-root`, then
invoke its existing `--desktop` control against that output with the same
`--runtime-source-root`. Initialize both checkouts recursively, keep output
outside both trees, and set `PYTHONDONTWRITEBYTECODE=1` to preserve fresh sources.
These controls have not been executed
against new producer assets; artifact validation is not OCR/app qualification.

This is artifact preparation, not runtime, backend or consumer qualification.
No build or publication has been launched and no version/application pin changes.
After review, retain the run's exact source/ggml identity, archive hashes and
packaged load/dependency checks before any consumer adoption. Independent GPU
execution and app error/blank/fallback/recovery controls remain acceptance gates.

## Combined OCR candidate qualification — 12 November 2026

Reviewed native integration `9d2c876d0bf694c95174cb9e87950c3362399ed6` now has
bounded Linux consumer evidence and is based on
public main `97592ff9943f0ac98f0831195cdcb864de322bcc`. It combines the gated
DBNet gutter fix, OCR failure/unknown-state propagation, complete Python/Dart
result ABI mirrors, the real production binding native-memory harness, and
reported HTTP failure propagation. Both independent evidence sets below remain
source-specific; their earlier results do not automatically qualify this tree.
Versions, release/app pins and the default-off native gutter gate are unchanged.

One authorized bounded private CPU job was submitted for this exact tree
`ed50688fa27e7289de0a4a70b5afbf6af619544e`. Sealed patch SHA-256 is
`aebecf8e98b3ebd0b7b6b62e489c6a334eec03ef3879ec7cb3f5116f2cca30a9`;
executor source SHA-256 is
`ad8a72aaf75e09d5d5eab2aadf581067bfc336b042f6fa337a8aae96b9ec1a1c`.
Source/privacy readback passed. Admission requires 8 GiB available RAM and
12 GiB scratch, compilation uses two jobs with a 2700-second shared-build bound,
and the entire run is limited to 4500 seconds. The job includes linked native
controls, actual complete production Python/Dart native-memory read/render
controls with a pinned/hash-checked Dart SDK, a compiled production server and
live reported-failure/legacy-blank HTTP checks, and six Tesseract fixture calls
(gate off/on; same retained two-column, single-column and blank inputs). Immutable
baseline observations/hashes are reused rather than rerunning a broader panel.
Candidate binaries remain remotely retained; only reports/needed images are
retrieved. That run stopped at an [HTTP fixture startup failure](tests/results/dbnet-line-gutters/2026-11-12/combined-http-fixture-initial.json),
not a native quality result: source/tree/ggml checks, the shared build, header ABI,
nine wrapper declaration/status controls, 107 orchestrator controls, layout/review
controls and production server compilation passed. The fixture omitted
`--ocr-pipeline`, so the first request returned the server's existing 503 unloaded
response before reaching the intended 500 lazy-load error. Production binding
native-memory execution and six model calls were not reached.

Reviewed test-only correction `3767483fc` supplies that missing startup flag.
No compiled runtime source changed: subsequent differences are documentation and
the HTTP fixture. A corrected bounded continuation can verify and reuse the
remotely retained native bundle (source `9d2c876d0`, library SHA-256
`335a9ceee44494dca7747f76b83da5a3e27db3f0b07ccbed10a498dce71acec8`,
bundle SHA-256 `c7563984bf590b4fa6746b330aff7986f36fbc511a6733b1d001f21b439e118c`)
without recompiling the engines. Recompile the small server translation unit,
then execute corrected live HTTP, production Python/Dart memory controls and all
six previously unreached model arms. Preserve both runtime and harness source
identities. No publication or Android dispatch follows from this partial run.

The first reuse continuation passed source/tree/ggml and all ten unchanged-code
object checks, then stopped at [retained-input admission](tests/results/dbnet-line-gutters/2026-11-12/combined-retained-input-initial.json).
The service readback contained zero kernel inputs despite one requested input;
the failed build session's committed-output list was empty, while its separate
latest-session output list contained 25 files including the bundle. A bounded
range read confirmed the gzip header and exact 6,424,694-byte object size without
downloading the runtime locally. No corrected HTTP/binding/model controls ran.

A reviewed direct-transfer retry is now submitted with the same harness source
`c08b9c0dd660217dc40a19285dfc113e7fd3a784` and compiled runtime source `9d2c876d0`.
Its executor SHA-256 is
`eed8611455b849a5f60836c2c990f2886d0ea12b39ebe220c2004e53780d2090`.
It retrieves the one private session artifact remotely, requires exact size and
SHA-256 before extraction/loading, and checks the native binary and build-report
hashes plus unchanged source objects. The temporary transfer reference remains
only in private staging. There is no native engine rebuild or platform input
attachment. Admission is 4 GiB RAM/8 GiB scratch with an 1800-second total bound
and six model calls maximum. Independent HTTP/binding failures preserve their
evidence and still allow the model arms to finish; final failed comparisons exit
nonzero. The [corrected continuation completed successfully](tests/results/dbnet-line-gutters/2026-11-12/combined-linux-consumers.json):
full remote transfer size/hash matched before loading; ten compiled-code objects
matched runtime source `9d2c876d0`. Corrected live HTTP controls returned 500 for
reported lazy/review/document failure and retained 200 for legacy unknown blank.
Actual complete production Python three-record reads, owned-output/error-recovery,
and complete production Dart three-record reads/native hOCR packing passed on
Linux x64 (Dart 3.9.4; native record 48 bytes). This supersedes the earlier
unexecuted binding scope without erasing the failed harness evidence.

All six actual production-Python model calls passed. Candidate-off matches the
immutable baseline decoded strings/counts with maximum box absolute error `0.0`.
Candidate-on retains nine crops and, after the exact historical app order replay,
CER `0.0` with four regions per column; the unchanged app quality assessment
passed. Single-column CER `0.0`/blank-empty and crop geometry are unchanged.
The composition also matches the earlier pinned-source candidate's decoded
strings and boxes exactly. Twenty newly retrieved crop hashes were verified;
large native binaries stayed remote. The initial build's 107 native controls and
nine declaration/status controls were reused via verified unchanged bytes,
rather than repeating their engines. Runtime source is `9d2c876d0`, harness source
`c08b9c0dd`; the receipt seals source/blob/binary/log hashes. Native raw sequence
remains row-major (CER `0.48` before the historical app ordering). These results
do not qualify the newer app-side crop path or a combined-source GPU run.
Versions, default gates, releases and application pins remain unchanged.

Latest app source `ecb5a802` contains the separate `87f5181f` CC-before-recognition
crop path. It can preempt the native DBNet grouping stage, so neither the earlier
native/reading-order A/B nor this native integration job qualifies that new app
path. Its completeness for text missed by CC is unproven; it needs a separate
explicit default-off app profile and actual source-bound app execution. Preserve
that work and its independent limitations. The next Android proposal uses the
immutable app runtime with native gutter gate off and clearly records whether
whole-page or explicit app crop recognition executed. Do not infer native-gate
success from an app crop path that bypassed it. No Android dispatch is included
in this CPU submission.

## Active work in flight — Tesseract DBNet column gutters, 12 November 2026

| Bounded lane | State | Acceptance |
| --- | --- | --- |
| `fix/restoration-input-validation-20261113`, base `c380f7a77` | SAFMN/TBSRN Python dispatch and ownership repair; 13 focused controls and independent review pass; hosted execution pending | Matching C ABI and single context free; validated RGB input and owned output; no native/default/release changes |
| `fix/python-restoration-wrappers-20261113`, base `6ef1ac806` | Python wrappers integrated; 10 focused ctypes controls and independent source review pass; hosted execution pending | Correct native dispatch, tiling/dimensions, owned outputs, errors and matching cleanup; no model/default/release changes |
| `fix/python-preproc-input-20261113`, base `45fa452ec` | Python grayscale input fix integrated; focused controls and independent review pass; hosted execution pending | All seven native pointer inputs match logical pixels, invalid buffers reject before reads, output geometry fits allocation |
| `fix/dbnet-line-gutters-20261112`, exact app runtime `c364feb974b91e14cbf328c6949f3df36e89ce81` | Default-off candidate; pinned-source decoded A/B passed; current-main integration pending review | Exact crop/box and decoded-text A/B; retain single-column controls; immutable minimal release before app repin |

The [retained Android flow](https://github.com/CrispStrobe/CrispSorter/actions/runs/43275466921)
used app `81ef8036` and harness `bfb6bbf9`. It passed sandbox identity/import and
German accents but failed the English two-column fixture at Unicode CER
`0.5028571428571429` (88 edits / 175 reference characters; unchanged limit `0.25`).
Native logs show the structural column detector correctly chose two columns,
ink coverage `1.0000` and DBNet fallback with 24 boxes; only five review regions
reached the app. In this exact native source, `group_dbnet_lines` delegates to
vertical-band grouping without a horizontal-gap check. It combines both body
columns into four recognition crops. The final decoded rows contain both columns
and spurious gutter characters, so a later reading-order permutation cannot
restore the intended strings. The column-major fixture gold remains correct.

The default-off `CRISPEMBED_TESSERACT_DBNET_GUTTERS` candidate splits same-baseline
DBNet fragments at gaps above 2.5 region heights only when the existing router
independently reports multiple columns. Existing CRNN callers, single-column
routing and the explicit-off path retain historical grouping. A focused standalone
model-free C++ control reproduced 24 synthetic fixture-like fragments becoming
five legacy crops versus nine candidate crops. A body crop shrank from 1440 pixels
wide to separate 500/480-pixel crops, preserving the spanning heading, connected
fragments and normal spaces. This is geometry evidence, not decoded-quality proof.

[Source-bound observations and limits](tests/results/dbnet-line-gutters/2026-11-12/reproduction.json)
preserve the failed decoded output separately from synthetic geometry. The old
harness did not retain raw failed quality JSON, so individual real detector boxes
remain unavailable. Next: hosted baseline/candidate boxes, crops, IDs and decoded
output against unchanged CER/reading-order gates plus single-column controls.
Coordinate the eventual minimal release with the independent GPU comparison
repair; no release/version promotion, app repin or publication is part of this
candidate checkpoint. Unrelated vendor and backend work remains untouched.

One bounded private hosted Linux CPU job was submitted from a sealed patch over
public base `c364feb974b91e14cbf328c6949f3df36e89ce81`, candidate
`8a40b7b0b7950dab636d4ad9b70f08837884d376`. Remote source readback matches kernel
SHA-256 `7c7e38894127499ae96f4d7acd419e99ce4d1d297bd6211747015dea68a4abbb`;
CPU-only/private settings were verified. Source patch SHA-256 is
`b7b685817ac592dadc68f652dc809e539bf184c195859a8a007b7e06f7a8b2f6`.
The exact retained two-column PNG hash is
`f404697c7cd511545be60b64a66e62687b281078661d0c6387fa79f0acbb4be4`.
The batch runs immutable Linux v0.17.19, candidate-off and candidate-on against
that PNG, the exact retained single-column PNG and a blank control (nine native
runs maximum). It retains native review JSON/crops, decoded text, CER and
geometry plus the exact application reading-order module replay. Baseline/off
box absolute errors and decoded equality are separate controls. Admission requires
8 GiB available RAM/12 GiB scratch; compilation uses two jobs with a 2700-second
bound, and the entire batch is capped at 4500 seconds. Results are pending;
this submission itself does not qualify the candidate.

That initial batch is now retained as [invalid harness evidence](tests/results/dbnet-line-gutters/2026-11-12/hosted-initial-invalid.json).
Source/tree/ggml/model checks and the native shared build passed, but the probe's
Python stage constructor left detector thresholds at zero, unlike the app's
explicit `0.3`/`0.5`/736 defaults. Its full-page DBNet result is not a valid
baseline. The next multi-region child exited SIGSEGV; a header-only ABI check
also found the pinned production Python result mirror has stride 40 bytes versus
48 native bytes, omitting trailing orientation fields. That independent binding
repair belongs to its owner and is not proven by a corrected probe struct.

One reviewed corrected rerun was submitted with identical native sources,
models, PNGs, gold and quality threshold. Kernel SHA-256 is
`4f9346e5531c1fa58e69269a35281ea1bcf10aeebfb1f4eba67396d272614f48`;
exact app configuration proof SHA-256 is
`f75d556fff93ca3f611091d066929fdfc33fb430db082b5502aac6a5793f9787`.
It explicitly mirrors source type auto, native thread auto, detector defaults,
cleanup and remaining Rust C-stage fields; a compiled header check verifies
result/stage/cleanup sizes and offsets before inference. Its direct ctypes
result reader is a probe-only workaround, not production Python evidence.
Each case preserves progress, raw native JSON and crash traces before later
checks; failures are collected across all arms and final failed comparisons
exit nonzero. The candidate native library is retained remotely for follow-up
without repeating the build. The corrected run completed successfully; its scope remains bounded and does
not by itself authorize a default, release or app-pin promotion.

[Final source-bound decoded A/B](tests/results/dbnet-line-gutters/2026-11-12/hosted-decoded-ab.json)
reproduced the Android failure exactly on released Linux v0.17.19 and candidate
explicit-off: five regions, CER `0.5028571428571429`. Across all three controls,
released baseline versus candidate-off decoded text and region counts matched,
with maximum box absolute error `0.0`. Candidate-on produced nine crops. The
first body row's legacy width `1346.9008` became separate `387.5813`/`386.0809`
recognition crops; the spanning heading stayed identical. Final text after the
exact existing application reading-order module matched all 175 reference
characters, CER `0.0`, with four left/four right body regions and ALPHA/OMEGA
preserved. The unchanged application `assessQualityFixture` passed directly on
those retained native regions and the exact permutation; its `0.25` threshold,
gutter, per-column order and token checks were not modified.

The native raw region sequence remains row-major (candidate CER `0.48` before
application ordering); do not claim generic native plain-text reading-order
qualification. Single-column recognition remains exact at CER `0.0`, including
identical crop hashes/geometry, and blank remains empty. Candidate-on versus
released control box absolute errors are also `0.0`. All nine child runs passed.
The source-built library hash is
`ff5a8332710378ebf36ea7939bafafa5dce9b55b7259e92655689094ba110bab`;
the 6,423,447-byte native bundle remains remotely retained under SHA-256
`97a9c88b7849586c627da38d0efdd2dde4def21b5ae7a3d3eb4b7c9f457628fc`.
Only reports and needed crop images were downloaded. The earlier invalid batch
and the independent production Python ABI defect remain separately recorded.
Next: review integration with the qualified comparison/error-propagation repairs,
validate the exact combined source, then rebuild and test actual Android before
version/release/app-pin changes. The experimental gutter gate remains off.

Android integration after review and successful decoded evidence:

1. Integrate only the reviewed gutter, native status/error propagation and
   production Python ABI repairs onto current public main in an isolated source
   candidate. Preserve both evidence sets, the gated alternatives, and the
   unchanged runtime version/app pin.
2. Independently review the exact combined tree, then propose one bounded hosted
   CPU shared build with the repaired production Python ABI/multi-region/status
   controls, linked native controls and the same gate-off/on three-fixture decoded
   replay. Use the retained immutable baseline to avoid repeating a broader panel.
   No next dispatch is implied by this plan.
3. Build a source-bound experimental Android x86_64 debug APK against the exact
   combined candidate runtime without repinning production. To exercise the
   default-off gate before publication, Android supports a debug-only process
   startup [wrap script](https://developer.android.com/ndk/guides/wrap-script)
   on API 27 and later. A test-only `resources/lib/x86_64/wrap.sh` can enable
   `CRISPEMBED_TESSERACT_DBNET_GUTTERS=1` while preserving the native default;
   packaging requires legacy native-library extraction. Record the wrapper,
   native libraries, source tree and APK hashes. Keep the wrapper out of release
   artifacts and leave app permissions/security unchanged.
4. Execute the complete existing WebView flow against that rebuilt debug APK,
   preserving pre-assertion quality JSON and unchanged CER `0.25`, geometry,
   model-hash, save/export, recovery and memory gates. Record actual Android
   observations separately from Linux native/reading-order replay. The old
   retained APK contains the old native implementation and cannot qualify this fix.
5. After all required source/platform gates and independent review, decide any
   default promotion while retaining explicit-off legacy behavior, follow the
   repository version/release procedure, publish the qualified immutable minimal
   runtime, then repin/rebuild the app with source/artifact receipts. Any default
   or version change advances the source identity and needs its declared final
   acceptance checks. No release, version bump or app pin change is authorized
   by this candidate checkpoint. Physical-device/provider/camera and diverse
   corpus qualification remain open.

## CrispSorter Ovis application-path control — 12 November 2026

The [comparison receipt](tests/results/crispsorter-ovis-comparison-20261112.json)
records app `82c5da3240431cd658c8cfc8a54a60796a71284a` with immutable runtime
`c364feb974b91e14cbf328c6949f3df36e89ce81`. Seven of eight selected real pages
were admitted; one was skipped for an image hash mismatch. The three Ovis arms
returned empty text for all seven pages, although the application marked them
successful. The [direct diagnostic](tests/results/crispsorter-ovis-diagnostic-20261112.json)
confirmed that a frozen small fixture decoded identically on CPU and GPU, while
the real page hit the native image patch bound before vision on both. The app
conflates this error with a blank result. GPU initialization alone is not proof
of inference. These results do not qualify Ovis real-page decoded quality or speed;
the input gate remains unchanged. A separately declared image preparation protocol
and correct native error propagation are required before repeating the panel.

The bounded [error propagation candidate](docs/ovisocr2-error-propagation.md) now
passes [hosted CPU controls](tests/results/qwen35-ocr/ovisocr2-error-propagation.json)
at `458458b2a308a1e6e7d3e55f7276a47761d487fa`: 27 commands, 107 native
orchestrator checks, review tests, Rust semantic/build and actual Rust/Python
mixed/standalone-blank/fallback/recovery controls; old immutable-runtime link also
passes. Explicit stage outcomes preserve known blank/fallback provenance and
prevent unknown legacy emptiness from masking a reported failure, while retaining
prior-error-free permissive blank behavior. The raw initial CPU receipt remains
separate. One bounded T4/SM75 CUDA compile/replay is running, with no result claimed.
CLI and other native/platform checks, browser error propagation and final merged
runtime/release/immutable-consumer qualification remain open. No source push,
release/version change, image resize or patch-bound waiver follows from this
bounded result. The application pin remains unchanged.

## CrispSorter model-manager current source control — 12 November 2026

The [hosted Linux receipt](tests/results/crispsorter-model-manager-head-20261112.json)
records app `b34c6f8383e0dc1495f3a0bd4104520dbc0231a6`: 29 manager tests
passed (one ignored), eight Paddle tests passed (one ignored), and the separately
invoked live model install, HTTP resume and recognition test passed. The next PR
commit changes Android smoke utilities and documentation only. This evidence does
not qualify the later merged-base integration, Android or other platforms.

## CrispSorter model-manager live control — 12 November 2026

The [hosted Linux receipt](tests/results/crispsorter-model-manager-live-20261112.json)
records exact app source `8138f0b887ee566e87d7e1552135f921d04f3ccb`, the immutable
CrispEmbed source and sibling pins, executor and raw-report hashes. Model-manager
controls passed 29 tests (one ignored); Paddle controls passed eight (one ignored).
The separately invoked live control downloaded the pinned small models, resumed a
partial HTTP download, checked hashes and recognized the fixture: one passed.
An earlier worker stopped before app compilation because protobuf standard includes
were missing; its later corrected worker produced this receipt. This does not
qualify subsequent app commits or other platforms.

## Windows full-text repair follow-up — 12 November 2026

CrispSorter run [43235808370](https://github.com/CrispStrobe/CrispSorter/actions/runs/43235808370)
at `a113b4d1896bb1e20b4d9bd86ead6cf2eb1dabbe` reproduced an access-denied error
in Tantivy commit across independent index fixtures. An initial instrumented run
changed buffering and did not reproduce; it is not a fix. The subsequent
[paired stress run](https://github.com/CrispStrobe/CrispSorter/actions/runs/43253065385)
at `01b27b0e2a3183e915ac52fb0bc17f3ab17a82d1` preserved the production control
and used a single-buffer tracing arm: each completed 120 independent indexes
with zero real-index failures, and the tracing-equivalence checks passed. The
labeled injected errors in the trace are synthetic controls. The original
failure's initial trigger remains unexplained. A separate [injected-denial run](https://github.com/CrispStrobe/CrispSorter/actions/runs/43262281694)
at `03cc4004ff9cc20f5c16a0992a0ed626931bc7bd` forced an OS error 5 during
atomic metadata publication after writer acquisition. Both control and traced
arms then failed after reopening: replay encountered an existing deletion file.
This demonstrates a recovery defect under that injected failure, without proving
what caused the original denial. No production fix or Windows-wide quality claim.

## Launcher privacy controls — 12 November 2026

A focused hosted CPU check of candidate `2c84b83c9e4e93729e2f1be82c50bac186eb206f`
passed 12 launcher and cache-refresh tests (zero failures or errors). The runner
verified the source and all four changed file hashes; its report SHA-256 is
`f5e5a811e92490b017213ceb326a635b54ca8c180f4cc6cf9cc55f45569de321`.
The launcher captures service output and reports generic failure categories; cache
version messages are fixed text, and only an explicit missing-dataset response
permits creation. This does not migrate the legacy templates below or test a live
cache upload.
## LightOn4B physical RoPE and receipt trace — 12 November 2026

The [independently raw-audited fixed panel](docs/lighton4b-physical-rope-fixed-audit.md) completes all ON arms and meets two of three provisional source floors: book now reaches EOS in 654 tokens and matches the pinned source IDs, inventory passes, and receipt regresses to 25 character/19 word edits versus the source floor of 24/18. The observed panel also retains BF16-relative table and form regressions. Both experimental arithmetic gates remain default-off; this is not decoded-quality or release qualification.

The [neutral receipt prefill trace](tests/results/lighton4b/receipt-prefill-trace/README.md) reproduces the frozen source first score, sample, vision output, positions and dispatch, with source/native input embeddings and positions exact. Its first compared hidden difference is image-prefill layer 0, row 232, before the layer 3 RoPE operation (RMS 9.7245843916e-7, maximum 7.8201293945e-5). The first differing operator has not yet been established. Next compare the actual source/native layer-0 operations and authenticated inputs, including the different chunk boundaries, before changing arithmetic; preserve observer limits, the initial capture-budget failure and all decoded negatives.
## Active receipt layer0 operator attribution — 13 November 2026

The source-neutral receipt trace pins candidate `a8a22749ab0b757ae1f317b6fa5b84ffd148b939` and finds the first unequal source/native hidden boundary at image graph2 layer0, image row232, despite exact embeddings/positions. The reference-only `tools/receipt-layer0-probe` replays exactly that single production block with authenticated unchanged quantized parameter ranges and requires all256 retained native hidden rows and duplicate GDN/cache closure before stage attribution. Separately frozen source-input preferred Q4 projections compare source242 rows with actual native16/10/8 batches to test the uneven-tile route hypothesis; the completed interventions below establish that local route effect. Source/native head permutations are canonicalized. The first hosted bootstrap stopped before checkout/build/parameter acquisition because its1MiB small-report bound excluded the authenticated1,071,524-byte fixed report; [initial admission negative](tests/results/lighton4b/receipt-layer0-operators/initial-admission-negative.json) is preserved. The bootstrap-only retry admits the unchanged exact report under4MiB, matching the child, and completes the [artifact-only window context](tests/results/lighton4b/receipt-layer0-operators/artifact-window-context.json); its child then stops before native build/parameters on an unrelated working directory in the Git source check. The [second setup negative](tests/results/lighton4b/receipt-layer0-operators/source-check-negative.json) is retained. An explicit checkout identity check, cwd-independent Git fixture and closed child-owned artifact census repair the harness; the exact component bundle is retained by the next attempt. The corrected [same-input operator evidence](docs/lighton4b-receipt-layer0-attribution.md) closes all256 actual native hidden0 rows, duplicate GDN/cache and source incoming state/FIFO; image inputnorm/Q6QKV are exact. First differing Q4 Z/alpha/beta rows232/233/240/241 are reproduced by same-input10/8 preferred-buffer interventions, while all source242 and16-row interventions are source-bit-exact. Raw inventory remains remote; independent review is small-report scoped. Prepared separately gated `PHYSICAL_SOURCE_PREFILL_ALIGNED`: only a legacy nonfinal balancing tile not divisible4 is moved after an eight-row tile; all existing aligned plans, source Q6>=8 routes, logical boundaries and position axes remain. Explicit linear/attention/outer+active/inactive cache identities reject mode mixing. The updated C++ control checks4096 exact frozen legacy plans and4096 independent per-row aligned classifications, plus actual model-free cache lifecycle. Hosted candidate `f8bffd1217fa41a958047d88dafb782a4b1cd989` now [passes exact source controls](tests/results/lighton4b/receipt-layer0-operators/aligned-source-controls.json): all22 legacyOFF arrays and56 sourceON comparisons/endstate/FIFO exact,8295 actual planner/cache checks plus four other supported units, four512/1536 CLI admissions. Exact tested native-document/libs are retained remotely. No model/source forward occurred;69 raw/binary artifacts remain outside the independent small-report review. The [fresh six-arm observed panel](tests/results/lighton4b/receipt-layer0-operators/aligned-observed.json) now closes all old RoPEON OFF rows/stages/summary/chunk plans; alignedON preserves282/170/6 IDs/text/EOS, all96 paired hidden layers and458 paired greedy-row hashes. All3 quantized-source floors pass, while original BF16 table348/97 and form189/46 edit regressions remain. The exact quantized model is retained remotely. Frozen observed receipt68c94b15 binds receipt-first fixed OFF/ON, then book and inventory; all original source/labels/seals/scorer/caps/floors remain. The [receipt-first fixed panel](tests/results/lighton4b/receipt-layer0-operators/aligned-fixed.json) now completes all6 EOS arms, preserving all historical OFF rows/stages/stops. Receipt ON465 exactly matches original quantized-source IDs/text and repairs the provisional floor24/18 versus OFF25/19; first-score RMS falls0.2213878489→6.2318687882e-7. Book654 and inventory248 stay source-exact, including all64 paired hidden layers. All3 fixed source floors pass; source-fed hidden0 closure and decoded receipt parity are measured separately. Safe projection SHA c9cf3f7b binds producer91944ec7/outer85eadb24; the [independent raw audit](docs/lighton4b-source-aligned-fixed-audit.md) verifies all2737 new rows and 5023 linked rows in total, with its source-comparison limits documented. Private book payloads remain remote. No new reference/source forward, model acquisition, full F32 model, default/release/application-pin promotion or quality qualification.


## LightOn4B fixed-panel negative — 12 November 2026

The source-pinned SwiGLU panel completed receipt OFF/ON and book OFF/ON, then
stopped before inventory inference on a combined memory, free-space and seal
guard. The individual readings were not recorded, so the failing predicate is
unknown. The receipt ON met its frozen source floor (24 character and 18 word
edits); book ON reached 1,536 tokens without EOS and failed the completion floor.
The book's capped CER improved but WER worsened, and its source-matching token
prefix fell from 405 to 85. An [independent partial raw audit](docs/lighton4b-swiglu-fixed-partial.md)
verified all 4,340 recorded rows and preserved the incomplete scope; no default,
release or quality promotion follows. The [inventory-only continuation](docs/lighton4b-swiglu-fixed-inventory.md)
subsequently passed its unchanged floor in both modes and was independently
audited. The original admission failure remains unclassified; the completed
fixed panel passes two of three provisional floors, with the book still failing.

The [post-fused source trace](tools/post-fused-source-trace/README.md) checks
identical full prompt embeddings and positions and finds the first recorded
hidden-state difference at the first full-attention block, layer 3, on the
252-row image chunk. Earlier layer outputs match on all captured chunks. This
is a boundary for further stage attribution. The [layer-3 probe](tools/attention252-probe/README.md)
finds exact Q/K normalization and preceding cache, with the first measured
difference at source RoPE versus reconstructed native RoPE. The [direct native
observer and same-input operator replay](tools/rope-operator-probe/README.md)
confirmed the native reconstruction and source-exact GGML RoPE on these inputs;
the separately gated candidate passed [source-fed component controls](tools/physical-rope-validation/README.md)
with all 76 captured stage/cache comparisons exact. Whole-decoder fixture controls
were compiled but not executed; decoded quality remains unqualified.

## Local kernel configuration privacy — 12 November 2026

At source `4914f2df1`, all 77 tracked legacy metadata templates use account
placeholders and match the existing ignore rule. They remain unchanged:
`tools/moedern-scifact/contract_native_v1.py` freezes the original metadata path,
the MoEdern public contract owns a metadata SHA-256, four recipe/packing controls
read the legacy names, and six staging tools copy them directly. Renaming these
templates requires a separately reviewed compatibility migration and exact source
amendments; historical evidence and closures must not be rewritten to pass it.

The [hosted secret scan](https://github.com/CrispStrobe/CrispEmbed/actions/runs/43249035071) passed at `98a78b151bbf05a8604f6bc9ab7fee3d9896b2ad`.

The credential guard previously globbed ignored local configuration and could
print private references on failure. It now inspects only tracked metadata and
reports the filename and field, with no reference value. Every newly tracked
metadata file still receives the same placeholder validation. Focused controls
cover ignored unreadable-as-JSON private configuration, a tracked public template,
and redacted rejection in all four reference fields. The existing temporary
launcher fixture still covers exact source substitution, seed attachment, image
selection and string booleans. Focused local checks pass four secret/privacy
controls (one account-secret-dependent skip) and both launcher controls; the
tracked-template audit finds zero non-placeholder or non-ignored fields across
all 77 templates. No launcher, runtime, release or quality evidence
changes. New private configuration remains ignored and untracked.
The tracked-secret scanner also omits token prefixes from diagnostics. A focused
temporary-repository control preserves the exact filename, line and token type
while rejecting any token text in the message; it and both metadata/privacy
controls pass (three tests), without repeating the repository-wide scan.

## Main queue filtering — 12 November 2026

The five ordinary build workflows already ignore general documentation and
retain explicit machine-readable contract paths. Their later inpaint/MIGAN
reinclusions inadvertently selected matching Markdown, even though the CI
selector routes Markdown to no build lane. Apply the Markdown exclusion after
the reinclusions on push and pull request; contract JSON and code still select
checks, mixed changes still run, and the separate secret scan remains unchanged.
Focused filter-parity, contract-preservation and tracked-file selection controls
pass; no runtime or release behavior changes.

## Second-architecture admission — 12 November 2026

Second-architecture admission at executor `33ec2e250` did not allocate the requested L4: the device query returned no GPU, so the worker stopped before cloning, building or model acquisition. The [admission receipt](tests/results/qwen35-ocr/ovisocr2-l4-admission-20261112.json) has SHA-256 `256ad51c7a7de71cf2513cd04945b6de7fa24afdd2147d1da876422d73487ba3`. This is a resource-availability result, not an inference or quality result. Retain the GPU gate default-off; a second-architecture backend with actual device placement and complete decoded comparisons remains open.

## Plain release-source guard audit — 12 November 2026

The [full/plain receipt](tests/results/plain-pytest-v01719-20261112.json) at
`c364feb974b91e14cbf328c6949f3df36e89ce81` recorded 2,099 passes, 168 skips
and seven guard failures; the shallow clone passed 2,032 with 242 skips. The
first differing objects are release version metadata. Exactly six protected
trees changed in `17775160484f24978020da136e7e0eb1f19fa05f`: `VERSION`,
`Cargo.lock`, Rust package version manifests, Python package version and the
Flutter version/changelog. The pre-release object of every amendment was checked
against the previous exact pin; each successor is chained, not substituted.
The [focused replay](tests/results/release-version-guard-controls-20261112.json)
at `8174d03916994ad765f2daade6d9da9c6a485bae` passes 54/54 full-clone controls
and 32 controls with 22 skips in a shallow clone. This is model-free test evidence;
no runtime, decoded quality, frozen numerical budget or release status changes. The subsequent [whole-suite replay](tests/results/plain-pytest-fixed-guards-20261112.json) at the same source passed: pytest reported 2,124 passes and 233 skips in a full clone, and 2,050 passes and 307 skips in a shallow clone, with no failures; the receipt retains separate JUnit testcase counts.

## PR219 review corrections — 12 November 2026

Review source: `5f3864fcb4a1bb48e1cb47aa1f270a9ae5aa88b7`. Local corrections
order workflow runs before their attempt numbers, recheck the PR head/state
immediately before reporting green, and limit explicit stalled exceptions to
queued/pending jobs. Model-free regression tests cover the initial failures.
The twelve corrected controls pass locally and run in the static CI guards;
explicit stalled exceptions alone cannot produce a zero-check green result.
Optional protection lookup permits only unavailable 403/404 responses; throttled
403, 429, service and network errors fail closed without changing other API
endpoints' RuntimeError handling.
New local kernel configuration stays ignored and outside the public tree. The
repository also has 77 pre-existing tracked, account-neutral placeholder metadata
templates; these are not private configurations. A temporary metadata fixture exercises seed attachment, image selection, exact source
substitution and string booleans without storing a real configuration.
The reviewed corrections do not change runtime defaults or claim new GPU execution.
PR219 merged as `8f9b1bb7f889665ac5acc61932579192dd88c14a`. Its final head `f24a634661c7b8d0e04fe8c8e95718dd4ad5af02` passed the [hosted focused controls](tests/results/tooling-controls-20261112.json) in both full and shallow clones: 67 tests and 544 subtests each, with no failures.

## PR218 consumer audit and metadata correction — 12 November 2026

PR218 is merged at `66492f7c48fdcce9f5aa17bb8fdb66213c1f9bf4`; its original
head was `2ee15cda00e3d0901cc73c6d844215595be8ef49`. Independent review of the
actual Kaggle `consumer/report.json` confirms `completed=true`, all 21 checks
passing, app `b45dde889edb24bb2feabf80bbfbc24d510df328` and runtime
`c364feb974b91e14cbf328c6949f3df36e89ce81`. The report SHA-256 is
`a4c1f266f6e4ee783278c1dde4dcea18f8dee899c648a8b7e89277dba1b08a80`.
Both OCR fixtures have CER 0; native/app licence refusal and per-model consent
controls pass. This is bounded Linux CPU consumer evidence, not broad OCR quality.
New private kernel configuration remains ignored; no private execution configuration is
required for reviewing the CPU consumer source and retained evidence.
## LightOn4B fused SwiGLU candidate — 12 November 2026

The source-bound [operator attribution](docs/lighton4b-swiglu-source-probe-results.md)
finds fused native GGML exact against upstream, while scalar activation differs
by at most 1.19209e-7 on its frozen cases; changed Q8 integer codes remain zero.
The [shared-prefix book comparison](docs/lighton4b-book-prefill-stage-compare.md)
identifies a tiny first SwiGLU difference, without decoded causality. The
separate default-off `CRISPEMBED_LIGHTON4B_PHYSICAL_SWIGLU` candidate replaces only
physical FFN activation arithmetic with `ggml_swiglu_split`; scalar/BF16 paths,
quantized projections, source-prefill policy and existing caches remain. New
cache identity rejects toggles across linear/attention/whole-decoder streams.
No F32 model is involved.

Pending acceptance: hosted Kaggle compile and model-free
`test-lighton4b-physical-swiglu` (six independent GGML same-input arms plus gate,
scope, malformed/finite controls), existing source-prefill/cache controls, then
source-matched OFF reproduction and full observed form/table/Arabic OFF/ON
outputs against the unchanged same-weight upstream baselines. Preserve all
negative 3x3/held-out evidence, do not fit the held-out book, and retain large
artifacts remotely. No GitHub CI, PR, default flip, runtime release, alias or
decoded-quality claim follows from preparing this candidate.


## Documentation checkpoint — 12 November 2026

The current cross-repository release and LightOn4B provisional failure evidence, exact sources and preservation constraints are summarized in [the current state](docs/current-state-and-next-steps.md). The Q6 corrected and planner-only panels remain negative; neither warrants default, alias or release promotion. Main retains the planner helper and historical test but omits their runtime hooks and cache fields; an isolated restoration passed model-free controls, with model replay pending. Historical planner evidence remains bound to its original source. This documentation checkpoint changes no runtime version.

## LightOn4B second-image FFN continuation — 12 November 2026

The [closed operator replay](docs/lighton4b-book-second-swiglu-quant.md) reproduces
actual native/source activation and down outputs exactly on identical gate/up.
Scalar→fused SwiGLU changes98 Q8_K scale words and one integer code (image23,
feature2703,10→11), reproducing down RMS4.217399e-6/max8.720160e-5. All12
forced-code closures pass;57 selected small artifacts are independently rehashed.
The initial controller-directory failure is preserved, before any operator work.
No runtime change or full-model/decode forward. Any separate default-off fused
candidate still needs disabled-path identity, exact source-fed stage/cache gates
and unchanged decoded completion/content floors; existing negative evidence binds.

## LightOn4B source-prefill integration repair — 12 November 2026

Current `c364feb97` retains historical planner helper/tests but lacks the runtime
modality schedule, cache-policy identity and CMake targets present at `a61642056`.
The isolated repair restores those exact hooks, preserving subsequent Ovis GPU
sources and the current iOS build guard. The probe now exits through
`core_util::clean_exit`. At source `7340a6366b57c64c39b746ef53f2a2cb550ded64`,
Kaggle built all three targeted executables and passed 4,165 source-prefill
synthetic controls, with the required F16 ABI; the [sanitized receipt](tests/results/qwen35-ocr/lightonocr3-4b-planner-restoration-controls/v1/receipt.json) retains the original receipt hash and command log hashes. Gate remains default-off;
historical decoded receipts qualify their historical sources only. No model
replay, default, release or decoded-parity claim follows from these controls.

Private retained-result metadata for the two-column case shows the planner-off
and planner-on greedy choices first diverge at zero-based output row 92, after
92 matching choices; rows 0–92 therefore have the same input prefix. Planner-off
completes at 660 tokens/EOS, while planner-on reaches 1,536 without EOS. The
subsequent [artifact-only audit](docs/lighton4b-planner-common-prefix-audit.md)
authenticated and compared the 93 same-prefix score rows and aligned prefill
stages. Planner-on follows the upstream choices through 405 tokens, versus 92
for planner-off; neither observation alone explains the capped completion.
Preserve private document text and IDs; compare source and native at the same
prefix before claiming parity.

The [source trace](tests/results/qwen35-ocr/lightonocr3-4b-book-source405/v1/receipt.json)
at `e3164d09de4578370082e42c5954a77a6cd643e3` has completed on Kaggle: all
654 historical source score rows, outputs and vision artifacts match with the
observer both off and on. It captures one auxiliary two-token graph, four actual
prompt graphs and one row-405 graph; the auxiliary graph is not prompt data.
The [native trace](tests/results/qwen35-ocr/lightonocr3-4b-book-native405/v1/receipt.json)
also reproduced all 1,536 previous planner-on rows and outputs with its observer
enabled. The [aligned 185-stage comparison](docs/lighton4b-planner-common-prefix-audit.md)
finds the first recorded difference in SwiGLU at both first-chunk prefill and
row 405, but no matching native image-chunk operators or persistent caches were
captured. Neither capture nor this comparison qualifies the model.

The [cache-closed first-image capture](docs/lighton4b-book-image-layer0.md)
reproduces all historical prefill/vision hashes and matches upstream through
FFN gate/up on the first sixteen image rows. SwiGLU is the first recorded
difference there as well. An [artifact-only window audit](docs/lighton4b-book-image-windows.md)
locates the first larger layer-0 spike at image row 23. The [second-chunk capture](docs/lighton4b-book-second-image-layer0.md)
finds exact upstream/native inputs through gate/up, tiny SwiGLU differences,
then the larger down-projection error. A same-input quantizer replay is needed
to establish whether a quantization threshold accounts for that amplification.

The [artifact-only repetition/EOS audit](docs/lighton4b-book-repetition-eos.md)
finds repeated longer windows in the capped planner-on trajectory, with no EOS
decision in 1,536 rows. At shared-prefix row 405 the source and native EOS
probabilities are both small; later divergent-prefix differences do not prove an
EOS defect. Trace the actual shared-prefix hidden states before selecting a fix.

## LightOn4B newer graph applicability — 12 November 2026

The [source assessment](docs/lighton4b-qwen35-graph-applicability.md) at
`c364feb97` finds incompatible grouped heads, physical norms/decay and tiled
output layout. Existing rejection/defaults remain. Next bounded lane: separately
gated grouped-GDN standard-op component with original-module stage/cache replay
on Kaggle before full decoder integration or decoded-quality claims. No inference
or runtime release follows from this documentation review.

## OCR engine GPU ports — 20 November 2026

The T4/CPU benchmark is done (HISTORY and PERFORMANCE 20 November;
[receipt](tests/results/ocr-gpu-readiness/deepseek-uocr2-20261120.json)). So are the fused Unlimited-OCR-2
decode step (merged; default on since 21 November, `=0` opt-out), the `minicpm-ocr-graph` link fix and the CPU-kernel ccache fix. P100: a
second request was served a T4 again, and CUDA 13.0 on the current image cannot target sm_60 anyway. Below,
one port per engine that still falls back to the CPU on CUDA. Each port goes behind its own default-off
gate. Acceptance for each: 0 CPU nodes in the `GGML_SCHED_DEBUG=2` probe (the
`ocr-gpu-readiness` kernel), the same CUDA IDs/text as now on the three documents (and, for
Unlimited-OCR-2, on the four original-exact trial pages), and measured s/page.

| Engine | CPU fallbacks on CUDA (T4) | Port plan | Acceptance |
|---|---|---|---|
| DeepSeek-OCR2 (Q4_K) | 55 nodes / 30 splits: RMS_NORM 24, CONT 9, NORM 6, IM2COL 5, MUL_MAT 5 (`patch_out`), ADD 4, MUL 2 | 1) Log `supports_op` and buffer placement per CPU node: is the input host-resident or the op unsupported? 2) Place the SAM patch-embed conv weights (IM2COL + MUL_MAT) in the device buffer and keep their activations F32 and contiguous. 3) Upload the norm weights (RMS_NORM/NORM) and the `ensure_f32` copies to the device. 4) Make the reshaped CONT inputs contiguous before the split | 0 CPU nodes. Same CUDA IDs as now (the engine is not device-exact, so no CPU-exactness gate); vision 1.93 s/page or less |
| Unlimited-OCR-2 (F16) | 40 nodes: the same SAM/CLIP vision ops (shared code with DeepSeek-OCR2); host DASH routing and masks per layer (123 CPU splits, 35 with `FUSED_STEP`) | 1) Reuse the DeepSeek-OCR2 vision fix. 2) Move the DASH block routing (router-key append, top-k block choice, mask build) into the graph (`ggml_top_k` + `get_rows`), behind its own gate, so a decode step is one device graph. 3) `FUSED_STEP` is default on since 21 November (exact in 21/21 pairs) | 0 CPU nodes. Trial pages original-exact, IDs/text/EOS exact vs the CPU, confidence drift reported. Decode above 68 tok/s |
| MiniCPM-OCR (F16) | No ggml graphs: the whole engine runs on the CPU, and CUDA is no faster (12 November) | Route its Qwen decoder through the standard-op `CRISPEMBED_QWEN35_OCR_GPU` graphs (as OvisOCR2), then the SigLIP vision | Graphs on CUDA0. Exact vs the frozen reference panel |
| LightOn2/3-1B | 1 RMS_NORM (final norm) | Device-resident final-norm weight | 0 CPU nodes. LightOn3 CUDA confidence drift (up to 1.3e-2 at exact text) explained or reduced |

DeepSeek-OCR2 device exactness is closed (HISTORY 21 November): the portable CPU build is identical across
hosts and thread counts; native, portable and CUDA differ only through MoE router near-ties (gap ≤ 8.6e-6).
The Kaggle ccache SIGILL is fixed: cache keys include the resolved `-march=native` ISA (HISTORY 21 November,
docs/kaggle-ccache.md). Open, optional: test whether a
deterministic router tie margin (re-scoring near-tied experts in F64) makes native, portable and CUDA agree.
Do this only behind a default-off gate, and judge it against decoded text.

## OvisOCR2 speed follow-ups — 11 November 2026

Both CPU default flips and the standard-ggml-op GPU port are done (HISTORY 11 November).

| Work | State | Acceptance |
|---|---|---|
| OvisOCR2 GPU default (proposal) | `CRISPEMBED_QWEN35_OCR_GPU` port done (HISTORY 11 November): no CPU fallbacks on CUDA, T4 3/3 documents exact, 89 tok/s decode | Owner decision. Proposal: default on when a GPU backend is present (`explicitly_off`, CPU unchanged), after a P100/second-arch run (requested again on 20 November and served a T4; the hosted eleven-case CPU arm is exact, 9.09e-5 drift). On the CPU backend the same graphs are exact and faster than the default on the hosted receipt (77.6 vs 125.7 s), which makes them a separate CPU-default candidate |
| OvisOCR2 GPU follow-ups | GPU confidence drift up to 1.49e-3 (CPU paths ≤ 8.4e-6); selection on the host is ~14% of decode | Drift bisect done (HISTORY 20 November): F32 vision matrices change nothing, F32 decoder matrices cut it to 1.11e-3 (receipt 1.15e-3 → 1.25e-4) at ~25% slower; the rest is CUDA reduction/kernel order. Next: per-op attribution of the decoder residual (attention/softmax, RMS norm); argmax/softmax on device; Metal/Vulkan runs |

## PDF Craft adoption — 9 November 2026

Owner lane: `feature/pdf-craft-document-quality-20261109`, based on
`e4ee71937a68f1ff9d28f4d7cdbd66bda68ba05a`. All checkpoints remain on the
upstream feature branch as requested; no main-branch or release changes.

The user authorized the complete follow-up roadmap on 9 November. The executable
[task checklist](docs/pdf-craft-tasks.md) tracks implementation and validation
separately: native noncommercial admission, versioned extraction artifacts,
source-linked chunks, bounded cancellation/resume, multilingual whitespace and
footnote/page-label identities. Three coordinated implementation lanes share the
native contracts; public API/bindings and final integration belong to this lane.

| Work | State | Acceptance |
|---|---|---|
| Audit PDF Craft `cf003c711b6a63cd0a0a64bfc490bd319ab20d92` | [Source and dependency review](docs/pdf-craft-adoption.md) complete for the selected adaptation; MIT notice retained in the existing distributed `NOTICE.marker` | Excludes the Poppler/Qt/EasyDict dependency paths and the MinerU-referenced paragraph-merging material |
| Native OCR repetition diagnostics | Implemented, default-off `CRISPEMBED_MARKER_REPETITION_CHECK`; included in 185 passing native document checks | Unicode consecutive n-grams, bounded work, asset exclusions, unchanged text/raw/geometry and default behavior |
| TeleOCR weight-license metadata | Qwen Research metadata corrected; 19 converter and 57 native loader controls pass locally | Actual synthetic GGUF license readback and disabled-value/direct-loader tests; existing published files and hashes unchanged |
| Jina/noncommercial native admission | 106 actual native direct, local and cached controls pass locally | Acknowledgement before backend/weight allocation; false values rejected; permissive models preserved |
| Versioned native extraction artifacts | 87 native artifact checks on Linux/macOS, 82 applicable Windows checks and actual public-client reopen controls pass | Exact roundtrips, malformed-source-map/corruption/limit controls and standalone reopen; platform-specific counts are retained separately |
| Source-linked chunks, whitespace and references | Three opt-in gates; covered by 185 passing document checks and actual client source-map checks | Exact immutable byte ranges, conservative joins, ambiguous links and page labels; disabled-output controls |
| Bounded lifecycle and clients | 480 native Linux/macOS, 471 Windows, 33 actual Python and 111 Rust/Dart assertions pass on source-equivalent corrected builds | Durable page rollback, identity rejection, partial results and extraction provenance; six Rust/Dart gate scenarios all pass |

The bounded runtime change reports suspicious OCR repetition; it does not delete
content, retry inference, introduce models or qualify document accuracy. The
existing PDFium renderer and native model implementations remain the integration
points. The authorized follow-ups are implemented and independently reviewed in
source. [Local execution evidence](tests/results/marker/pdf-craft-local-2026-11-09/README.md)
records Linux CPU validation at final native source `891ea3d3632c6a3c3155e25b34705da6a02ec807`,
preserving the initial `d4d508c460c6e172fd1d7d4afc6b9c78652ad607` results;
Windows/macOS and hosted acceptance remain separate.

Validation continuation: actual Rust/Dart lifecycle probes now cover six gated
scenarios, and Windows native controls plus macOS Xcode/CocoaPods checks are wired
into Build. Review corrected an Xcode per-source-definition incompatibility and
shipped CocoaPods notice resources for local `:path` installs. Source review and
available static checks are complete. Actual Python wheel/sdist readback passes
26 checks; Dart's publish dry-run selects all nine exact notice files. Full
Flutter validation and retained-archive byte readback remain open, as do the
hosted platform checks in [the task checklist](docs/pdf-craft-tasks.md).

The owner explicitly authorized local builds and tests on 9 November instead of
waiting for the GitHub queue. Bounded Linux CPU validation executed after
main's release-workflow updates through `dc4f51c755bf78139f1f6ea87941748b05e75971`
were merged into the feature branch. Native document/artifact/lifecycle/save,
Python/Rust/Dart, model admission and five repository guards pass. Real PDFium
151.0.7891.0 also passes 39 backend and 86 C API checks, followed by 112 checks
across eight owned PDFs and Python/CLI/HTTP. The first artifact/lifecycle attempts
failed before any checks because the default temporary directory was absent;
setting a task-local `TMPDIR` passes without source changes. Initial attempts,
source/toolchain identities and limits are preserved in the receipts.

The real-PDF continuation reproduced a provenance omission: incremental views
lacked four stable legacy diagnostics. The correction stamps the existing
provenance into the initial raw checkpoint and preserves it in partial, complete
and reopened views. A native regression fails on the original build; the strict
real-PDF comparison also fails without waiving those fields. The reproducible
`tests/test_marker_real_pdf.py` is wired into the existing Linux native lane.
The [rebuilt-source receipt](tests/results/marker/pdf-craft-local-2026-11-09/final-receipt.json)
passes 480 native lifecycle checks, 48 strict real-PDF checks and 14 cross-build
checks. Native documents/artifacts/API/backend/save, 33 Python lifecycle checks,
six Rust/Dart scenarios, both admission drivers and 112 Python/CLI/HTTP checks
also pass on the corrected binary. The new viewer retains all four outputs and
original metadata of an earlier processed artifact; old raw resume rejects the
changed build identity without modifying its checkpoint.

Actual current Python/Dart wrappers also pass 68 compatibility checks against
hash-verified immutable v0.17.15: legacy conversion works, all six new symbols
are absent, and each unavailable new method preserves the existing view and
subsequent conversion. Initial probe-only renderer expectations are retained.

The continuation reads [completed Windows/macOS/iOS jobs](tests/results/marker/pdf-craft-platform-2026-11-09/README.md)
whose entire checkout tree matches the tested feature head. Native platform
checks pass. Actual development-artifact readback exposes missing notices and
the iOS static dependency omission; those package findings require their own
correction and consumer proof. A newly built, actually installed Linux wheel
passes [40 package and 51 real-PDF checks](tests/results/marker/pdf-craft-local-2026-11-09/installed-wheel/README.md),
including the origin of every loaded CrispEmbed/GGML library.

The [57-page OCR and 17-query retrieval protocol](tests/regression/marker/pdf-craft-corpus-v1.json)
was frozen upstream at `9c2ac509fbefa20a2069307daecf1ce678f9e69b` before candidate
output or model/image downloads. Fresh Tesseract OCR and actual native MiniLM
retrieval, full Flutter validation/archive/app checks and actual CocoaPods
consumers now have separate owners and explicit acceptance criteria in the
task checklist. Preserve absolute quality failures and provider limits; an
unchanged result is not evidence of improved quality or a default-promotion gate.

## Retained camera input — 9 November 2026

Owner lane: `feat/ocr-camera-fixture-validation`, based on qualified native
`9c44a69` plus its evidence checkpoint `b16df2c`; current main was fetched and
already merged. The [bounded protocol](docs/ocr-retained-camera-fixtures.md)
adds existing iPhone 7 photographic pixels, independent projective mapping,
known added-tilt controls and English/French printed-page CER/WER. Production
source and inference defaults remain unchanged. Hosted execution at `8021ca2`
passes with [source-bound evidence](tests/results/ocr-phone-photo/camera-8021/artifact-identity.json):
755×1259 perspective output agrees with independent pixels at 0.104874/255 mean
error; both photographs recover the added rotations. Printed-page prepared CER
is 0.3690%, 0.4025% and 0.5032% for original, −4.2° and +6.7° inputs. All raw,
deskew-only and whitening text remains retained. Whitening slightly worsens the
already readable original, so it remains an explicit reviewed operation. The
later `fe0e279` run also passes with [separate retained evidence](tests/results/ocr-phone-photo/camera-fe0/artifact-identity.json).
Its preserved full-frame identity PNG independently matches every decoded RGB
byte of the original photograph, closing the original artifact-retention gap.
This does not qualify a new physical capture workflow or historical recognition.

## Windows document path boundary — 9 November 2026

Owner lane: `feat/ocr-windows-unicode-paths`, based on frozen renderer candidate
`2111db64d845b4ef6a374da2a2f69c202f1d1ce7`; main `e4ee7193` is already an ancestor.
Enable the upstream Windows UTF-8 filename adapters in the actual production
image loader/writer and their standalone OCR harness. This is a file-I/O boundary
repair, preserving image math, inference defaults, releases and model aliases.
The [Windows protocol](docs/ocr-windows-paths.md) executes production translation
units, exact ASCII/Unicode pixel and patch comparisons, four independently read
PDFs and a historical ANSI negative control. The combined immutable
`9c44a69` source passes the [actual hosted Windows job](tests/results/ocr-render/windows-9c44a69.json):
21 production, 18 standalone and nine historical checks, plus independent
four-PDF text, geometry and exact-pixel checks. No full desktop/model claim
follows from this file-I/O qualification.

## Phone-photo geometry — 9 November 2026

Owner lane: `feat/ocr-photo-preprocessing`, based on
`0b84869ba81e3ddd67605b54ab2a71312e9bd131`, paired with CrispSorter's
`feat/ocr-document-studio` application lane. Preserve the immutable app
dependency and existing inference defaults. Two independent opt-in paths cover
true projective OCR-region rectification and bounded-resolution deskew analysis;
the final deskew rotation keeps the source pixel resolution.

Local independent analytic geometry, 24 corner orders, disabled-gate byte and
malformed-input controls pass. The paired five-case synthetic camera/skew/shadow
panel passes actual downstream OCR CER/WER after applying the existing background
whitening to shadowed deskew outputs. Keep the initial deskew-only failure receipt;
rotation alone can worsen OCR on unevenly lit photos. See [the measured protocol](docs/ocr-phone-photo.md).

The dedicated hosted native run
[42577017175](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42577017175)
at head `03a862a4` passed actual geometry, ASan/UBSan and the five text cases;
its original images/report and summary receipt remain preserved.

Continuation merges main `e4ee71937a68f1ff9d28f4d7cdbd66bda68ba05a` and adds
explicit length-checked photo C APIs plus `CrispScanPhoto` Rust ownership.
These opt-in calls expose measured correction, manual rotation and labelled
projective corners without changing a process-global environment variable.
The original inference gates remain independent. New public C/Rust controls and
actual downstream-text arms are wired into the same hosted workflow; their
execution passed in [42590335637](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42590335637)
at the tree of `fde19180`. The [review receipt](tests/results/ocr-phone-photo/hosted-contract-review-fde19180.json)
retains the complete text report, explicit API/blank controls and three Rust
wrapper results. The app must pair matching native code and Rust bindings.

Pending: rerun after workflow failure-propagation hardening, representative real phone captures,
every native recognition model, and a separate decision on default promotion.
No new model, alias, release or dependency pin.

## Mobile Rust prebuilt closure — 9 November 2026

Owner lane: `feat/ocr-photo-preprocessing`, paired with CrispSorter's mobile
OCR source work. The previous Rust build script always linked a shared library
and could select host build output when Cargo targeted a phone. The explicit
target policy now accepts a complete iOS merged archive with its platform
frameworks and a verified Android shared-library closure. Mobile and other
cross targets require an explicit `CRISPEMBED_SYS_LIB_DIR`; native desktop
discovery/fallback remains unchanged. See [the contract](docs/rust-mobile-prebuilt.md).

Hosted run [42590335633](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42590335633)
passes six pure policy and four actual build-script configuration controls at
the tree of `fde19180`; reports are retained in the [review receipt](tests/results/ocr-phone-photo/hosted-contract-review-fde19180.json).
Pending: rerun after workflow failure-propagation hardening, same-source iOS/Android producer and actual
Rust/application cross links, packaging and device execution. Configuration
placeholder files do not qualify native binaries. This lane changes no release,
model, inference default or existing immutable consumer pin.

## App-owned model provisioning metadata — 9 November 2026

Owner lane: `feat/ocr-photo-preprocessing`, paired with the mobile consumer.
Additive fixed-v1 C metadata and owned Rust accessors expose exact registered
URLs, filenames, optional SHA-256 pins, license requirements and companions.
They perform no cache access, networking, license acceptance or global mutation.
This supports an app-owned mobile installer while preserving the legacy resolver.
See [the API and installer contract](docs/model-download-metadata.md).

Initial hosted run [42590335645](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42590335645)
passes four Rust wrapper controls but its C and sanitizer processes abort on an
incorrect HTTPS-only assumption for existing local-only entries. Its green
status was masked by a pipeline without pipefail. The original failed log and
empty reports remain in the [review receipt](tests/results/ocr-phone-photo/hosted-contract-review-fde19180.json).
Correct the local-only test contract and propagate piped failures in all three
focused workflows. Pending: corrected hosted C/sanitizer/wrapper results and the consumer's pinned streaming/atomic install,
cancellation/recovery, mobile linking and device execution gates. No URL, pin,
registry model, release or inference default is changed.

## Reviewed PDF conformance — 9 November 2026

Owner lane: `feat/ocr-reviewed-pdf-conformance`, based on `f2a0fec94` including
the external metadata-test formatting correction. Add opt-in Unicode 17 bidi
layout and genuine PDF/A-2b resources without changing legacy C structures or
inference defaults. The explicit per-renderer bidi switch keeps the original
rejecting path available; PDF/A remains an explicit export request.

Implemented source: pinned Apache-2.0 SheenBidi, embedded generated sRGB output
intent, synchronized XMP, PDF file IDs, native/Rust options, and independent
artifact/negative-control gates. The original `87357610` run failed extraction
and crashed before conformance validation; its [exact receipt](tests/results/ocr-render/baseline-87357610.json)
is preserved. `feat/ocr-reviewed-pdf-readers` isolates the corrected reader
checks; `feat/ocr-reviewed-pdf-limits` adds whole-document memory/page ceilings
without moving the queued reader source. Final combined-source qualification
is pending; limits are not a native scale-performance claim.

Current writer lane: `feat/ocr-pdf-stream-writer` at `2111db64`. The source
adds a checked synchronous C/Rust sink, 64 KiB slices, a caller-selected
4 KiB..2 GiB ceiling and progressive object emission. Its public capability
mask is `47`; bidi bit `16` stays withheld while exact extraction/search
failures remain. LTR uses scalar ToUnicode without redundant replacement text.
Source-bound writer qualification includes partial-output limits, original
I/O errors, cancellation, short/zero writes, panic containment, real files,
independent image/text/page checks and a >128 MiB export under a 256 MiB cap.
The [source-bound receipt](tests/results/ocr-render/writer-2111db6.json) now
records native 70/70, Rust 9/9, thirteen archival positives and both negative
controls. The real 138,448,604-byte, 11-page file preserves text/pixels/pages;
its measured time/RSS are fixture-specific. The overall gate fails five
PDFium supplementary searches and the retained Poppler single-page density
stress case. Strict bidi at the same source is MuPDF 11/11, pypdf 11/11,
Poppler CLI 2/11 and PDFium 1/11, so bit16 remains withheld.

Qualified native component source: `9c44a69cad0d949e26a200e2bda1ccd58e3f9b8a`
combines panic-payload containment, the Windows UTF-8 image-path fix and the
external clean-exit test updates. Its [writer component job](tests/results/ocr-render/writer-9c44a69.json)
passes 70 C checks, 11 artifact methods, ten production Rust contracts, the
explicit large-file case, thirteen archival positives and both rejecting
controls. All 65,542 scalars survive the two-page subset transition. Its
separate strict supplementary-search/extreme-density job retains every
original assertion and the independent producer control; this is not a
whole-workflow or universal-reader pass. The app owns atomic publication and
final paired native/mobile execution.

The final [reader-limit diagnostic](tests/results/ocr-render/reader-limits-9c44a69.json)
completes with six unchanged strict failures and the same full-scalar search
failure in a valid independent-producer PDF. Exact copied Unicode survives
both producers. Poppler's unchanged single-page control yields the exact first
50,000 of 65,542 scalars. Preserve these failed controls alongside the passing
writer/archive and two-page subset checks.

The [84-output reflected-axis matrix](tests/results/ocr-render/strategies-9cc9e10.json)
passes all pixel, text-bound and archival checks, but no representation passes
every logical extraction/search case. Negative text advances and document-wide
reading direction do not close mixed-script reader differences. Bidi bit16
remains withheld. Preserve valid logical text and the exact failed reader
outputs. The consumer uses capability preflight and reviewed text alternatives;
further speculative native representations are paused.

Preserved reader evidence: `f06ea90` exercises PDFium after repairing the
harness; `ef8ab9a` fixes MuPDF's 32-scalar boundary but exposes inherited
direction in a following LTR run. Both pass native 59/59, veraPDF 16/16 and
two damaged controls while failing reader assertions. The separate
`feat/ocr-pdf-reader-strategies` / `feat/ocr-pdf-reader-contiguous` diagnostics
compare exact run/scalar Unicode, replacement text and visual paint order
without reversing logical mappings or altering qualifying native sources.
Their reports retain PDFium wrapper/core versions, flags, binary hashes,
character lists and search results. See the precise
[reader receipts](tests/results/ocr-render/readers-ef8ab9a.json).

Acceptance requires unchanged page pixels/sizes, logical mixed-direction copy
and search, combining marks, independent veraPDF 2b compliance and deliberately
invalid controls rejected. Exact extracted strings and validator failures are
retained, including failed attempts. See [the API and validation contract](docs/ocr-reviewed-pdf.md).
No release asset or consumer production pin is changed by this lane.

## OCR review workspace integration — 8 November 2026

The separate [CPU BF16 free-generation lane](docs/lighton4b-bf16-freegen.md)
completed an experimental Kaggle capture at exact source
`07543dcc80ebcecad644815d9397be2570a51dd4`. Corrected hosted41993030552
first passed5 synthetic methods and actual official-processor preparation; the
[preflight receipt](tests/results/qwen35-ocr/lightonocr3-4b-bf16-preflight.json)
preserves initial41992437849's missing-torchvision failure. The subsequent
[actual capture and review](tests/results/qwen35-ocr/lightonocr3-4b-bf16-cpu-capture-review.json)
verify the full original checkpoint/tokenizer, BF16 parameter census, 177 original
forward calls and 177 generated IDs ending in EOS. It recorded 9,908,559,872-byte
process peak RSS and 19,794,493,440-byte worker cgroup peak; the latter includes
file cache and other worker memory. The 177 score objects remain remote; their
names were enumerated and the first/last independently read back. The remaining
175 were not independently downloaded. The separate 22GiB BF16 admission does not
alter F32's 40GiB/48GiB guards, hard capture default, v1/v2 producer admissions
or the 256-token cap. The output is a French figure-style description of the form;
verbatim transcription quality, observer-off replay, F32 equivalence and all
native/quantized comparisons remain open. Scores are official generation scores,
not independently observed raw logits.

The separate [document-v2 packaging/admission contract](docs/lighton4b-document-v2.md)
maps970 base plus67 fields per generated position into authenticated stage ranges
and supports bounded lazy remote consumption through the unchanged Ref comparer.
Actual hosted initial41981531300 and bounded41981959660 each pass all5 methods;
independent review verifies all7 source hashes, exact1037-stage synthetic remote
consumption and independent decoded negatives. The [receipt](tests/results/qwen35-ocr/lightonocr3-4b-document-v2-controls.json)
closes only packaging/consumer mechanics. Actual producer lists, execution and large-retention
admissions stay empty/false; v1, hard capture default and40GiB/48GiB guards stay
unchanged. No actual original forward or original-output readiness is claimed.

Owner lane: `feature/ocr-production-workspace`, based on
`20d271f56ab948aa9347d1b1644a508a08bf9c7c`, paired with the same feature branch in
[CrispSorter](https://github.com/CrispStrobe/CrispSorter/tree/feature/ocr-production-workspace).
Expose the existing orchestrator's rich results through an additive, versioned
JSON review snapshot: region and character confidence provenance, reading order,
layout, tables, formulas, language, stage metrics and explicit coordinate-space
validity. Keep existing C structs and inference/default behavior unchanged.

Acceptance: model-free serialization and geometry-policy tests; C declaration,
Rust/Python/Dart clients and CLI/HTTP access; hosted native and binding builds.
The application can continue using its immutable native release with reduced
diagnostics; consuming the new accessor requires a matching library and binding.
Do not mix arbitrary native headers and released binaries or infer model-quality
qualification from metadata tests. Release assets and publication are separate.

Implemented: additive C accessor; safe Rust and optional Python/Dart methods;
explicit CLI/HTTP review response; coordinate/score provenance and model-free
serialization tests. Standalone C++ contract and four Python copy/availability
tests pass. The schema and consumer contract are documented in
[docs/ocr-review-snapshot.md](docs/ocr-review-snapshot.md).
Optional language identification, truecasing and punctuation stages now report
compiled/configured/loaded availability separately, with explicit missing-stage
warnings. The extended model-free serializer test passes. Hosted formatting and
environment inventory passed at the preceding source; final-source native and
binding checks remain required.
Export hardening in progress: native PDF now decodes PNG/JPEG to RGB, embeds
an original metric font with Unicode maps, constructs complete page/xref trees,
and scales images/text together to caller-supplied physical sizes. The checked
Rust API preserves actionable errors; unsupported archival mode produces no
file. ALTO no longer truncates long corrected text and XML control characters
are replaced safely. Local independent-reader tests pass for 125 pages, five
raster encodings, supplementary Unicode, 11.9 KB corrected paragraphs, long
XML and failure cases. The dedicated `OCR export artifacts` workflow retains
actual files and a validation receipt. Right-to-left scripts and directional
controls now fail explicitly for PDF until a complete bidi implementation is
qualified; hOCR/ALTO/text remain lossless. A 65542-scalar case checks font subsets
with three independent readers, avoiding surrogate-valued CIDs that one reader
misdecoded. Text-only PDFs stay ASCII-safe for legacy string callers. Final
source and hosted native integration checks remain required.

Remaining: hosted native/C API lifecycle and binding build validation. The
legacy engine interface cannot distinguish a blank page from several failures;
the snapshot explicitly labels this uncertainty rather than fabricating success.

The user requires LightOn4B Q4 quality at least comparable to the measured
llama.cpp Q4_K_M baseline before shipping a Q4 model. The existing plain Q4,
custom mixed recipes and weighted experiments are unqualified; keep their gates
default-off and do not publish, register, or use them as an app release. The
[pinned independent baseline](docs/lighton4b-independent-llama-baseline.md)
uses the same frozen form, table and Arabic inputs, with Q4_K_M form CER/WER
189/656 and 46/90, table 315/607 and 88/106 (capped), and Arabic 0/12 and 0/2.
On those diagnostics compare complete decoded text, EOS/cap, CER and WER against
the identical BF16 reference and the upstream outcome; record both wins and
losses. These are not human transcription accuracy. Require additional fresh,
representative OCR cases before any broader quality or release decision. Preserve
the distinction between plain Q4_K, llama.cpp Q4_K_M and each explicit custom
recipe; Q6 or F16/BF16 tensors may be used where measured and declared. The user
selects the BF16 original reference: an F32 model/reference is not a prerequisite.
Use Kaggle rather than GitHub-hosted runners for this work.

The bounded default-off `qwen35_lighton4b_text.h` component maps only the exact
426 text tensors from immutable LightOn4B source
`b71010f095dc3735de7ee6b9969bff8f8f50b39a`: 32 layers, full-attention and
16-key/32-value-head recurrent geometry, tied head and strict shape/type/identity
ownership. It leaves the old mapper, source closures and format-5 admission
unchanged. Hosted `tools/ci-heavy/lighton4b_text_owner.py` must compare all owner
identities against the independently captured original checkpoint header and
reject per-tensor shape/type/contiguity/missing/alias drift, with no payload
allocation. Actual [hosted41929343665](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41929343665)
at `291b0a171` passes all3,498 controls; independent review verifies426 unique
original rows,249 matrices/177 protected tensors and the exact control census.
The [repaired hosted41930138239](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41930138239)
also passes3498 owner and36 Python protocol/closure controls after clean-exit,
formatting and synthetic historical-fixture corrections; original source guards
remain unchanged and every initial PR failure is retained in HISTORY. Final-source
CI at `2d36eeb94` now passes all13 selected workflows, including actual Build
aggregate41930954667; the [receipt](tests/results/qwen35-ocr/lightonocr3-4b-text-owner-ci.json)
closes the initial source-CI follow-up without changing historical guards.
This is metadata ownership only. Vision mapping, actual composed
decoder dispatch/cache behavior, bounded full-vocabulary projection, original
intermediates/decoded outputs, tokenizer and public inference remain separate
gates; no native model support or quality claim follows.

Bounded LightOn4B conversion work adds the hosted portable quantizer builder
`tools/ci-heavy/lighton4b_quantizer_build.sh` and source-pinned
`tools/ci-heavy/lighton4b_convert_quant.py`. The latter retains 723-tensor
reader/finite/hash/type and protected-vision checks separately from the converter's
historical false roundtrip flag. Initial source is `295fc0ec9`; original model
revision remains `b71010f095dc3735de7ee6b9969bff8f8f50b39a`.
The actual CPU conversion, Q8/Q4 tensor audits, experimental upload and independent
empty-cache worker readback are complete, as recorded in [the review](tests/results/qwen35-ocr/lightonocr3-4b-kaggle-conversion-review.json).
Experimental format-5 native inference now runs; initial Q8 and Q4_K comparisons
fail the score tolerance and Q4_K differs at the first decoded token. No native
quality, model alias or runtime release follows.

Only open or active work lives here; completed runs move to [HISTORY](HISTORY.md) with their
receipts, measured numbers go to [PERFORMANCE](PERFORMANCE.md). Start with
[the 3 November handoff](docs/handoff-2026-11-03.md) and
[current state](docs/current-state-and-next-steps.md). Branches named below are merged
into `main` unless the row says otherwise; start new work from `origin/main`.

**LightOn4B composed-vision follow-up:** [independent source review](docs/lighton4b-composed-control-independent-review.md) covers tools-only `b98567cfd`: four composed protocol controls and seven component controls passed, and production-source identity and driver hash were checked. The prior composed observed form was worse than source-fed vision; an actual-stage-admitted paired decode is being prepared by the existing lane. The component receipt and payloads were not independently read for this review. Preserve the negative baseline and independently verify those artifacts, the new decoded output and all predeclared gates before any qualification or default change.

**MoEdern Q4 Python consumer follow-up:** [Run 42403821795](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42403821795) tested source `e88b54c471612cd8cc56778c71345b000529e166` and passed both published experimental aliases through the real Python client and CLI, with fresh-cache SHA and offline alias checks. All IDs, masks and expansion positions matched across six frozen cases per model; selected-vector maximum absolute differences were below 5e-10, and one MaxSim pair agreed within 1e-6. The full [receipt](tests/results/moedern-q4-python-consumer-42403821795.json) preserves per-case data. [First run 42392530566](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42392530566) built the library but stopped before client inference because NumPy was missing; the passing retry installed it. This bounded client check is not SciFact, original-quality or GPU qualification.
**Experimental alias consumer continuation (7 November):** [PR #173](https://github.com/CrispStrobe/CrispEmbed/pull/173) covers the registered experimental MoEdern, UltraBERT, Josev, MiniCPM, Unlimited and GOT aliases through the real CLI with pinned full-file SHA, fresh-cache/offline/path identity and gate-off controls. Complete small reports, exact source hashes and workflow links are preserved in [the consumer receipts](tests/results/experimental-alias-consumers-2026-11-07.json). MoEdern 27M/115M (`71d3c4a2e`, ARM) passed six frozen cases and the independent MaxSim checks: top-1 agreed 3/3 for each, minimum token cosine 0.968685/0.986780 and maximum absolute vector difference 0.0628191/0.0425641; 115M swaps the second and third documents on one query. Its [first run](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42376527148) failed before inference due to an incorrect F32 test gate and [the next](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42382529704) due to missing NumPy; neither is a model result. UltraBERT (`eec0ee63b`, x86) passed a three-text 768-dimensional smoke. Josev (`03749fa85`, ARM) passed four typed-request/cache/gate checks per profile, while Q8 and Q4 typed JSON matched only 1/4 and 0/4 originals, with maximum numeric errors 0.0093 and 0.0413. MiniCPM and GOT (ARM) and Unlimited (x86) each produced the expected fox text with a 32-token cap, identical offline/direct-path outputs and the expected gate-off diagnostics; Unlimited includes layout markup and box coordinates in its output. Two model-free controls at `f0837d3db` verify that empty OCR despite exit zero fails and gate rejection must include the engine diagnostic; the earlier hosted gate stderr was independently checked against those controls. These are bounded consumer tests, not EOS, original/F16 OCR quality, SciFact, GPU or broad retrieval qualification; existing negative evidence and experimental gates remain.

**LightOn4B observed table/Arabic report review:** [independent report review](docs/lighton4b-composed-calibration-independent-review.md) preserves worker source `a03412aeb`, raw report SHA and filtered [receipt](tests/results/lighton4b-composed-calibration-review-2026-11-07.json). Source-feature and pixels-only arms match merged bytes, complete recorded rows/stages, IDs and EOS for both cases. Arabic meets its upstream frozen floor; the table misses it by one character edit (349 versus 348), with 97 word edits in both. Actual raw payloads were not independently rehashed. Keep both vision gates default off and preserve the negative; held-out and broader quality qualification remain.

LightOn4B reference dependency repair is isolated on
`fix/lighton4b-reference-dependencies-20261104`, based on PR143 head
`52caee899795a724b9e7e1e59a3e0d641af65586`. Original
[41920791609](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41920791609)
failed during installation because `tokenizers==0.23.0` was unavailable, before
meta construction or inference. Transformers 5.5.4 declares `tokenizers>=0.22.0,<=0.23.0`;
the separate repair pins available 0.22.2 and retains pip resolution and check evidence.
Initial repair [41923465295](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41923465295)
failed its model-free control because the runtime version guard still named 0.23.0;
no reference job ran. Both pins now agree at `52275dd1f` and the independently
dispatched [41923599391](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41923599391)
passed meta construction and pip check but failed all four synthetic cases: 6/208
stages failed, first at `full_prefix.delta.output` in each case; all named native
controls passed. Maximum absolute errors there were 0.00025432, 0.00334059,
0.00379243 and 0.00447881, against original maxima 0.0132631, 0.0190049,
0.00751887 and 0.00889725 respectively. Two final-state comparisons also fail
(maximum errors 0.02074295 and 0.03019165). Small-report extraction
[41924176587](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41924176587)
retains the reviewed reports; the large original artifact remains remote. Diagnose
the full-prefix recurrence and frozen inputs before changing thresholds or gates.
Conversion, GGUF readback, native full-model inference and decoded quality remain open.

LightOn4B conversion continuation: the portable quantizer built on hosted CI
[41926516321](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41926516321)
is recorded in [its build receipt](tests/results/qwen35-ocr/lightonocr3-4b-quantizer-build.json).
The audited conversion runner is `94ad7bda378ac285f03fda28dcb97d29cb496418`;
its source differs from the build only in the conversion runner. The first Kaggle
CPU attempt failed before model download because a GitHub credential was absent
from the mounted input. The second embedded the independently verified public
quantizer, passed network/source/quantizer checks, and failed creating a Python
venv before model download. Preserve both negative outputs. A third CPU attempt
uses `venv --without-pip` and the worker's pip targeting that interpreter; its
uploaded script SHA-256 is
`537c57badbe9f11a12225f09ab97d64a76a42e05cca49149281b03d739fe1767`.
The third attempt completed conversion and all declared tensor audits, followed by
[experimental upload and worker readback](https://huggingface.co/cstr/LightOnOCR-3-4B-GGUF-experimental-6b9dfe91eaa2/tree/a7ec2e54103165a96b8bb6dc3478a2887edd7459).
The [complete per-tensor audit](tests/results/qwen35-ocr/lightonocr3-4b-conversion-tensor-audit.json)
preserves the original converter's false roundtrip field as distinct from its
independent readback. Python startup reported a missing `wrapt` in `sitecustomize`;
execution continued and `pip check` reported no broken requirements. The user
explicitly selects the captured BF16 original reference; an F32 reference is
not a prerequisite. Continue with Q8_0 and Q4_K native teacher-forced scores,
independent free decoding and `crispembed-diff`, then evaluate changes on distinct
calibration and held-out documents. Full-document parity and decoded quality
have not been established.

The actual BF16 original preprocessing replay [41999219551](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41999219551)
matches all 860,160 pixel values and the `[1,20,28]` grid bit-for-bit; the
tokenizer replay [41999152372](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41999152372)
matches all 154 prompt IDs/modalities and decodes all 177 original IDs exactly.
The first native Q8/Q4 smoke attempts stopped before inference on a tokenizer
profile mismatch; corrected smokes [41999580781](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41999580781)
and [41999584163](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41999584163)
ran native vision and decoder inference at `fd150b98f488a6884a6e8d8127e7dfb263cab237`.
Q8's first two tokens `[27,17251]` match the BF16 original; Q4_K's
`[20353,29]` decode to `<table>` rather than the original `<figure` prefix.
The independently executed `crispembed-diff` first-score comparisons for
[Q8](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42001979476) and
[Q4_K](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42001983230)
both fail the numerical budget at position zero, over 248,320 finite values.
Q8 maximum/mean/RMS absolute errors are 0.568259001/0.108710214/0.130495042,
with cosine 0.99846971; Q4_K errors are 2.49422884/0.466762543/0.571912766,
with cosine 0.976987541. These compare the BF16 generation score against native
scores, not independently captured original raw logits. Full teacher-forced and
independent free-generation panels are running in
[Q8](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42001328483) and
[Q4_K](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42001333207)
completed 177 teacher-forced rows and independent decoding. Q8 generated 160
tokens with EOS, diverging at token 9 from the original 177-token output; raw
reference-text character error rate was 0.2134. Q4_K generated 256 tokens without
EOS, producing a truncated table; raw reference-text character error rate was
0.8277. These are fidelity to the original model's generated text, not OCR
accuracy against human ground truth. The first full-score jobs failed before
comparison due to a missing standalone reader in the consolidated branch.
After repair, the [Q8](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42012564139)
and [Q4_K](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42012559942)
replays each compared all 177 rows of 248,320 finite scores; all rows failed
the strict budget. Q8 maximum absolute error was 2.93674088 and minimum row
cosine 0.958800077; Q4_K maximum was 11.067977 and minimum cosine 0.666163504.
A separate BF16 prefill capture localizes the earliest stage.
That capture's first score is byte-identical to the earlier BF16 capture, and
[the hosted stage comparison](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42002886215)
finds the earliest native divergence in vision patch projection: maximum
absolute error 0.0126757622, RMS 0.000805617467, cosine 0.9999986088, against
original absolute maximum 4.3125. Native Q8 and Q4_K arrays are byte-identical
through the vision path and decoder prefill input; their first recipe-specific
difference occurs at decoder layer 0. The original uses BF16 vision arithmetic
where this native path uses F32, so arithmetic attribution and any candidate
correction require separate checks. Component agreement alone is not decoded
quality evidence.
The separate Q8/Q4 bounded
vocabulary projection passed [41996887406](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41996887406).

Three separately gated owner preparations are available as draft PRs: [vision
PR144](https://github.com/CrispStrobe/CrispEmbed/pull/144), [text PR145](https://github.com/CrispStrobe/CrispEmbed/pull/145)
and stacked [combined PR146](https://github.com/CrispStrobe/CrispEmbed/pull/146).
The combined owner passes [5,281 metadata controls and 36 protocol checks](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41973787198)
at `8ea8f4d03`; its initial gate-expectation failure is retained in its branch.
These are borrowed tensor ownership controls, not an admitted 723-tensor GGUF
context or a composed image/decoder path. Preserve the original source guards,
wire actual format-5 ownership and the grouped heads, cache, vocabulary projection
and tokenizer, then capture the pinned original before native comparisons.

The separate [GGUF inspection PR147](https://github.com/CrispStrobe/CrispEmbed/pull/147)
checks a metadata-owning format-5 context without enabling recognition. Its
[actual published-header run](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41975926521)
verified all 723 names/shapes/types/offsets and 34 metadata fields. Three HTTP
range responses fetched 12,582,912 bytes, including 2,571,936 weight bytes that
were discarded; only the 10,010,976-byte header was retained and the native
inspector read no weight payload. This header run did not rehash the whole file
or tensors; the distinct completed worker readback above supplies that evidence.

The separately gated [linear decoder block PR148](https://github.com/CrispStrobe/CrispEmbed/pull/148)
passed 33 synthetic original/native stage comparisons and 52 native controls in
[41976928016](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41976928016).
The earliest difference was prefill input norm, max absolute error 3.57628e-7
versus original max magnitude 1.42996; the largest block error was 2.86103e-6.
Final hidden max errors were 1.90735e-6 for prefill/full-prefix and 1.31131e-6
for cached decode. These are F32 one-block synthetic data, not checkpoint,
logit or decoded-output evidence. Full-attention integration, decoder composition, caches, vocabulary projection
and original document capture remain open.

The separate [full-attention block PR149](https://github.com/CrispStrobe/CrispEmbed/pull/149)
passed 51 synthetic F32 original/native stage pairs and 72 native controls in
[41977890812](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41977890812)
at `9f64a417a`. The first input-norm max absolute error was 3.57628e-7 against
original max magnitude 1.42996; the worst activation error was 5.72205e-6 against
magnitude 4.79096. Final hidden errors were at most 3.75510e-6. These are
one-block synthetic data, not full-decoder, checkpoint or decoded-quality proof.

The separate [32-layer synthetic decoder composition PR150](https://github.com/CrispStrobe/CrispEmbed/pull/150)
is **negative**: [41979168300](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41979168300)
passed 290/291 stage pairs and all 347 native controls; `prefill.cache.21.recurrent`
failed the unchanged minimum row cosine with 0.999980919 and max absolute error
1.04774e-7 versus original max magnitude 0.0127161. A retained-input block-only
[attribution](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41980636649)
passed on matched inputs and reproduced the failure in the original block using
the retained native input, identifying upstream input drift as the cause at that
boundary. No threshold or runtime change follows. Preserve the original negative
and continue tracing prior layers before decoder qualification or decoded claims.

The [earlier-layer attribution](https://github.com/CrispStrobe/CrispEmbed/pull/151)
used retained inputs in [41981848201](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41981848201).
At the first observed amplification, layer 1, input RMS already differed by
2.38419e-6 against original max magnitude 3.45225. Dense projections on exact
matching inputs still differed by 2.15e-6–2.50e-6; using the original gate/up
values reduced the activation difference to 2.38419e-7. The specific kernel or
reduction-order cause remains unknown. Preserve all original budgets and the
negative 290/291 full-decoder result.

The retained-input [dense projection trace](https://github.com/CrispStrobe/CrispEmbed/pull/152)
observed two native llamafile calls with exact operands in
[41984176263](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41984176263).
All 18,432 native outputs match the eight-lane fused reconstruction exactly;
the first original/native difference is 4.76837e-7 and the largest is 2.14577e-6.
The initial trace did not observe the shared-library route and remains retained.
Torch's internal GEMM order is unobserved, so no disabling-FMA correction or
decoder-parity claim follows. The original full-decoder result remains negative.

The separate [document protocol and harness](https://github.com/CrispStrobe/CrispEmbed/blob/958ff9fd8b386e6f3faaae92b6322a519200cc9a/docs/lighton4b-document-parity-v1.json)
freezes one public-domain form, empty prompt, cap256 and all-position full-vocabulary
comparison. The initial and hardened synthetic controls passed at
[41974416327](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41974416327)
and [41974795749](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41974795749).
Its predicted 560 patches and 140 image tokens are not observed processor outputs;
both original and native producer admissions remain empty. Original generated-position
final-norm/cache and full-logit capture, plus composed native format-5 context,
tokenizer, cache and projection, are required before running it on the model.
Current Kaggle GPU quota
was exhausted on 5 November; the service reported its next refresh for
7 November 2026. Re-query before scheduling; do not start a non-GPU job on GPU.

The separately source-bound [original generated-position adapter](https://github.com/CrispStrobe/CrispEmbed/blob/d6896b154b6705881b8005ed455e443d5b5d1597/docs/lighton4b-original-adapter-v1.md)
passed five synthetic controls in [41976285821](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41976285821).
Its capture remains hard-disabled pending an independently reviewed large-shard
transport; document-v1's 2 GiB archive limit and empty producer admissions remain
unchanged. Its conservative 40 GiB RAM/48 GiB disk bounds reject the observed
32 GB Kaggle worker. A lower-memory sequential capture would require its own
implementation, measured peak and original-trace equivalence, not relaxed guards.
No original model forward was run by these controls.

For a smaller first reference, the separate BF16 CPU free-generation protocol
at source `07543dcc80ebcecad644815d9397be2570a51dd4` uses the official original
model with BF16 parameters, one `generate()` call, the frozen form/empty prompt
and the unchanged 256-token cap. It retains all generated full-vocabulary
scores but not per-layer cache snapshots or the F32 legacy trace dictionary.
The first processor-only hosted attempt [41992437849](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41992437849)
failed before checkpoint acquisition because Torchvision was absent. The
corrected [41993030552](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41993030552)
passed synthetic controls and verified the official processor's actual 560-patch,
1×20×28 grid and 154-token input without model weights or a forward. A CPU-only
Kaggle capture completed with bootstrap SHA-256
`c370b097a45c2d8158343fa1a3a3c510f9bea3b84912565e896b5ded37fd93f6`;
the [review](https://github.com/CrispStrobe/CrispEmbed/blob/26fe41e35/tests/results/qwen35-ocr/lightonocr3-4b-bf16-cpu-capture-review.json)
records 177 tokens, EOS, 567.890 seconds generation, 9.228 GiB process peak RSS
and 18.435 GiB worker cgroup peak (including file cache and other worker memory).
All 177 official generation-score objects remain remotely; their names were
enumerated and only first/last rows independently downloaded and verified.
The observed output was a French figure-style description of the form, not a
demonstrated transcription. This is a BF16 reference, not the F32 intermediate
reference, observer-off proof or a native/quantized parity result.

The separately versioned [sharded transport](https://github.com/CrispStrobe/CrispEmbed/blob/f99b5b618cdf8438f29a655790993a6aef95e8cd/docs/lighton4b-original-sharded-transport-v1.md)
passed initial and hardened fixture controls in [41977694403](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41977694403)
and [41977934618](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41977934618).
These check immutable multipart upload, independent cold restoration and failure
handling against a hosted HTTP fixture. A subsequent [tiny provider test](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41979390868)
and independent cold readback verified four parts and 68 reconstructed files,
preserving all existing destination files. [The reviewed receipt](https://github.com/CrispStrobe/CrispEmbed/blob/2e904e5856dacb7bd5e0c87046fc9e6f5eaddb53/tests/results/qwen35-ocr/lightonocr3-4b-real-provider-transport.json)
contains only public-safe fingerprints. This is point-in-time evidence for a
13,239-byte fixture, not large-capture or long-term retention qualification;
capture remains disabled and the old document-v1 archive limit remains intact.
Full cold restore needs source size plus one part and 1 GiB free, potentially on
a separate host from the original capture.

The distinct [document-v2 consumer](https://github.com/CrispStrobe/CrispEmbed/blob/dcb7bacf69efe5661700fff2e18542e5f7a9c6a1/docs/lighton4b-document-v2.md)
uses verified remote parts and one bounded stage pair at a time. Initial and
hardened synthetic controls passed in [41981531300](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41981531300)
and [41981959660](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41981959660).
They exercise 1,037 synthetic stages and decoded mismatch rejection, not actual
model output or large-scale retention. Original/native producer admissions,
capture hard-off and original resource bounds remain unchanged. Real producer
admission, full-scale storage/hardware proof and original/native execution remain
necessary before any quality comparison or model qualification.
| Lane | State | Next action | Done when |
|---|---|---|---|
| OCR model gaps / LightOnOCR-3-4B (`feat/ocr-next-models-20261104`, [PR143](https://github.com/CrispStrobe/CrispEmbed/pull/143)) | Main `17c96639`/PR141 evidence is integrated; all seven workflows pass at `91b24764`. Explicit converter has 16 passing export controls at `aa661568` (333 total); its inline workflow-contract regression is repaired. [Default-off grouped-head APIs and pinned original/meta protocols](docs/lightonocr3-4b.md#default-off-grouped-head-component-and-hosted-reference) are implemented | Review hosted meta construction, 208 original/native component stages and cache controls, plus combined regression CI. Then add bounded vocabulary projection and explicit larger-model ownership | Native support remains false until complete original/native F32/F16 and document evidence, followed by separate precision/publication gates |
| Q4_K_MIX publications (MiniCPM-OCR, Unlimited-OCR-2, MoEdern 27M/115M, Josev, UltraBERT) | Recipes and receipts on main. TeleOCR and MinerU Q4_K_MIX are already published and registered (`teleocr-q4_k-mix`, `mineru25-pro-q4_k-mix`, PR #116); the rest are not | Coordinator dispatches the cosine-gated publication per model (sections below); Josev needs a quantized branch in `josev_publish.py`, MoEdern needs SciFact/client panels first | Hub upload, empty-cache readback, registry alias with SHA-256 |
| Experimental quantized publications (7 Nov owner decision) | Closed: all published, read back from an empty cache and registered with pinned SHA-256 `-experimental` aliases; quality tables in [docs/quantized-models.md](docs/quantized-models.md) and HISTORY 7 November | Downstream consumer receipts for the new aliases (UltraBERT, MoEdern, Josev, MiniCPM/Unlimited Q4_K_MIX, GOT-OCR2 Q4_K; GOT-OCR2 Q8_0/mix done 8 Nov, see HISTORY); SciFact/client panels for MoEdern Q4 | Consumer receipts; no promotion out of experimental without new quality evidence |
| `env_gate.h` false/off/no lockstep | CrispEmbed [PR163](https://github.com/CrispStrobe/CrispEmbed/pull/163) merged the companion update and tests | Recheck sibling sync when either header changes | Identical headers, tests in CI, sibling sync green |
| Server load control (PR124) | Merged, gates default-off | Live A/B with a real GGUF; concurrent latency; chat-route parity | Receipts per item in the section below |
| Reranker residual (~0.2 logits) | Pair layout/truncation fixed (PR122) | Fix the stage-diff harness, Spearman/top-k instead of exact argsort | Attributed or accepted |
| CUDA / Metal audit follow-ups | Matrices in `docs/gpu-support-matrix.md` | One gated GPU path or A/B at a time | Measured A/B before any default flip |
| Ovis, Josev, MoEdern, UltraBERT, LFM2.5, EmbeddingGemma precision | See the 29 October table below | One bounded protocol at a time | Per-row gates in that table |
| Releases / pub.dev / app pin | v0.17.15 published, pub.dev unqualified; CrispSorter 0.17.15 pin proposed in [CrispSorter27](https://github.com/CrispStrobe/CrispSorter/pull/27). Kaggle CPU consumer receipt (9 Nov 2026): fresh hash-verified install, library load, embedding, `posformer-crohme` OCR refused without consent and succeeding with it, all passing on both pins; embeddings and OCR text identical to 0.17.12. Pre-existing gap: app consent does not satisfy the native `CRISPEMBED_ACCEPT_LICENSE` gate | Awaiting owner merge of CrispSorter PR 27; app CI re-run after GitHub download 504s | Release procedure in the pub.dev section |
| OXR-1.0 quantized + GPU | German divergence attributed ([A/B receipt](tests/results/oxr/kaggle-cpu-act-ab/report.json), Kaggle CPU, `012f1e11`): with opt-in `CRISPEMBED_OXR_DECODE_F32_ACT=1` both published Q8_0 and Q4_K-head moved the German first divergence vs F16 from 55 to 209 (identical IDs), remainder shared Q8_0 LLM weights. 19 Dec portable mixed-recipe follow-up on main `6759193f3` + ggml `772cf744` ([receipt](tests/results/oxr/mixed-quality-20261219.json), [details](docs/oxr-mixed-quality.md)): published Q8_0 first diverges at 55, published Q4_K-head at 98; six Q8_0/Q4_K-sized mixed recipes stayed non-exact (LM-head/last-layer protection insufficient). An unpublished `f16layers_q8head_lmhead_f16` recipe (all LLM layers F16, LM head F16, Q8_0 embed/vte/visual head, 2,468.3 MiB, SHA-256 `f87eccfae509461028ae51fd80d1c8bf0276b2b597cff2f14f980b48173486b7`) is 5/5 token/text/EOS exact vs original IDs; stage prefill logits cos min 0.9999389 vs F16. Direct F32-source repeat at `97f07dd78` authenticated the pinned checkpoint, converted it to F32 and reproduced all 752 tensor payloads byte-identically (tensor-data SHA-256 `e0422173a5715397dcd01fe5a921edc3003b11bd055180fb7d885da4e4f24119`; whole-file SHA differs only by source metadata), with 5/5 exact token/text/EOS and prefill cosines >= 0.999939 vs F16 ([report](tests/results/oxr/f32-source-97f07dd7.json), [conversion](tests/results/oxr/f32-conversion-20261219.json)). Round-3 screen at `54af5a0ff` tested eight partial F16-layer subsets and Q6_K/Q5_K/IQ4_NL visual heads on German; all diverged (35/55; IQ4_NL 214), so no smaller exact recipe was found ([report](tests/results/oxr/mixed-quality-round3-54af5a0ff.json)). Q4_K visual head still flips German token 55 even with F16 LLM layers | Owner decision only; keep INT8/Q4_K defaults unchanged (F32-act gate remains 3-4x slower). Next bounded follow-up: full precision-acceptance scoring, CUDA/Metal parity and latency; targeted minimal-layer search only if a smaller exact recipe is needed | Done: divergence attributed, exact smaller-than-F16 mixed recipe found (5/5), F32 payload equality confirmed, and partial-layer/visual-head screens negative; Q8_0/Q4_K-sized recipes remain 4/5, no publication/default change |
| OXR native document route / D-FINE | [Run 42359526030](tests/results/oxr/native-doc-42359526030-v2.json) passes all five cases with 0.01 px bbox tolerance; strict bbox equality remains false | Profile the encoder; preserve comparator-v2 and strict results | Profile receipt and any performance action independently validated |
| MinerU2.5-Pro full native doc route | Owner decision 7 Nov 2026: default-on for F16/F32 (8/8 identical, 41251475795), opt-in only for quantized GGUFs (Q8/Q4 6/8); default-gate rerun 42370991098 8/8 identical | Image-bearing-table fixture with the real model | Fixture receipt |
| Marker-style pipeline / TeleOCR / real-page benchmarks | Gold corpus frozen: [`docs/ocr-gold-corpus-v1.json`](docs/ocr-gold-corpus-v1.json) (57 licensed pages, blocks/types/order/tables, derived vs manual provenance; [guide](docs/ocr-gold-corpus.md)); scorer `tools/ocr-gold-corpus/layout_score.py` | See "OCR gold corpus lanes" below | Per-engine CER/WER + block F1/IoU/type/tau/table-F1 receipts on the corpus |
| Model-weight licences in apps | Registry/cards/gates corrected; CrispSorter PR20 at0af4c34 adds fail-closed OCR consent, typed Gemma terms, real0.17.12 pin and image backfill. Its reported Metal-feature cargo check passes; PR18 remains draft | Review/integrate [CrispSorter20](https://github.com/CrispStrobe/CrispSorter/pull/20) alongside18; retain Windows-helper/live-OCR gaps. Check CrispCalc consent separately. No vendor/app pin upgrade | Downstream acknowledgement PRs merged and actual consumer checks recorded. Before the load check refuses by default: the browser build needs a way to accept (it exports no `crispembed_accept_model_license`), and the browser demo has to ask |
| **Release v0.17.15** | **Published 5 November 2026** from `d28ca2ea4`; full candidate gates and all 16 native/WASM assets verified | Fresh downstream consumer checks and owner-controlled pin updates; package publication separate | Consumer upgrades reviewed against immutable 0.17.15 artifacts |
| CI selection after PR #134 | Merged; docs/evidence-only pushes run nothing, so the main head may have no Build run | Before tagging: `gh workflow run build.yml --ref main` (and build-wasm, build-wasm-embed, rust-crates, inpaint-cli); confirm the dynamic desktop matrix in build.yml evaluates on hosted runners | One full green Build on the main head |
| Failing main workflows owned by the integration session | Recorded as non-release-blocking on 4 November 2026 (HISTORY): `MoEdern real padded Q4_K diagnostic` stops at authenticated input preparation (run 41587641989), and `Layer0 attention op-by-op same-input replay v1` is a manual experiment with no main run | Re-run only if the authenticated inputs are authorized; otherwise no release action | Recorded; re-run or leave closed |
| Embedder/tokenizer residuals (CUDA audit, PR #115/#122) | Fixed: SPM space collapse, XLM-R pair layout, 512 truncation | `xlmr-ner-hrl` GGUF has no Unigram scores (reconvert with scores); `paraphrase-multilingual` native truncates at 512, original at 128 (honour `max_seq_length`); Ettin reranker unchecked (tokenizer needs transformers 5) | Each matches the original on the 77-text panel |
| EasyOCR residuals (PR #100/#110) | x86 line drops fixed; Python-parity work merged | `scan_page_pd` page output differs between Apple arm64 and x86/CUDA (first diverging region/stage); remaining punctuation/spacing differences vs Python EasyOCR on low-confidence lines | Attributed and fixed, or documented as a float-order tie |
| MI-GAN256 Metal/Q4_K | Metal F32/F16/Q8_0 pass; Q4_K fails (masked 0.81); GPU default off | Q4_K probes with sensitive layers at Q8_0 (`CRISPEMBED_QUANTIZE_MIGAN_Q8`); flip to the padded-K Metal path only after measuring delivery-5 CPU kernels on Apple CPU | Q4_K ≥ 0.94 masked or declined; A/B before any default flip |
| Big-LaMa (research only) | Weights' rights unclear; kept on `feat/issue71-lama-research`, private Hub copy only | Deferred (owner, 9 Nov): wait for the upstream answer on the existing weight-licence issue in the LaMa repo; no further work until then | Licence clarified (then publish) or lane closed |
| Ovis 2048 / final-integrated source | 1024 default; 2048 has six composed final-norm numeric failures with exact text | Same-input attribution (section "Ovis 2048-patch") | Attributed; or 2048 stays unqualified |

## OCR gold corpus lanes — 7 November 2026

The corpus unblocks the Marker, TeleOCR and real-page lanes. Exact next steps:

1. Review the derived annotations of the 37 new pages against their pinned scans (types,
   order, table cells); turn corrections into `manual` ops in
   `tools/ocr-gold-corpus/candidates.json`, rebuild (`build_corpus.py fetch`), rerun
   `tools/ci-heavy/ocr_gold_corpus.sh` and commit its reviewed artifact as a new version.
2. Marker lane: add a `--corpus docs/ocr-gold-corpus-v1.json` mode to the Marker validation
   driver that exports per-page blocks (bbox, type, text, table HTML, order) from the
   `crisp_marker` document JSON renderer and runs `layout_score.py` plus the CER/WER
   scorer; one hosted CPU run with `CRISPEMBED_MARKER=1`, receipts under
   `tests/results/marker/gold-v1/`.
3. TeleOCR lane: same export from the TeleOCR parser output (published F16), receipts under
   `tests/results/teleocr/gold-v1/`; quantized arms only after F16.
4. Real-page benchmark lane: extend `tools/kaggle/ocr-real-scans/kernel.py` to read the v1
   corpus (same sha256 gate), score text with `score.py` and layout with `layout_score.py`
   for engines that emit blocks (MinerU full route, Marker, PP-Structure), with paired
   timing spans; CPU sessions within the shared Kaggle capacity.
5. Corpus gaps: more list/figure pages and French Fraktur-free degraded scans; CORD stays
   partial (no header/address annotation).

## PP-OCRv6 detector empty/shape handling — issue #164

Owner lane: `fix/ppocrv6-det-issue164-20261106`, based on `a892ae982`.
The default detector intentionally falls back to scalar when the graph returns
no boxes, and permanently rejects dimensions other than its first attempted
shape. The existing recognizer acceptance flag does not govern the detector.

Implement independent default-off empty-result and bounded one-shape rebuild
options, retain the CPU fallback and compare mode, and preserve resident weight
ownership. Unit checks cover gate decisions, invalid/nonfinite maps and failed
shape retries. Live acceptance requires real medium F16 detector/recognizer,
empty and text frames, repeated and alternating sizes, default/zero/opt-in and
scalar controls, probability and intermediate absolute errors/magnitudes, box
geometry, decoded text, timing, and backend/source/model hashes. Run CPU on hosted
CI and actual CUDA on authorized GPU resources; preserve initial failures. Metal
and a representative low-contrast/real-video corpus remain separate unless run.
No new default or model qualification follows from a speed measurement.

Hosted CPU initial evidence: [run 42222784039](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42222784039), source `f2dac783fd28d30c012d3ff3e96b30c75cc790e2`, with the complete model hashes, input hashes, decoded text, geometry, timings, stage magnitudes and absolute errors in [the receipt](tests/results/ppocrv6/issue164-cpu-initial.json). The six inputs produced 0/2/0/2/2/0 boxes, with identical decoded text and at least 0.90 box IoU against scalar for all seven modes. Independent opt-ins and literal-zero controls passed; A→B→A rebuilt four graphs with both gates, compared with one under the default. The largest observed stage-0 absolute difference was 0.000244, and the largest probability difference was 0.001073. These are bounded native CPU graph-versus-scalar results, not a PaddleX or corpus qualification. Timings are single runs and are not a controlled benchmark.

The actual HTTP server route also passed on [hosted CPU run 42224790355](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42224790355), source `8922548d6f058bcce739810edff99b036e8b3b3a`; [the server receipt](tests/results/ppocrv6/issue164-cpu-server.json) preserves all six responses and graph acceptance/build counts. Both settings returned 0/2/0/2/2/0 regions and the same decoded text; the default built one graph and both opt-ins built four. A real CUDA T4 execution at source `26e2e3d7e2bb069e4d279bacd01284b1c46f3726` passed the same seven modes and the actual HTTP server default/both A/B; [the CUDA receipt](tests/results/ppocrv6/issue164-cuda.json) preserves source and model hashes, all outputs, geometry and numerical comparisons. All modes returned 0/2/0/2/2/0 boxes with exact decoded text and at least 0.90 box IoU versus scalar. The largest stage-0 absolute difference was 0.00000906; the largest final probability difference was 0.00001115. These are bounded CUDA-versus-scalar results, not a corpus or original-framework qualification. Do not promote either gate by default. Retain the initial CPU receipt.

## Post-release v0.17.15 — 5 November 2026

[Native/WASM v0.17.15](https://github.com/CrispStrobe/CrispEmbed/releases/tag/v0.17.15)
is published from `d28ca2ea43a95934d673d1a54177fdf721614ade` after all full
candidate gates. All 16 assets and seven full hosted native readbacks are verified
in [the receipt](tests/results/releases/v0.17.15.json); completed sources/runs and
limits are in HISTORY. Draft PRs #155/#157 were explicitly excluded from this release
and remain unmerged with their owners. Preserve the tag and source receipts.

Remaining work is downstream consumer qualification and owner-controlled app pin
updates; the application still pins 0.17.12. PyPI/pub.dev publication stays separate
and disabled. Do not infer new model or precision qualification from a release
build. Keep LightOn3 correction gates off unless explicitly enabled, and retain
all prior capped/negative OCR evidence. The current release notes remain in
[RELEASE_NOTES_v0.17.15.md](RELEASE_NOTES_v0.17.15.md); eight older tracked snapshots
were removed while GitHub release bodies and Git history preserve their content.

## Regression review and OCR continuation — 4 November 2026

The [current executable qualification continuation](docs/ocr-qualification-2026-11-04.md)
records reviewed evidence, exact live run IDs, preservation and remaining acceptance
gates. It supersedes historical queued/dispatch language. Heavy execution stays
hosted. Merged PR141 includes source-correct, default-off LightOn3 vision
epsilon/CPU-cache corrections; development0.17.15 is unreleased, published assets remain0.17.14.

A bounded review against main `9c790c81a` found that
`tests/test_moedern_q8_profile.py` passes7/8 controls and rejects its old source
closure: `src/moedern_family_engine.cpp` expected
`e3c95c082a3e8ca4325829dcb2d153664ea017c6eb583a486392df013ca4fc9e`,
current SHA256 `410c27ea7179b346debbabf5257d5b0fc159f026d0f8c7b4274520e3e3641cf3`.
Later mixed-Q4 source `ff1b8bbaf` changed that file. Preserve the frozen protocol
`docs/moedern-q8-f32-critical-v1.json` and its historical evidence. This is a
current-source qualification gap, not evidence of an F32/Q8 inference regression.
Before reusing this harness on current main, review the complete source delta,
declare a separate versioned closure/driver and run hosted authored profile,
operator, storage and gate controls, then original/native vectors, retrieval and
public consumers as required by the model lane. Do not simply replace its hash
or weaken the frozen guard. The base13 MoEdern controls,51 UltraBERT controls,
13 Josev controls (one additional test skipped) and18 main-health controls pass.
These checks and green ordinary CI do not establish all-model numerical parity.

PR141's compilation/regression milestone is complete: all10 ordinary workflows
at**ddb666997** pass, including actual macOS/iOS/native/mobile/WASM/Rust builds,
35 selected checks and294 model-free controls in26 suites. Three declared skips
remain explicit in [the receipt](tests/results/ocr-benchmark-expansion/source-ci-ddb666997.json).
Earlier Apple capacity cancellations and the M1 pressure stop remain in HISTORY;
no further M1 work is needed for compilation. This is bounded regression evidence,
not every-model/Apple-inference quality or a runtime release.

### LightOn4B retained synthetic recurrence replay — 4 November 2026

The [retained-only replay receipt](docs/lighton4b-retained-gdn-replay.md) closes a
test-harness state-reset defect from negative41923599391, without a new original
forward. Corrected41924863763 and independent small-report review41925188488
pass all208 original stage comparisons (52 per case), including full-prefix
output/state and an explicit cleared-cache-null control. Maximum absolute error
is3.397465e-6; minimum row cosine0.999999945275. All checkpoint/export/quality/
alias flags remain false. Preserve the original negative and its frozen arrays;
full-width native ownership, vocabulary logits and decoded checkpoint/EOS parity
remain separate acceptance gates. Temporary review-only workflow wiring is removed.

### Current bounded OCR execution and completion gates

See the [reviewed reports and repairs](docs/ocr-benchmark-expansion.md#reviewed-retained-reports-and-further-repairs)
for exact source commits, artifacts, initial failures and error magnitudes.

| Lane | Current evidence / job | Exact next action and completion gate |
|---|---|---|
| MinerU2605 artifact/public-consumer qualification | Complete8-case panel:32 numerical arms pass,28 decodes exact; F32/F16 all8 exact. Q8/Q4 differ on the2 layout cases. [Complete review](tests/results/mineru2605/aligned-panel-20261104/eight-case-review.json) | All10 raw ZIPs now have verified90d preservation through2 February2027; retain quantized layout negatives. Before any publication finish required task quality/public surfaces, export standard GGUF metadata with per-tensor payload proof, empty-cache Hub readback and SHA-pinned consumers. No repeat panel or promotion from cosine alone |
| LightOn3-4B (`feat/ocr-next-models-20261104`, [PR143](https://github.com/CrispStrobe/CrispEmbed/pull/143)) | Source evidence and 16 export controls pass at `aa661568` (333 total). Five ordinary workflows stopped on one inline-command assertion; original step restored without weakening it. Separate grouped-head APIs, exact original-module/meta probes, 51 protocol/selector controls and hosted job are implemented; old equal-head bodies and source receipts remain unchanged | Run/review the original meta schema and four synthetic GDN cases: 208 stages, 106 named controls, independent native caches. Then bounded full-vocabulary projection; actual conversion/readback, full model ownership, original/native F32/F16 document evidence and publication remain separate |
| LightOn3-1B corrected-default decision | Full cache+epsilon41905258340 passes: all12 corrected outputs exact, worst cosine0.999999999771; strict432/1842 and8 caps remain. Epsilon-only negative preserved; both gates default-off; actual Apple compilation passes | After positive complete cache/decoded panel and actual Apple evidence, adopt/replay the paired CPU changes per [the separate default scope](docs/lighton3-pixtral-epsilon-ab-v1.md#subsequent-default-decision-is-separate): preserve old closures, literal0 old paths/legacy and default GPU isolation, new source controls and actual unset-vs-EPS1/KV1 output replay for all6 modes×2 formats. No new originals or capped-document/publication claims |
| LightOn3-1B EOS/document scope | Current six request modes use cap128;8/12 original outputs are capped, even if corrected native IDs match | Freeze a separate licensed document/EOS protocol. The current `tests/lightonocr3_trace.cpp` and generation validation hard-limit256 tokens: stay within256 or version the harness/comparer with explicit memory/time bounds before a larger cap. Preserve128-token receipts and strict failures; require complete EOS-ended original/native outputs, full-position logits and independent plain generation before document claims |
| MinerU2605 quantized layout quality | Existing aligned recipe passes numerical bars but Q8 changes rotated box coordinates and Q4 changes5 region labels/14 ordinal records (max coordinate delta0.172) | Preserve original eight-case evaluation. Freeze a separate licensed calibration/held-out corpus; use Python dumps and native same-input intermediates/crispembed-diff to locate additional Q4-vs-Q8 error before choosing higher-precision down projections or vision roles. Record every retained tensor's type/payload hash, C-quantizer recipe, full-position logits and free structured outputs. New recipe requires independent held-out layout/EOS/quality/public-consumer evidence; do not fit on the frozen negative cases or replace their verdicts |
| Xiaomi0 | Metadata/frontend41870593556 passes exact pixels/patches; inference41871383235 at3a5a9a1dc passes all4 arms and exact IDs/text at the16-token cap | Bounded two-case integration complete. Preserve6 strict stage failures and capped outputs; freeze separate EOS/document and Q8/Q4 protocols before expanded precision/publication. External detector composition remains a separate experiment |
| LightOn3-0.8B | Extraction diagnoses1759 float-metric/probability differences; IDs/text/all other original fields exact; no native calls | Preserve the old guard failure. Implement/review the [exact retained-capture continuation](docs/lighton08-retained-native-continuation.md), authenticating all 905 arrays and old source/input/score identities; no blind original rerun or ignored-field broadening. Keep the first source result and all three-case requirements distinct |
| OvisOCR3 document task | Separate pinned Markdown task/source and cleanup audit exists; the old plain-OCR capped-page failure is preserved | Independent licensed input/gold, actual original task captures and distinct native task admission; upstream two-call Markdown/layout scores are not plain-OCR evidence |
| Nemotron frontend | Actual11/11 geometry/packing and9/9 negatives pass | Bounded milestone complete. Native resize/positions and neural backend remain separate work in the model document |

The original OCR source integration and first-batch dispatch record are archived
in [HISTORY](HISTORY.md#4-november-2026--original-ocr-source-integration-and-first-batch-snapshot).
PR138 is merged. Its old initial failures/queued statuses do not describe current
qualification; use the bounded execution table above and exact retained receipts.

LightOn4B work preserves the existing equal-head runtime and historical source guards.
The new primitive path is default-off through `core_env`; its hosted reference
executes pinned original functions and reports stage magnitudes and absolute
errors. Synthetic component agreement is not model or document qualification.
The exact larger-model converter and 24-layer precision recipe remain distinct
from the historical 12-layer recipe and from native/public admission.

## Release v0.17.14 — 4 November 2026

Owner decision: cut the next release once every PR is resolved and main is green. Nothing is
tagged until then.

Gate status (4 November 2026): **met**. The open-PR queue is empty (#135, #138 and #139 merged),
`main` at `2f1bbdb1` has all 16 workflows green including all 11 native build jobs, and the two
manual diagnostics are recorded non-release-blocking below and in HISTORY. Versions agree on
0.17.14; `tests/test_pubdev_release_gate.py` passes; the changelog entry and
[published release notes](https://github.com/CrispStrobe/CrispEmbed/releases/tag/v0.17.14)
record that release. Its old Markdown snapshot was later removed during cleanup.

1. **Gate.** `gh pr list --state open` is empty (or the owner excludes the rest). On the current
   main head, dispatch the full set because docs-only pushes no longer start Build (PR #134):
   `gh workflow run build.yml --ref main`, and likewise `build-wasm.yml`, `build-wasm-embed.yml`,
   `rust-crates.yml`, `inpaint-cli.yml`. All must be green. The two integration-session
   diagnostics in the index above must be green or recorded as non-blocking.
2. **Preflight.** VERSION, `flutter/crispembed/pubspec.yaml`, crate/package versions and
   `flutter/crispembed/CHANGELOG.md` agree on 0.17.14; run `python tests/test_pubdev_release_gate.py`
   (PR #91). Write `RELEASE_NOTES_vX.Y.Z.md` for the candidate; it and the
   changelog entry must list the default changes since 0.17.12 (EasyOCR LSTM state reset,
   GOT-OCR2 pipeline parity, SPM space collapse, XLM-R pair layout, position-table truncation,
   CLIP EOS keep, CUDA defaults for ESRGAN/InstructIR/PAN/Restormer/LightOnOCR, Metal defaults
   for TeleOCR/MinerU/OXR/D-FINE/heron, MiniCPM/Unlimited-OCR-2 speed defaults), each with its
   `=0` opt-out from `docs/environment-variables.md`.
3. **Tag** `v0.17.14` on the verified main head and push the tag; `release.yml` builds every
   platform. Check the "Verify bundled dylib set (macOS)" step (PR #128) and that the release
   carries `crispembed-macos-arm64.tar.gz`, `crispembed-ios-arm64.tar.gz` and the Android/Linux/
   Windows assets. The pub.dev publisher job stays disabled (PR #91 follow-ups).
4. **After.** Tell downstream apps to drop `CRISPEMBED_PREBUILT_VERSION`; Android builds from
   main fetch matching libraries again. App pin updates are separate owner decisions.

Published 4 November 2026 from `9c790c81` (tag `v0.17.14`): 16 assets, including every required
platform archive, both WASM bundles, the JS/WASM files and the CUDA/Vulkan extras. The macOS
archive was downloaded and inspected: `crispembed` and `crispembed-quantize` plus the dylibs are
present, install names are unversioned `@rpath/lib*.dylib`, and `libcrispembed.dylib` reports
current version 0.17.14. Only step 4 (downstream switch) is still open; the pub.dev publish job
stayed skipped because that package is not qualified (PR #91 follow-ups).

Operational note for the next cut: v0.17.15's tag push automatically started
`release.yml`, `release-wasm.yml` and preview Python wheels. Inspect exact tag/SHA
runs before dispatching anything; do not duplicate a healthy automatic build.
If a workflow genuinely did not start, dispatch it at the immutable tag ref
(`gh workflow run release.yml --ref vX.Y.Z`, or `gh workflow run release-wasm.yml
--ref vX.Y.Z -f tag=vX.Y.Z`). Attach the reviewed body with
`gh release edit vX.Y.Z --notes-file RELEASE_NOTES_vX.Y.Z.md` and verify it survives
uploads. Retry only failed transient upload jobs; never move/re-cut a public tag.

## Quantizer changes and the OCR quality contract

Since PR #108, any change to `tools/quantize.cpp` or the pinned Qwen3.5 sources fails the OCR
quality contract until it is recorded: run
`python tools/qwen35_source_pins.py --amend <file> --reason "<why the qwen35_ocr default output is unchanged>"`,
commit `tests/results/qwen35-ocr/source-pin-amendments.json`, and confirm with
`python tools/qwen35_source_pins.py --check`. Amend only with a true reason; if a default path
changed, report it instead. The repo pre-commit formatter rewrites files on commit, so run
`--check` again after committing.

## MiniCPM-OCR Q8_0 / Q4_K — 3 November 2026 (`perf/q4k-minicpm-ocr-20261103`)

Source: `docs/minicpm-ocr-q4k.md`. Final-logit cosine against the original model
(teacher-forced on the frozen IDs, every position, five cases, hosted CPU portable):
Q8_0 0.9998; `minicpm_q4k_v1` 0.9671 (971 MiB); `minicpm_q4k_min_v1` 0.9489 (902 MiB).

- Coordinator: the policy receipt `tests/results/minicpm-ocr/q4k-precision.json` is on main
  (PR131); dispatch the `Q4_K_MIX` publication (cosine gate). Done when the file is on the Hub,
  read back from an empty cache and registered with its SHA-256. (Q8_0 is already published as
  `minicpm-ocr-q8`.)
- F32 arm: closed by decision (3 November). Its stop was fixed in `8c8c8be6` and hosted
  parity is 5/5 on the F32 GGUF; an F32 cosine row adds nothing to the Q4_K publication gate,
  so the arm is not re-run (HISTORY 3 November).
- `para-en` diverges at token 54 in every 4-bit arm (box glyphs read as `×`
  instead of the original `x`/dropped). Representative real-page quality is still open.

## Server usage, load control and OpenAI-shaped OCR — 2 November 2026

Merged as PR124 (fold of 3 November). These are general server improvements. Every new
surface is default-off, except the accounting fix, which has an explicit
opt-out:

- `crispembed_last_prompt_tokens()` C API, plus observed `usage.prompt_tokens`
  on `/v1/embeddings` and `/api/embed` `prompt_eval_count`. These used to be
  hard-coded `0` and text count. `CRISPEMBED_SERVER_USAGE_TOKENS=0` restores
  the old values. LFM2/decision/UltraBERT report "not observed" (-1 → 0).
- `CRISPEMBED_SERVER_METRICS=1` → `GET /metrics` (Prometheus, crispembed_*
  series). "Running" means holding a model lock, counted by `counted_mutex`.
- `CRISPEMBED_SERVER_MAX_INFLIGHT=N` → 429 admission on POST instead of
  invisible queueing behind the model lock. `CRISPEMBED_SERVER_RETRY_AFTER`
  is optional.
- `CRISPEMBED_SERVER_OPENAI_CHAT=1` → `POST /v1/chat/completions` and
  `GET /v1/models` for the `--ocr` model. Each request takes one base64
  data-URL image, and anything the OCR model can't honour is rejected.
- Host test `test-server-load-control`, added to the Unix model-free CI step.

Local evidence. This used a synthetic random-weight 2-layer BERT GGUF, which
tests plumbing only and says nothing about quality:

- `prompt_tokens` 9 equals the `/tokens` id counts 4 + 5.
- `CRISPEMBED_SERVER_USAGE_TOKENS=0` gives 0, and the vectors are identical
  with the gate on and off.
- `MAX_INFLIGHT=2` with 24 concurrent clients: 2× 200, 22× 429, and the
  in-flight count scraped from `/metrics` peaks at 2.
- `RETRY_AFTER=2` sends the header.
- With the gates off: `/metrics` and `/v1/chat/completions` return 404, and
  12/12 requests return 200.
- The chat route was checked only for its 503 without `--ocr` and by host
  parser tests. No OCR model was available here.
- httplib caps `application/x-www-form-urlencoded` bodies at 8 KiB, and that is
  curl `-d`'s default content type. This predates the branch and is documented
  in the README.

Open, with no quality or throughput claim made yet:

- [ ] Live A/B with a real embedding GGUF: identical vectors with the gates on
      and off, and `prompt_tokens` equal to the `/tokens` id count.
- [ ] Measured latency/throughput under concurrent load, with and without
      `MAX_INFLIGHT` (p50/p95, 429 rate). Use hosted CI, not a shared host.
- [ ] `/v1/chat/completions` decoded-text parity with `/ocr/model` on the same
      image, prompt and cap, for one prompt-following VLM. OvisOCR2 is served
      through the orchestrator selector and is not reachable from this route.
- [ ] Prompt-token count for OCR. This needs an ABI accessor, and until it
      exists the route reports 0 instead of an estimate.
- [ ] Rust/Dart wrappers for `crispembed_last_prompt_tokens()`.

## Wiring and environment-variable audit — 2 November 2026

Reference: [docs/wiring-audit-20261102.md](docs/wiring-audit-20261102.md) and
[docs/environment-variables.md](docs/environment-variables.md). Mechanical fixes
(named stage ids 13/23 in every binding, `unlimited-ocr[2]` CLI/server aliases)
are merged. Open, scoped:

- [ ] CrispCalc: no engine-id selector; add catalog entries only after its app pin moves past
      0.17.12 (exact TODO in the wiring audit). CrispSorter PR #19 is merged (HISTORY).
- [ ] Optional, cross-repo: make `core_env::on`/`explicitly_off` treat `false`/`off`/`no`
      as off. This needs a matching edit to CrispASR's `src/core/env_gate.h` in the same
      change, because the Build sibling check requires the two copies to be code-identical.

## GOT-OCR2 Q4_K drift — 3 November 2026

F16-r2 (`got-ocr2-f16`, Hub `c0f1aa7b`) is token-exact against the original stepfun-ai pipeline
on fox/receipt_example/simple_form (run 41588457181; HISTORY 2–3 November). Open:
- The published Q4_K (`got-ocr2`) is not exact: receipt_example first divergence 83 (ratio
  0.8041), simple_form 20 (0.9679). Next: a mixed Q4_K recipe search against the exact F16
  pipeline (`tools/ci-heavy/got_ocr2_f16_republish.sh` compares IDs against the original).
  Done when a recipe is token-exact on all three cases or the drift is accepted by the owner.

## CUDA audit follow-ups — 2 November 2026

Source: `docs/gpu-support-matrix.md` §CUDA audit (branch `feat/cuda-audit`, Kaggle T4).

- EasyOCR x86 CPU dropped lines: **fixed in PR #100** (second BiLSTM layer's initial
  state never reset; see HISTORY 2 November). Still open: native page crops vs Python
  EasyOCR's own recognizer on the same crops agree on 1/2 (fox), 6/11 (scan_strip),
  21/36 (scan_page_pd) lines; every difference is punctuation/spacing on a low-confidence
  line, and the same on CUDA/Metal (pre-existing). Confidences differ too (fox line 2
  0.60 native vs 0.95 Python), which points at crop/resize preprocessing in
  `Reader.recognize` (e.g. `int()` vs `ceil()` resized width) rather than the recognizer,
  which matches Python per stage. Next: dump Python's per-crop recognizer input and diff
  `input_image` with test-easyocr-diff. Also: scan_page_pd's page output differs between
  the M1 (b3318ffa) and x86/CUDA (ad8d340b) on both the fixed and legacy paths, so it is
  not caused by this fix; attribute it (DBNet boxes vs recognizer).
- Below-bar artifacts: f2llm/CLIP/BGE-M3 heads repaired and republished (fix/below-bar-artifacts,
  [summary](tests/results/below-bar/SUMMARY.md)). GOT-OCR2 F16: root cause found (see below). Still open:
  - A CUDA re-run of the new files.
  - A ColBERT-qualifying Q4_K recipe for BGE-M3 (all tried mixes 0.37-0.60).
  - Metal A/B of `bge-m3-heads` (enc0-15 F16 mix, published `283645d8`; CPU 0.9911, CUDA 0.9922).
    0-13 and 0-17 each flip one ColBERT token ([summary](tests/results/below-bar/SUMMARY.md)).
- Pre-existing defects that are independent of the tokenizer switch
  ([A/B notes](tests/results/spm-collapse-ab/SUMMARY.md)):
  - Reranker parity after the PR122 fixes (truncation and XLM-R pair layout are done; HISTORY
    3 November). Open:
    - Attribute the remaining ~0.2 (Q8_0 files vs fp32 HF; expected quantization, unproven). The
      harness's per-layer stage diff came back empty for every model (`stage_diff_worst` None), so it needs a
      fix and a rerun, ideally also on the F16/F32 GGUFs.
    - The harness's ranking-order check (`order_equal`, exact argsort over 77 scores) is False for every
      model in both arms, including ms-marco. It is too strict to read; replace it with Spearman/top-k.
    - ettin-reranker-17m was not checked: its tokenizer needs transformers 5 (the harness error made run
      41588538331 red).
  - The xlmr-ner-hrl GGUF has no Unigram scores (12/76 texts tokenize like HF).
  - paraphrase-multilingual: native truncates at 512, sentence-transformers at 128.
- Stage-diff references that fail on both arms: PP-OCRv6 small rec fox ref, PAN, HAT.
- Not reached on CUDA: PP-LCNet, CRAFT, TexTeller/Pix2TeX, BERT-NER, LFM2.5-VL, LFM2
  encoder, Unlimited/DeepSeek-OCR2, Text-SR, SAFMN, face recognition, BiDirLM audio.
- GPU ports still open (CPU-only graphs): UltraBERT, MoEdern, Josev2B, PP-FormulaNet,
  MixTeX, HMER/BTTR/PosFormer, FLOVA; `wload` SR family (SwinIR/HAT/DAT/SCUNet/TBSRN/
  Text-SR/AdaIR) — the PAN/Restormer pattern (weights + sched on the GPU) gave 8-18x.
- Metal A/B of the new `CRISPEMBED_PAN_GPU` / `CRISPEMBED_RESTORMER_GPU` (CUDA-only
  defaults until measured there).

## Unlimited-OCR-2 Q4_K recipes — 3 November 2026 (perf/q4k-unlimited-ocr2-20261103)

Source: `docs/unlimited-ocr2-q4k-recipes.md`. Both named policies clear the Q4_K bar on
hosted CPU (portable) and CUDA T4. `Q4_K_MIX` (`unlimited_ocr2_q4k_shared8_v1`) was
[published and re-verified](tests/results/unlimited-ocr2/publication-42371027698.json)
in run 42371027698; review alias and consumer coverage separately.
- Resolved 19 December 2026: current-runtime recipe `q8sh16_vall16`
  (`unlimited_ocr2_q8_shared16_vision16_v1`) clears 0.9853 CPU / 0.9766 CUDA; the published
  F32-sourced Q8_0 was not re-scored or republished (see the 19 December sweep section).
- Metal arm not measured.

## Josev Q4_K sweep — 3 November 2026 (perf/q4k-josev-20261103)

Source: `docs/josev2b-q4k-sweep.md`. Portable hosted CPU, frozen original reference.
`josev_q4k_down8_v1` (2,952 MiB vs Q8_0 3,462) clears the Q4_K bar on head logits
(0.99739) and final norm (0.94911); Q8_0 clears 0.97 (0.99995/0.99944).

- Q8_0 and Q4_K_MIX were published experimentally and re-verified in run
  42371120858; [the receipt](tests/results/josev2b/publication-q4k.json) records
  exact bytes, hashes, precision limits and immutable readback.
- No Q4_K recipe is typed-JSON exact (0/4; argmax 4/4). Strict 0.002/0.99999 stage
  budgets stay failed diagnostics.
- CUDA: Josev's packed/composed runtime is CPU-only; a CUDA arm needs a backend path.

## TeleOCR / MinerU Q4_K-class recipes — 2 November 2026 (feat/qwen2vl-q4k-recipes)

Source: `docs/qwen2vl-q4k-recipes.md`. Winners clear the Q4_K bar on CPU, Metal and
CUDA; `Q4_K_MIX` variants were published and registered in PR116 with
`teleocr-q4_k-mix` and `mineru25-pro-q4_k-mix` aliases.
- Neither winner is token-exact free-running (TeleOCR table@35, three CJK characters;
  MinerU German masthead/"Infrafttreten" and a layout box coordinate). A token-exact
  Q4-class recipe would need more Q8_0 (MinerU `r4` keeps the same two divergences).
- TeleOCR decoder Q4_K remains out of reach (best whole-decoder 0.870 with imatrix);
  a larger, in-distribution calibration set for the opt-in imatrix path is untested.
- [x] Hosted CPU builds used `-march=native`: MinerU's CPU cosine moved by up to 0.015 with
  the runner ISA on identical bytes. Fixed on `fix/portable-qual-build`: heavy-cpu.yml
  `build_mode` (default `portable`) exports `CRISPEMBED_BUILD_MODE`, CMakeLists.txt maps
  `portable` to `GGML_NATIVE=OFF`/`CRISPEMBED_NATIVE=OFF`, and every run writes
  `build-mode.txt`. Receipts state the mode (docs/precision-acceptance.md). MinerU r2/r4 re-measured portable
  three times: 0.952109 / 0.970185, byte-identical cosine reports
  ([receipt](tests/results/portable-build/SUMMARY.md)). Open: TeleOCR winner in portable mode
  before its `Q4_K_MIX` publication; an Intel-runner portable run (all three landed on EPYC 9V45).
- 19 December hosted portable CPU screen (`8bcd5b40b`) of MinerU vision-higher Q4
  candidates plus `r4`: all clear 0.94 but decode 5-6/8 with `german@7` unchanged;
  `v6` adds `table@59`, and all move `layout-page` to @180. Vision precision is not
  the remaining divergence cause; no policy, alias, default or published file changed
  ([receipt](tests/results/qwen2vl-q4k/mineru-cpu-vision-higher-20261219/summary.md),
  [details](docs/qwen2vl-q4k-recipes.md)).

## Metal GPU audit follow-ups — 1 November 2026

Source: `docs/gpu-support-matrix.md` (branch `feat/metal-audit`).

- CUDA A/B (Kaggle) of `CRISPEMBED_ESRGAN_GPU=1` and `CRISPEMBED_DBNET_DECONV_MATMUL=1`
  (DBNet det is already GPU-default on CUDA; the deconv rewrite may speed it further).
- Not reached on Metal (no A/B yet): VLM lanes beyond the queued GOT/SmolDocling/H2OVL/
  LightOnOCR/Granite runs, GLM vision drift root cause, Surya, SAM2, GLiNER, LiLT,
  FireRedPunc/PCS, CLIP/ViT/CNN, BiDirLM, NAFNet, SMT/TrOMR/Transcoda, PP-FormulaNet-L.
- CPU-forced engines with ggml graphs that still need a gated GPU path: UltraBERT,
  EmbeddingGemma2 decision (needs a GPU form of its CPU custom GELU), MoEdern, Josev2B,
  Qwen3.5-OCR/Ovis, MiniCPM, PP-FormulaNet, MixTeX, HMER/BTTR/PosFormer, FLOVA,
  Restormer, the `wload` SR family (SwinIR/HAT/DAT/PAN/SCUNet/TBSRN/Text-SR/AdaIR).

# Older lanes (29 October wrap-up and earlier)

## TeleOCR / MinerU on Metal — follow-ups (1 November 2026)

- A/B `CRISPEMBED_QWEN2VL_METAL_SPLIT_K` (TeleOCR vision FFN-down 3420) and
  `CRISPEMBED_TELEOCR_REUSE_DECODE_GRAPH` on Metal before any default change.
- No Q4_K-decoder recipe meets the 0.94 final-output bar for either model on
  any device; search recipes (per-layer sensitivity, Q6_K/Q8_0 for the
  weakest matrices) rather than runtime changes. MinerU's passing
  "q4_k-dq8"/"q4_k-df16" were renamed `q8_0-all` / `q8_0-vision-f16-decoder` (no Q4_K tensor).
- CUDA F16/Q8_0 show prompt-row cosine 0.86-0.90 (CUDA half-precision
  activations; Metal fixed the analogous trap): check cuBLAS/MMQ precision.
- Merge the ggml branch `crispembed/metal-mul-mat-prec-hp` into the fork's
  main line before this branch merges.

## Issue 71 latent / MI-GAN512 qualification — 1 November 2026

Branch `feat/issue71-latent-qual` (five-engines c4bb1f93 + graphs delivery 4
06d75fb8). Not merged into feat/teleocr or main; nothing published or
registered. Status and numbers: [precision guide](docs/inpainting-precision.md),
HISTORY 1 November.

- MI-GAN512: F32 eager and graph pass the frozen 8-fixture panel; F16/Q8_0/Q4_K
  pass the owner cosine gate on all four execution arms. Live real-photo
  evaluation recorded. Open: representative subtitle/video quality, a reviewed
  author digest (only first-observed), publication decision.
- Moebius / PixelHacker: original CUDA captures exist (Kaggle T4; PixelHacker
  with the recorded torch 2.6.0 deviation). Eager F32 Moebius reproduces the
  original image (RGB max diff 1) but exceeds the strict 0.002 component budget
  on VAE moments and late UNet steps; keep that failure recorded and unchanged.
  Pending in hosted lanes: PixelHacker native, all graph arms after the pin
  fix, precision arms and live photos.
- Graph core (delivery 4): initializers and parameters are now pinned against
  gallocr reuse; graph controls pass on CPU (41302790327). CUDA/Metal graph
  qualification needs provisioned runners.
- Speed: the eager latent path takes 6–9 min per 512 image on 4 vCPU; graph is
  about 25% faster. Profile before any default change.
- HF private storage for the account is full; further private preservation
  needs the owner to free space or upgrade.

## Native Marker-style document pipeline — 31 October 2026

The requested implementation and bounded validation are complete on
`feat/marker-native`, preserving the completed TeleOCR
branch and merges `origin/main@b8cd249` before code changes. Marker source is
pinned to `71dd5fd7e51ab24f8624b6ba2fcb6014b4e40ed4` (2.1.0, Apache-2.0).
The requested GGUF/GGML route uses the existing native TeleOCR backend and a
C++ document pipeline. Current Surya checkpoint inference/parity is outside
this alternative backend: its separately restricted models are not downloaded.

- Native C ABI/orchestration, optional PDFium, layout/crop OCR, document
  processors/renderers, CLI, Python/Rust/Dart and HTTP are implemented. See
  [usage](docs/marker.md), [coverage](docs/marker-feature-coverage.md),
  [licenses](docs/marker-license.md) and [validation](docs/marker-validation.md).
- Final document/backend/C API/save panels pass 86/39/38/38 checks; public
  integration 112, compiled Rust/Dart 13/14, final ASAN/UBSAN 86 and actual
  Python packaging 26. The independent native/reference panel passes 86
  checks across eight PDFs/ten pages. Initial failures and corrections remain.
- Real model runs use a declared, tiny owned panel. Final-source F16/Q8_0/Q4_K
  recover the three-line image exactly; the initial F16 full panel also covers
  neural PDF layout with text reuse and a 4×3 table. Keep raw label errors and
  table-header semantics limitations visible. The separately declared final
  force-OCR PDF also matches authored text with embedded extraction bypassed.
  Seven mode/build/precision trials reuse three distinct inputs; complete
  per-build receipts remain in [the aggregate](tests/results/marker/summary.json).
- Keep `CRISPEMBED_MARKER` and `CRISPEMBED_TELEOCR` default-off. No model
  publication, registry alias, runtime release or numerical qualification change.
- Remaining qualification is representative multilingual/layout/reading-order
  quality, more than two columns, complex tables, large-document resource
  boundaries and non-Linux backends/consumers. This implementation does not
  claim the original Surya model behavior, Office/EPUB providers or hosted LLM
  processors. Upstream models retain their separate restrictions.
- Resource check before bounded work: idle host, CPU-only inference sequentially,
  no simultaneous model forwards. Reuse the frozen TeleOCR numerical evidence;
  this pipeline does not waive its failed strict intermediate gates.

## TeleOCR GGUF/GGML integration — 31 October 2026

The requested native implementation and bounded CPU validation are complete
on `feat/teleocr-ggml`, based on `15adb672f71f8470a23db1284dafa102515adae9`;
ggml remains pinned to `a06fc0bb46b73cc10011fc90ae4054aee8438aeb`. The complete
source delivery includes ggml, an applicable patch and retained evidence.
See [usage](docs/teleocr.md), [license audit](docs/teleocr-license.md),
[validation](docs/teleocr-validation.md) and the [matrix](tests/results/teleocr/summary.json).

- Sources: `XingChen-AGI/TeleOCR@b3f6a0c084db72f971e19a779d2fd8a6bc9e3b8d`
  and Apache-2.0 `rzafiamy/teleocr-rs@957cdbabe80e86d652c5fcc938ed7fbcf1eb2bbe`.
  The pinned HF model module has an explicit Apache source header. Official
  unlicensed document-client/postprocessor files were not directly translated.
- Converter checks 701 source tensors and writes 700; F32/F16 and protected
  Q8_0/Q4_K artifacts were actually converted and tested. C/Python/CLI/HTTP,
  stage 24, compiled Rust/Dart and the native-backed document parser are wired.
- All 24 CPU cases reach EOS with complete 75-stage coverage and valid
  confidences. F32/F16/Q8_0 each match six complete original sequences; Q4_K
  matches five and adds a trailing newline on code. Raw and normalized scores
  remain separate. Final loader guards pass 43 metadata/header cases and the
  rebuilt production CLI repeats the full 66-token text result exactly.
- **Strict numerical qualification remains false for every precision** under
  the unchanged 0.002 absolute / 0.99999 row-cosine gates. Preserve the initial
  failures, original references and current decoded results. The limited
  F32 ULP/propagation diagnosis does not waive the gates or explain all errors.
- Keep `CRISPEMBED_TELEOCR=1` default-off and CPU placement default. Next work is
  numerical qualification against the same frozen source, representative
  independent OCR/layout gold, then actual CUDA/Metal/Vulkan/mobile/WASM and
  resource-boundary qualification. Quantized raw differences must remain visible.
- Model publication, immutable registry aliases, release tags and downstream
  app changes remain separate. No runtime version or default is promoted here.

Unrelated portfolio work and downstream application pins remain with their
existing owners. Completed details are recorded in HISTORY and PERFORMANCE.

The 29 October [handoff](docs/handoff-2026-10-29.md) is superseded by
[the 3 November handoff](docs/handoff-2026-11-03.md); the older one keeps its dated
sources, job states, inputs, commands, limits and acceptance gates. Completed
results and superseded task claims are in [HISTORY](HISTORY.md); measurements
are in [PERFORMANCE](PERFORMANCE.md). The full previous plan is preserved in
[the dated archive](HISTORY.md#archived-roadmap-snapshot-29-october2026).

This is an open roadmap. No new portfolio release, default flip or quantized
qualification is claimed. Development VERSION is0.17.14; the application stays
on immutable0.17.12. Do not bump versions for this documentation handoff.

## pub.dev publication handoff (31 October 2026)

The published Flutter package is 0.16.1; the development package is 0.17.14.
The existing native release workflow uses `v<version>` tags, while the current
pub.dev trusted publisher uses `crispembed-v{{version}}` (administrator
confirmed). A normal native release tag therefore does not run that publisher.
Do not change the pub.dev setting until a replacement is qualified and merged.

[Draft PR #91](https://github.com/CrispStrobe/CrispEmbed/pull/91) proposes a
release preflight, but leaves the new publisher disabled and retains the old
publisher. It is not a completed publishing solution: the preflight checks
asset identity, not source qualification or consumer functionality, and GitHub
release assets may become public before it runs. The package changelog also lacks
the current development version. The draft Android version change needs an
actual Gradle consumer test, and existing cached libraries are not verified
against the requested version. Preserve the current publisher until replacement.

The draft's model-free preflight has seven hosted contract tests passing. A
[hosted Apple baseline](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41213168996)
using the already-published 0.16.1 package built a clean Flutter app for macOS
and iOS; the macOS build warned about arm64 libraries in its x86_64 link, and
the app did not call native symbols. This does not qualify the development
package, Apple FFI runtime, Android, Linux, Windows, OIDC, or publication.
Before a release, verify source-matched assets and fresh consumers, coordinate
the trusted tag pattern, update the changelog, and confirm the actual pub.dev
publication by registry readback. No version bump or publication is made by
this handoff.

## Immediate executable order

### Model weight licenses (31 October 2026)

[The registry audit](tests/results/licenses/registry-qwen-audit.json) found
five families labelled apache-2.0 whose weights inherit stricter Qwen terms:
`qwen2vl-3b`, `nanonets-ocr-s`, `uni-mumer-qwen2.5-vl-3b` and `teleocr-*`
(Qwen2.5-VL-3B: Qwen RESEARCH LICENSE, non-commercial) and `got-ocr2`
(Qwen1.5-0.5B decoder: Tongyi Qianwen RESEARCH LICENSE, non-commercial and no
use to improve other LLMs). Registry licenses, download acceptance, engine gates
(`CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE`, `CRISPEMBED_ACCEPT_TONGYI_QIANWEN_LICENSE`)
and the published cstr/* cards are corrected. Open: CrispSorter/CrispCalc must
not offer these models without the acknowledgement; Apache-2.0 replacements for
GOT's tasks are MinerU2.5-Pro, FireRed-OCR, Uni-MuMER-Qwen3-VL-2B and PaddleOCR-VL.


### OXR / D-FINE on Metal and precision recipes (feat/metal-oxr, 1 November 2026)

Done (receipts `tests/results/oxr/metal-m1/`, `tests/results/oxr-dfine/metal-m1/`, hosted
`tests/results/oxr*/hosted-413*`; details in docs/oxr.md "GPU: Metal" and docs/oxr-dfine.md):
OXR F16 on Metal token-exact 5/5 and now the Apple default for that recipe; D-FINE F32 on
Metal region-exact 5/5 (opt-in); ggml patch `GGML_METAL_PREC_F32_MM`; D-FINE F16 re-scored
(passes the owner bar); OXR Q8_0 with quantized large tables (1.93 GB, F16 vision) passes;
Q4_K-head mixed recipes pass; plain Q4_K LLM layers fail (table 0.896).

Open, in order:

1. Heron: done; GPU default now PREC_F32 + `_hp` (regions equal CPU 5/5). D-FINE is Metal by
   default on Apple (region-exact 5/5, 2.1-2.2x CPU).
2. OXR quantized: CPU `CRISPEMBED_OXR_DEQUANT_VISION=1` makes Q8_0-everything 5/5 token-exact
   (41340880860); Metal five-case A/B done (Q8_0-large and Q4_K-head: 4/5, logits cos >= 0.9995 vs
   Metal F16). Remaining German divergence comes from decode-step activation quantization
   (integer mat-vec on every backend); an opt-in F32-activation decode path is the next A/B.
   Publication decision for the qualifying recipes is the owner's (none made here).
3. OXR F32 on Metal (needs a local F32 conversion; volume was below its free-space floor).
4. CUDA: done on T4 (kernel v2): F16 5/5 token-exact with the new dense attention; Q8_0-large
   and Q4_K-head 4/5 (German 55/209), logits cos >= 0.998 vs CUDA F16. CUDA quantized products
   still quantize activations like the CPU; a CUDA analogue of the vision dequant gate is open.
5. Dense GPU decode copies the whole V cache per layer per token (permute+cont); a
   transposed-V cache would cut it. Flash is 1.85x faster on German but less close to CPU.

### OXR-1.0 native integration (31 October 2026)

The isolated `feat/oxr-1.0` worktree retains the earlier MinerU integration and
merges upstream `b8cd2497765f2fd8db0b9c713d952898bdd9b996`. The OXR model pin is
`c708407f9d2b4df658f2543d9132b62bb7221df4`; the document helper pin is
`c1a1dcb312ee9f691404f127785510453c0d9350`. A dedicated native graph, strict
converter, document adapter, public bindings, and original-reference qualification
tools are implemented behind `CRISPEMBED_OXR=1`. This is a separate source lane
under OXR's additional license terms, not an addition to the permissive-model
publication queue. [The guide](docs/oxr.md) records exact scope and commands.

Completed component evidence is in
[the implementation receipt](tests/results/oxr/implementation-validation.json).
Full library linking, the linked GGML contracts, checkpoint conversion/inference,
all 66 original/native stages, representative document metrics, same-host F32
speed, reusable-graph A/B, GPU/backends and Rust/Dart runtime checks remain open.
The supplied [hosted workflow](.github/workflows/oxr.yml) has not been dispatched.
Do not publish aliases, promote defaults or infer vLLM throughput from component
checks. The original D-FINE layout service remains separate; supplied regions
allow the adapter to avoid that service. The native D-FINE layout detector now
lives on `feat/oxr-dfine` (see below).

### OXR-1.0 D-FINE layout detector (feat/oxr-dfine, 1 November 2026)

Native `dfine` architecture of `layout_detect` ([docs/oxr-dfine.md](docs/oxr-dfine.md)),
gated by `CRISPEMBED_OXR=1` + `CRISPEMBED_ACCEPT_OXR_LICENSE=1`. Hosted run
41250159815: F32 OXR-selected regions match the original service on all five
pages (boxes <= 4.4e-4 px, scores <= 1.8e-4), preprocessing bit-exact, heron
byte-identical; stage budget 5e-3 fails in decoder layers 2-3 on receipt/german
(native closer to float64 than PyTorch FP32 on 55-56/56 stages); F16 rejected.
Open, in order:

1. Speed: native 1.44 s vs PyTorch 0.52 s per page (run 41251744740, 4 threads;
   2.6-2.7x). Opt-in dw-direct is 18% faster, same regions, one extra stage-budget
   failure; conv-direct is slower. Next: per-op profile of the encoder graph
   (im2col 3x3 convs, concat chains) before any default change; keep paths gated.
2. End-to-end `CrispOXR(layout_model=)` document output vs the service-backed
   pipeline on the same pages (JSON/Markdown), once the document-assembly lane lands.
3. Optional: `class_confidences`, GPU backend qualification, Rust/Dart runtime tests.
No publication, alias, merge into feat/teleocr, tag or default flip follows.

**Native OXR document route (`feat/oxr-native-doc`, `CRISPEMBED_OXR_NATIVE_DOC=1`, default off).**
The pinned helper's `process_pages`, minus the layout detector, is translated to C++
([guide](docs/oxr.md#native-c-document-route-experimental-crispembed_oxr_native_doc1)).
Local model-free parity on arm64 matches 2,801 helper checks and 60/60 scripted documents.
The only differences are arm64-wheel `INTER_AREA` pixels
([receipt](tests/results/oxr/native-doc-local-macos-arm64.json)). Open items:
hosted x86-64 helpers/replay/native parity on the five original-D-FINE cases
(`tools/ci-heavy/oxr_native_doc.sh`); Markdown-table output, table-image placeholders
and `asset_dir` (rejected, not ported); and plugging the native D-FINE provider
into `from_layout_detect` after `layout_detect::region` carries raw labels. Keep the route
default-off until hosted parity holds on every case.

The shared-operator audit additionally replaces MinerU-only QuickGELU's F16 LUT
with explicit F32 math. Its linked operator check and full-model replay remain
pending; the earlier MinerU component receipt retains its original source hashes.

### MinerU2.5-Pro-2604 integration (31 October 2026)

The isolated `feat/mineru25-pro-2604` source delivery adds the checkpoint
`opendatalab/MinerU2.5-Pro-2604-1.2B` at revision
`d3f5e08d073c21466bbabe21c71bb1e9c2e595da`. The implementation reuses the
Qwen2-VL GGML graph behind `CRISPEMBED_MINERU25_PRO=1`. Its converter,
preprocessing/token contracts, document adapter and qualification tools are
tracked in [the integration guide](docs/mineru25-pro.md). Model-backed
intermediate, decoded-quality and same-host speed gates must pass before this
path is qualified or receives a published model alias. No existing model default,
release version, application pin or remote model artifact is changed here.

Full native document route (`feat/mineru-native-doc`): C++ port of every
mineru-vl-utils branch behind `CRISPEMBED_MINERU25_PRO_FULL_DOC` (default on for F16/F32,
opt-in for quantized GGUFs since the 7 November owner decision),
composed from the layout/router/Marker-document components with an exact
upstream output profile. Weight-free parity is identical (see the guide).
Model-backed parity on hosted run 41251475795: 8/8 protocol cases identical.
Default decided (7 November; basic/Python routes kept). Next: add an
image-bearing-table fixture to exercise masking with the real model; token-glyph pixels in image-bearing tables and
cross-page table merge remain documented exceptions.


Choose one bounded lane. The source table and current remote states in the
handoff take precedence over historical commands.

1. (Closed 3 November: Unlimited 40868634374 superseded, Ultra 40871150002 reviewed; receipts
   and HISTORY 3 November.)
3. Independently review MoE real-router source81fa4e26, then execute its
   component-only replay using exact-v4 attached captures. No whole-model or
   original forward. Require own-byte controls before cross-input conclusions.
4. Implement Gemma's frozen live-snapshot/768-wide-adapter design0ee3fb674.
   It is **not executable**. Review the implementation, then activate only one
   18-ID probe/three native calls. Review actual live/late/pooled evidence before
   separately declaring any full145-stage/typed/Q4 retry.
5. Independently review Josev imatrix source208fbefe, register its workflow, then
   execute its fixed40-prefill development panel on a host satisfying14GiB
   RAM/64GiB disk. Do not silently lower its resource/source guards for Kaggle.
6. Complete the remaining precision/task/client gates below, then integrate
   reviewed opt-ins and qualify final runtime/assets/consumers. Each new model
   or arithmetic source needs its own reference/quality/consumer evidence.

## Unlimited-OCR-2 vision speed — 3 November 2026

The F32-vision default and its post-flip real-scan confirmation are done (HISTORY 3 November). Open:
- Speed: remaining time is prefill (38 s) and decode (~66 s) on the table page; the global
  1024 SAM view is the next vision target. `TILE_BATCH` stays off (~2%).

## Required Q8_0 and Q4_K coverage for new permissive models (29 October)

Use actual `crispembed-quantize`, original Python/ONNX dumps and actual
`crispembed-diff`. Keep critical tensor types/payload hashes, axes, compiler/
backend provenance, absolute/RMS errors, magnitudes, cosine and final task
outputs. Numerical and task verdicts are distinct; preserve negative flags.
[Measured critical-tensor evidence](docs/critical-tensor-precision-20261029.md)
explains why a generic exemption list is insufficient.

| Front | Current boundary | Remaining work and completion gate |
|---|---|---|
| Josev-2B |F32 composition227 stages/four typed requests is established; protected/single-projection quantization negatives are retained. Final-pair Q8 passes a limited decision screen but75 strict stages/full serialization remain negative. |Execute reviewed calibrated/uncalibrated final-pair Q4 experiment; keep292 critical F32/148 F16/2 Q4 and exact uncalibrated model continuity. Do not select/tune on NEW20. A separately declared independent task panel, actual six-client/public/error/recovery checks and immutable HF readback remain before publication. Q8 and Q4 qualification are both open. |
| MoEdern1.5M |Actual F32 capture localizes one near-boundary expert change; router weights already F32. Component-only replay source is ready, execution unreviewed. |Separate same-input operator rounding from upstream input effects; preserve exact-tie guards and all original matrices. Only then declare a gated correction, original-bound full5483-vector/300-query replay and Q8/Q4 retrieval/client panels. Keep explicit query/document roles and late-interaction semantics. |
| MoEdern27M/115M |Original token checks complete but exact-router-tie failures prevent full reference completion. Authored Q8/top-k tests are component evidence only. |Use source-backed routing semantics and bounded failed-row attribution before separately frozen original/full native controls. Preserve115M dilated-conv behavior. Validate actual20/20/52 padded Q4 and protected Q8 tensors, full retrieval and all public consumers; no component-to-model promotion. |
| UltraBERT |Frozen5483-row F32 control/300 rankings pass. Full 8-shard Q4 aggregate 40871150002 (`q4k-last-four-ffn`, portable) is complete: min embedding cosine 0.9779 clears the owner Q4_K bar (> 0.94); nDCG@10 -0.0018; strict v1 vector/top-1 (0.973) gates fail and stay recorded ([receipt](tests/results/ultrabert/remaining-q4-shards-v1-review.json)). |Q4_K: published and re-verified experimentally; keep .001 task-degradation/.99 top-one gates and strict vector flags separately. Q8 needs explicit metadata/type admission; standard-header normalization, public clients, independent activation and publication/readback remain open. Public pairs/F16/long-context/GPU/performance are distinct follow-ups. |
| Unlimited-OCR-2 |The last1 per-stage panel 40868634374 stopped after 1/4 Q4 cases on its disk-reserve preflight ([receipt](tests/results/unlimited-ocr2/last1-replay-v1-initial-failure.json)); superseded by the 3 November final-logit Q4_K recipe lane. |See "Unlimited-OCR-2 Q4_K recipes" and "Unlimited-OCR-2 Q8_0 on CUDA" above; no further per-stage panel. |
| MiniCPM-OCR |All30 decoded cases exact; vision130/180 pass,50 fail;96 crop parts unmapped. Q4 protects vision while generic Q8 quantizes it. |Declare decoder-only Q8 on the SAME186 decoder matrices; keep593 source-model exclusions byte-exact. Independently attribute earliest F32 vision differences with same inputs/weights and document unmapped crop limits. Preserve original23 plus added7 outputs; qualify all five cases/intermediates/clients before publication. No original corpus recapture or generic quantizer default change. |
| LFM2.5 masked230M |Published Q8/Q4/calibrated/mixed profiles exist, but mixed330 still changes one masked prediction. |Reuse immutable original/same-weight references; isolate remaining prediction-sensitive groups. Preserve attention/ShortConv/FFN-down high precision supported by actual ablations. Freeze independent task inputs before selection; extend quantized/GPU/client evidence separately. Do not confuse this with the350M retrieval model. |
| Typed EmbeddingGemma |Q8 approximation published; first new Q4 worker stops at F32 saved-stage/adapter failures. All five pooled F32 embeddings pass. |Implement/review design-only repair, three-call first probe, then separately activate full145/eight-typed/30-bank F32 barrier before unchanged broad/protected-input Q4 recipes. Q8 current-source replay and Rust/Dart model-backed paths remain open; old wrapper helpers hardcode F32. Independent task/GPU/performance/publication gates remain separate. |
| OvisOCR2/OvisOCR3 |Ovis2 F16 is published/consumer-verified. All existing Q8/plain/calibrated/mixed Q4 candidates are rejected. Ovis3 faithfully matches an original capped/poor-quality page. |Keep Ovis2 F16/alias; new precision selection needs fresh development protocol after completed same-weight attribution. Ovis3 needs a separate original-first task/evaluation protocol before quantization, alias or publication. Never raise caps/change prompt/gold to pass old quality gates. |

For each candidate: authenticate all declared inputs before model use, preserve
ordinary/observer/repeat and rejection/recovery controls, compare earliest actual
intermediates, and evaluate complete decoded/typed outputs or retrieval rankings.
Only a separately qualified candidate proceeds to all public surfaces, immutable
HF upload/empty-cache readback, registry pins and consumers. Stored files alone
are not qualification. Calibration is development-only; never invent reference
activations or waive historical budgets.

## Active Ovis completion sequence

Draft [PR89](https://github.com/CrispStrobe/CrispEmbed/pull/89) holds integration
`8da6636b35d33623e143ae34120c09fb9878a460`. Its frozen test-source formatting
failure must be repaired **only in a new integration closure**, preserving every
producer's source/receipts. Merge carefully: old branches can delete unrelated
registered workflows/evidence; review all deletions against current main.

After final code decisions, declare a new complete source closure. Require
original-bound Ovis fourteen-arm plus first-F16 eleven-case replay on BOTH gates,
all frozen IDs/text/EOS/caps/confidences, appropriate public interfaces and the
full required CI. Then create fresh native/WASM assets and verify actual Linux,
Apple, Windows, Android/browser consumers, hashes, baseline CPU portability,
installed loads and aggregation. Only then use the version/release procedure,
immutable model aliases and a separate downstream app-pin upgrade.

The old frozen full-source guards intentionally reject a changed runtime. Do
not weaken them, relabel another source or infer asset qualification from CI.

## Ovis 2048-patch numerical attribution — before broader input claims

Default1024 stays. Frozen/1024/1200 pass14 arms;2048 has six composed final-norm
failures despite exact text/EOS. Reuse original embeddings and retained inputs;
isolate the first divergent position/interpolation/norm boundary with actual
source-fed operators before any broader-page claim. Preserve the four opt-in
large-image gates and existing strict/calibrated budgets.

## Other open numerical, performance and consumer lanes

Each row requires a new bounded protocol, frozen inputs, original/reference
comparison, final-output checks and actual hosted evidence before adoption.
Detailed prior acceptance clauses remain in the archived roadmap/model docs.

| Lane | First bounded action | Gate/dependency |
|---|---|---|
| WASM layer3 |Complete corrected one-sentence live operand capture; use actual13 norms/23 layer3 boundaries and same-input replays. |Preserve full norm/stored-F32/rounding negatives and default-off gates.208 local/196 natural comparisons and native/old-WASM byte anchors stay distinct. No full ten-case retry or arithmetic change before attribution. |
| LightOnOCR-3-0.8B |Use retained book isolation to investigate upstream vision, with one fixed input/source-fed replay. |Exact independent-document text retains numerical debt; all quantized receipt/book recipes remain rejected. No publication/default from literal EOS or table-cell equality. |
| OCR real pages/benchmarks |Freeze licensed annotations/reading order and consistent timing spans for common pages across supported engines. |Report CER/WER, boxes, order, EOS/caps, confidence and paired latency/RSS; upstream OCRBench/OmniDocBench/olmOCRBench scores are not reproduced merely by integration. Tau-squared is an agent benchmark. Preserve Mini's one and Unlimited's19 real-page token mismatches. |
| Tesseract/Fraktur |Freeze exact line/crop geometry and compare official recoder/decoder/dictionary/spacing outputs. |Keep multi-code recoding/default DBNet and beam alternatives. Certainty, line counts, CER/WER and crop batching must be measured independently. |
| PP-OCRv6/orientation/EasyOCR |Reproduce one detector geometry/readback or SE/depthwise outlier; freeze word boxes/order for structured LayoutLM inputs. |Artifact-backed sizes, original/native crops/recognition and actual device evidence; retain CPU fallback and provenance. |
| PreprocessingT2/O10, batchingT3–T6 |Choose one cleanup/dewarp/binarization/resize/depthwise/crop-batch change against annotated pages. |Recognition/geometry quality first; identical input/output timing spans. Do not select preprocessing from synthetic-reference similarity alone. |
| Layout/TableFormerT16 |Freeze document structure/reading-order gold, then profile one GPU value projection/hot spot. |Actual decoded structure/boxes and device execution, not allocation backend alone. |
| Qwen/formula/backendR3/R6/O3/O7 |Profile one measured decoder/encoder/GEMM/thread-propagation or residency hot spot. |Preserve CPU/serial/parallel alternatives; actual F32/cache/decoded and paired memory/timing controls. Graph setup was negligible in old profiling; do not optimize it by analogy. |
| Ovis decoder cache/F2 |Freeze representative same-host cold/warm initialization, repeated recognition and one/two-context latency/RSS. |256MiB cache remains off after only0.797% warm median gain/increased RSS. Full970MiB head remains fallback. Metal cap adoption needs actual device evidence. |
| Pipeline cache identity |Start with legacy engine20 and two distinct model paths. |Force second-model/rejection/recovery proof before an engine-specific key fix; preserve completed Ovis stage-owned path identity. |
| F3–F6/VLM frontends |Separately scope CLI thread default, SmolDocling vision scheduling, DeepSeek-OCR2 crop/F16-KV or Qwen3-VL/jina resize/tiling contracts. |Current source/licensing, original input geometry and final outputs/performance; do not port caches or defaults family-wide. |
| Backend bring-up |Use actual CUDA/Metal/Vulkan hardware for a single proven compute/scheduling gap. |Verify numerical/decoded quality, actual compute placement, residency and memory; host allocation is insufficient. |
| E4/encoder ecosystem |Freeze German/Japanese representative quality inputs; reconcile feature matrix/Nomic MoE opt-in independently. |MTEB/JMTEB task quality, actual representative latency and consumer compatibility; byte equality alone is not a speed claim. |
| Restoration/OMR |Validate Q8 ESRGAN/SCUNet or one eligible notation/vocabulary candidate under its own original blueprint. |Do not publish known bad ESRGAN Q4. Transcoda remains outside permissive queue; oemer remains reference-only. Preserve completed TrOMR/Flova evidence. |
| Coverage/T9/F10/SAM |Audit one native output/control gap; coordinate sibling changes explicitly. |No silent CrispASR changes. SAM stays with its existing owner; leave unrelated work intact. |

## Permissive OCR queue

Audit actual code, checkpoint, base and dependencies first: MIT/Apache/BSD or
similarly permissive terms only. For each model use the contribution checklist:
converter/full tensor census; actual Python/ONNX blueprint and intermediate
reference; gated native math with earliest-stage/final-output comparison; C ABI,
orchestrator, CLI/server, Python/Rust/Dart; actual Q8/Q4_K task qualification;
immutable upload/readback, registry hashes and real consumers.

The [18 November ParseBench 2 review and expansion guide](docs/ocr-benchmark-expansion.md#parsebench-2-model-priorities--18-november-2026)
updates the candidate order while preserving the historical 4 November review.
Current main already registers
PaddleOCR-VL-1.6, GLM-OCR, olmOCR2, FireRed, Nanonets-OCR2-1.5B, DeepSeek-OCR2,
MiniCPM-OCR, Unlimited-OCR2, SmolDocling and earlier LightOn/MinerU/Ovis versions.
Keep exact checkpoint versions separate from generic family coverage. Existing
owners retain their implementation lanes; this order does not authorize
repeating completed panels or replacing their frozen protocols.

1. **Finish LightOnOCR-3-0.8B and MinerU2605 first.** The compact LightOn row
   scores 77.12 and generic MinerU Pro 76.77 in the supplied upstream snapshot.
   LightOn0.8 already has the v0.17.19 native graph path and bounded exact-document
   results; finish its remaining numerical, quantized-document and publication
   gates. MinerU2605 has 8/8 exact F32/F16 decodes but 6/8 at Q8/mixed Q4/Q8.
   Finish its exact-version F32/F16 task, artifact and public-consumer gates;
   continue Q8/mixed-Q4 layout repair separately. Qualify and publish only the
   precisions whose own gates pass. Preserve ongoing LightOn3-1B, Xiaomi and
   Ovis3 protocols and ownership.
2. **Complete LightOnOCR-3-4B quality qualification.** Its Apache-2.0 experimental
   stack is integrated in v0.17.18, default-off and release-fenced. The later
   [source-aligned fixed audit](docs/lighton4b-source-aligned-fixed-audit.md)
   passes all three unchanged quantized-source floors; earlier receipt, capped
   book and BF16 table/form failures remain. Continue representative scan/document
   quality and public/platform gates. The upstream 78.29 score is only 1.17
   points above 0.8B and is not native quality or performance evidence.
3. **Prototype Infinity-Parser2-Flash next in the permissive lane.** Its
   approximately 2B Apache-2.0-labelled checkpoint scores 75.68. Audit exact
   weight/code grants, Qwen3.5 hybrid decoder, vision/projector and processor
   behavior. Native reuse is unproven; require a distinct quality, latency or
   memory benefit over existing LightOn/MinerU paths.
4. **Nemotron 3.5 Parse: later compact-backend feasibility.** OpenMDW-1.1
   weights/source and MIT tokenizer; approximately 0.631B and 74.24 overall.
   Continue from the completed geometry/packing frontend. Full
   C-RADIO/causal-prefix mBART and triple-pass pipeline behavior
   need implementation and total memory/latency/quality measurement.

Other existing scopes remain tracked independently:

- **Qianfan-OCR:** Apache-2.0 document-understanding/KIE candidate. Audit exact
   vision/projector mappings, Qwen3 decoder and actual processor defaults before
   native work; configuration/template names alone do not prove tiling behavior.
- **Logics-Parsing-V3 (conditional):** compact multi-page hierarchy
   and continuation support once the publisher's weight grant is explicit. Its
   Apache-2.0 code can support a separate model-independent document-state/DSL
   contract. Do not transfer Logics v2's score or third-party GGUF license labels.
- **OpenDoc-0.1B:** footprint-driven feasibility after existing quality closure;
   includes a layout model plus enhanced UniRec, not a complete standalone 0.1B
   page model. Measure the whole pipeline.
- **Infinity-Parser2-Pro / Qwen3.6-27B:** separate server-size ports. Pro's
   35.1B total MoE weights, 40 layers and 256 experts require storage/backend
   planning; 78.41 overall is only 0.12 above LightOn4B in this snapshot.
   Defer absent a demonstrated workload advantage. General Qwen3.5-9B OCR is
   lower priority than the named tasks; the CSV's Qwen3.8 rows are distinct.

**Separate optional AGPL candidate: KDL-Frontier-Parser-nano-v2.** Its 1.2B
checkpoint leads the supplied open-weight rows at 80.07 overall, with strong
charts/grounding. The publisher metadata declares AGPL-3.0; the reviewed tree
has no standalone weight LICENSE. Resolve exact weight/code/base grants and
distribution/service treatment before implementation or publication. Qwen2-VL
dimensions suggest existing MinerU reuse, but this is an engineering hypothesis,
not converter or pipeline parity. Audit layout/crops/recognition/OTSL, then
compare complete original/native outputs. Keep this outside the permissive-only
queue; AGPL is not a noncommercial ban or automatic runtime-license conclusion.

TeleOCR remains in its existing `qwen-research` acknowledgement/qualification
lane, not this permissive queue. Indra remains public-code-analysis-only.
**dots.mocr** remains a conditional text/multilingual specialist;
its Qwen2 decoder has a custom Dots vision tower. Its MIT label includes
supplemental terms requiring a policy decision before adoption. The supplied
snapshot's 86.29 text and 0.78 charts do not support a universal-default claim.
OCRVerse and ABot-OCR remain conditional on explicit weight rights; OCRVerse is a specialist
visual/code reconstruction option. Dolphin1.5 (MIT) is a possible compact fallback,
whereas Dolphin-v2 has Qwen Research weight terms. Chandra2/Surya2.5 require
separate commercial/competition eligibility decisions; Youtu and Hunyuan have
territorial limitations. The supplied CSV has `surya-ocr-2`, not Surya2.5;
neither is existing `surya-det`. jina-ocr-v1's CC-BY-NC-4.0 terms exclude it
from the unrestricted commercial-default queue. Read exact checkpoint/code/base
terms independently; benchmark rank is not permission. The linked roadmap
records source links, snapshot hash, pipeline fidelity and complete release gates.

## Issue71, packaging and downstream delivery

- DBNet text-mask first line (owner review, 9 November 2026): fixed by scoring
  text-mask components over thresholded pixels (see HISTORY). Open: owner
  re-review of the street/DBNet thumbnails; decide whether `--mask-from-text`
  should default a subtitle-band region, since the fix also masks more signage.

- Bounded source delivery, 1 November 2026: issue71 CLI implementation on
  `feat/issue71-inpainting`, based on `b8cd2497765f2fd8db0b9c713d952898bdd9b996`.
  Adds a default-off, exact-model-pinned MI-GAN CLI, native256 tiling, explicit or
  DBNet-derived masks, PNG provenance and persistent directory/TSV batches.
  The existing MI-GAN graph/reference receipts remain unchanged. The
  [implementation and validation contract](docs/inpainting-cli.md) distinguishes
  model-free wrapper checks from pending native hosted execution and real-scene
  quality. Thirty-six dependency-free Python checks, six C++ syntax-only checks,
  Python/YAML syntax, formatting and the clean-exit guard pass. Compiled native
  tests, actual CLI execution and checkpoint replication remain unexecuted;
  the new three-platform workflow and opt-in model smoke are prepared, not
  observed hosted results. This source delivery creates no model alias, runtime release, shared
  C ABI or downstream pin change; temporal/video and LaMa remain separate.
- `feat/metal-migan` (1 November 2026): gated MI-GAN GPU/Metal path, `migan-pointwise-v1`
  F16/Q8_0/Q4_K containers ([doc](docs/migan-metal.md)). Metal F32 exact on all eight
  fixtures (0/1896 strict failures); `PAD_K` 284 ms vs CPU ~650 ms per tile on the M1.
  Owner bars: F32/F16/Q8_0 pass on CPU and Metal; Q4_K fails (generated 0.9395,
  masked 0.805). TODO: (1) finish the queued Q4_K sensitive-layer (`CRISPEMBED_QUANTIZE_MIGAN_Q8`)
  and `DEQUANT_WEIGHTS` probes and rerun the eight-fixture panel for any candidate;
  (2) run delivery-5's CPU-kernel graph on the M1 CPU; (3) reconcile with
  `feat/issue71-five-engines-graphs` and only then flip GPU via `explicitly_off`
  with `PAD_K`; (4) attribute the ~2x per-tile gap of 1080p frames vs isolated
  calls; (5) CUDA/Vulkan untested.
- Issue71 MI-GAN: fixed256 CPU/F32 prototype and494/eight-fixture audit are
  complete. Qualify the new CLI separately, then freeze licensed real subtitle/
  scene images and masks with perceptual/seam criteria. C ABI/orchestrator/server/
  bindings, registry and downstream consumers remain separate. Video/motion/
  flicker and text-derived masks need their own gold. Other model resolutions,
  F16/quantization and GPU backends remain separate. LaMa is held on checkpoint
  terms/FFT semantics. Keep issue71 open.
- CPU inpainting execution, 1 November 2026: native builds, unit checks and
  live model tests were executed for this authorized run. Persistent-input
  allocation and long GGUF tensor-name loading defects are corrected; all
  2,080 latent tensor payloads remain unchanged. The source package records
  executed checks separately from the remaining qualification gaps. See the
  [completed-results report](docs/inpainting-optimization-results.md).
- MI-GAN256/512 baseline and optimized paths each pass 20 original-model cases
  and 1,070 stage comparisons; corresponding native stage hashes are identical.
  Ordinary image API medians improve 2.61–3.27 times over eager on the admitted
  256/512, four/eight-thread arms. The 512/eight-thread quiet confirmation
  improves 3.24 times. Initial contended samples remain excluded and retained.
- Moebius completes the four-case original replay with local/relative lambda
  reassociation. Its integrated optional CPU depthwise path preserves all eight
  prior generated/composited RGB outputs and all 608 reference metric records;
  the same 35 strict absolute-stage failures remain. A completed ordinary API
  pair also has exact RGB and known pixels, but the warm median changes from
  142.796 to 181.397 seconds under contention. No complete-image speedup is
  qualified; keep depthwise outside the recommended throughput preset.
- The resumed PixelHacker eager/candidate pair completes one cold and three
  warm calls per arm on the same executable. Native RGB agreement passes:
  filled-channel maximum difference 1, mean 0.0000949436 and known errors 0.
  Warm medians are 310.958/144.243 seconds; the observed 2.156 ratio remains a
  diagnostic result from one fixture and fixed run order. Preserve the earlier
  cancelled eager arm and timing-only revalidation unchanged. Original CUDA/FLA
  parity, portable-only graph timing and representative quality remain open.
- Optional SHA-NI model verification hashes every byte against the same digest,
  with observed hardware/block counts and scalar fallback. Its bounded memory
  hashing benchmark measures 4.6835 times the scalar throughput, separate from
  image inference. Production CPU convolution stays at 32 MiB; the private
  128 MiB workspace screen was mixed and is not integrated. The resumed control
  suites pass 244 Python/CLI tests, 20 native configurations and 21 additional
  private API-controller controls; exact reports are linked from the results.
- Actual production CLI checks cover both MI-GAN sizes,
  with empty masks, exact API outputs and batch-context reuse. GPU execution,
  original PixelHacker parity, representative perceptual/video quality,
  quantization, public bindings and downstream release qualification remain
  separate. The current SHA-enabled CLI panel passes for every profile of that
  research build:
  12 invocations/16 PNGs on one binary, with exact ordinary-API outputs, empty
  masks and both latent filled/empty/filled batches. The earlier CLI panels
  remain separate. Keep issue71 open, all candidates default off and the
  model/source pins intact. Follow-up work must preserve prior receipts and
  fixed numerical budgets, including every original intermediate failure.
- Source/wheel success is not release qualification. Require fresh portable
  native/WASM producers, installed bundle/ABI/platform consumers and full
  aggregation for the final source, then update release metadata coherently.
- PosFormer/handwriting: retain7/50 original versus0/50 candidate, old legacy=0
  and full-checkpoint/sequence parity debt. No new training or quality claim
  without licensed inputs and an original blueprint.
- CrispMath stays immutable0.17.12. After compatible qualified assets exist,
  separately update its pin/actual consumers. Physical-device/accessibility/
  localization/narrow-layout and App Review/store work remain consumer tasks;
  cloud/collaboration are optional separate decisions.
- CrispSorter: use the actual Rust/Tauri/Svelte extractor/config/selector paths,
  orchestrator stage21 for qualified Ovis2; stage22/Ovis3 remains unqualified.
  Require selected-library identity, fresh model hashes, outputs/confidence,
  prompt/cap rejection and fallback behavior. Do not reuse legacy VLM number space.

## Executable audit continuation — 27 October 2026

This anchor is retained for older links. Its dated commands/status snapshots
are archived in HISTORY. Use [the 3 November handoff](docs/handoff-2026-11-03.md)
for current sources, jobs and exact next actions; do not repeat completed runs.

### Portfolio Q4_K/Q8 branch (PR89) open items

MoEdern Q4_K lane (3 November, [doc](docs/moedern-q4k-mixed.md)): 115M `moedern115m_q4k_v1` and 27M
`moedern27m_q4k_v1` clear the Q4_K token-vector bar on x86/ARM; 1.5M has no Q4_K recipe. Open:
(1) SciFact retrieval/ranking and public-client panels for both packages before any publication
dispatch (`docs/moedern-q4k-publication-v1.json`, cosine gate prepared); (2) Q8_0 misses 0.97 on
27M/115M through single-token routing flips; a flip-robust Q8 recipe or a ranking-level judgement
is undecided.

Q8 admission source is being prepared on `feat/portfolio-q8-profiles-20261029`:
Josev gets an explicitly named `crispembed-josev-packed-mixed-v2` profile;
header7 requires actual Q8_0 and no Q4_K, while legacy Q4 requires real Q4_K.
UltraBERT uses the same storage/header consistency. The existing quantization
gates remain mandatory. A bounded `--metadata-string KEY=VALUE` C-quantizer
option replaces existing STRING keys before header layout, enabling genuine
profile stamps without ad hoc byte-length patches. Numeric or unknown metadata
keys reject before output creation. Actual compiler/metadata fixtures and the
original-bound Q8 tensor/intermediate/decoded panels still gate qualification.

The default-off MoEdern Q8 runtime and source-bound component caller are
integrated in the portfolio feature branch. All eight MoEdern runtime/profile
stdlib controls pass there. The caller's separate frozen whole-SRC assertion
correctly rejects this combined tree: its immutable1f source differs only in
UltraBERT's later UINT32 file-type admission check. The reviewed actual fixture
runs on exactdd592, not the integrated tree; no assertion or source gate was
weakened to claim combined-source qualification. Final source declarations and
actual composite/runtime/platform gates remain required.

## Atomic LightOn4B model ownership — 5 November 2026

Active bounded lane `feat/lighton4b-model-owner-20261105` stacks exact PR145 `882b8dded` text/grouped/export dependencies with unchanged PR144 `84e19504e` vision source/header. Adds atomic723-tensor borrowed ownership behind a separate default-off gate, globally rejects pointer alias/strides/unknown prefixes and preserves protected F32 norms/biases. Hosted header-derived controls only; no checkpoint payload, format5 admission, frontend, decoder execution, release or decoded parity claim. Grouped execution and streamed projection remain separate dependencies for future composed inference.

Initial hosted owner run [41973459077](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41973459077) builds successfully and runs5281 controls but fails: the new test incorrectly treated literal `false` as off, contrary to the unchanged shared helper contract (only unset, empty and literal0 are off). Correct the test to exercise unset/empty/0; preserve the runtime gate semantics and the negative run. No model payload or inference occurred.

Corrected atomic owner [41973787198](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41973787198) at `8ea8f4d03` passes5281 header-derived controls and36 protocol/closure controls. Independent small-artifact review verifies12 recorded source digests, exact723-row schema hash,426/297 partition,197 protected vision vectors, inherited PR144/145 component identity and the control census. [Scope/evidence](docs/lighton4b-model-owner.md) and [receipt](tests/results/qwen35-ocr/lightonocr3-4b-model-owner.json) retain initial41973459077. Borrowed metadata only; no payload-backed native model, format5 admission or decoded parity. Draft stacked PR146 stays unmerged pending checks.

## Full-width LightOn4B linear decoder block — 5 November 2026

Active isolated lane `feat/lighton4b-linear-block-20261105`, stacked on PR146 `8157a3137`. Adds a separate default-off one-block CPU component combining zero-centered RMS, grouped16:32 GDN, residuals and9216-wide SwiGLU FFN at actual hidden2560. Compact convolution/recurrent caches are immutable explicit inputs, with exact32768/524288 counts. Existing decoder/cache formulas remain untouched; full32-layer execution, full-attention composition and streamed vocabulary projection remain separate. Hosted original Transformers5.5.4 decoder-layer reference uses synthetic full-width weights and original-first prefill/cached/full-prefix arrays; no checkpoint acquisition, logits, format5 admission or decoded-quality claim. Preserve original source pins and report earliest stage errors/magnitudes.

Full-width synthetic linear-block [41976928016](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41976928016) at `5b1c813dc` passes33 original/native stages,52 controls and9 byte-exact original observer-neutrality checks. Independent source/raw-array review recomputes first input-norm max3.5762786865e-7 (magnitude1.429962039), worst FFN activation2.8610229492e-6, final hidden prefill/fullprefix1.9073486328e-6 and cached1.3113021851e-6. [Exact scope](docs/lighton4b-linear-block.md), [review receipt](tests/results/qwen35-ocr/lightonocr3-4b-linear-block.json). CPU/F32 one synthetic linear block only; no checkpoint/logits/decoded output. Existing decoder sources unchanged. Public report sanitization is reporting-only.

## Full-width LightOn4B full-attention decoder block — 5 November 2026

Active isolated lane `feat/lighton4b-attention-block-20261105`, stacked on PR148 `fd970f348`. Separate default-off full-attention block with exact16Q/4KV,head256,partial rotary64 and hidden2560/FFN9216; old linear/attention/decoder sources remain untouched. Hosted original DecoderLayer(index3), eager causal masks, distinct nonzero multimodal axes and native-owned K/V cache exercise prefill2+cached1/fullprefix3, with51 original/native stage comparisons and observer-neutrality/negative controls. Synthetic CPU/F32 only; no checkpoint, vocabulary projection,32-layer decoder,format5 admission or decoded-quality claim.

Full-attention block [41977890812](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41977890812) at `9f64a417a` passes51 original/native stages,72 controls and9 bit-exact observer-neutrality checks. Independent source/raw review recomputes first norm3.5762786865e-7 (magnitude1.429962039), worst cached FFN activation5.7220458984e-6 (magnitude4.790956020), final hidden prefill/fullprefix3.7550926208e-6 and cached3.0994415283e-6. [Exact scope](docs/lighton4b-attention-block.md), [review receipt](tests/results/qwen35-ocr/lightonocr3-4b-attention-block.json). Reporting-only correction labels inherited GDN function checks as auxiliary source verification, not executed attention functions; original whole-module hash pins actual execution. No source closure/budget changes, checkpoint/logits/decoded model proof or default promotion.

## LightOn4B32-layer hidden-state composition — 5 November 2026

Active isolated `feat/lighton4b-decoder-compose-20261105`, stacked on PR149 `a657860f5`. Adds a separate default-off exact32-layer LLLF orchestrator using tested block entries unchanged, tagged independently owned native caches and final zero-centered norm. Hosted genuine original TextModel forward uses two explicitly shared synthetic full-width weight sets across32 distinct original modules/caches and a meta/unallocated unused embedding, avoiding17GB checkpoint-like allocation. Original-first prefill2/cached1/fullprefix3 will compare all32 hidden stages, final norm and every cache. Vocabulary projection remains separate: exact e42de7a3c implementation cannot be integrated here without changing frozen source closures; no alternate projection or fake logits. No model/checkpoint/format5/decoded-quality claim; hosted only.

Initial composition [41979168300](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41979168300) at `bf6a7f930` is retained negative: all347 controls and290/291 comparisons pass, but prefill layer21 recurrent minimum row cosine0.999980919 fails unchanged0.99999. State max error1.0477379e-7 versus magnitude0.01271605; worst row1326 has magnitude9.5542184e-8, L2=2.2861583e-7 and error5.6026082e-9. Upstream hidden20 error9.6082687e-5 versus24.0699482; final norm errors remain1.88e-5–2.21e-5. Exact retained-input block21 attribution uses a dedicated read-only Actions artifact job, regenerates and checks all26 synthetic weight hashes, replays only original/native block21 on source/native hidden20 plus a test-only source-normalized GDN boundary. No32-layer forward repeat, runtime/budget change or qualification promotion.

Retained attribution [41980636649](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41980636649) at `fbab5cf9f` verifies26 regenerated weight hashes and all6 original/native frozen anchors byte-exact.22 same-input block21 comparisons+4 source-normalized GDN comparisons pass unchanged budgets; recurrent same-input cosines0.9999998702/0.9999998445. Original block21 supplied only the retained native hidden20 input reproduces strict cache rejection (max1.0617077e-7,cos0.9999773187), establishing accumulated upstream input drift as sufficient cause rather than a localized GDN mismatch. The original32-layer panel remains negative290/291; no full decoder/original rerun, runtime/budget change or model qualification. [Scope and exact limits](docs/lighton4b-decoder-compose.md), [source-verified combined receipt](tests/results/qwen35-ocr/lightonocr3-4b-decoder-compose-attribution.json). Scoped PR workflow-prefix guard failure41980642106 is repaired by appending the same selector exclusion after existing conditions; old security tests unchanged.

### LightOn4B quantized payload-owner continuation — 5 November 2026

The bounded `feat/lighton4b-gguf-decoder-20261105` lane connects the immutable
format-5 inspector to a CPU payload owner, admits only the frozen Q8_0 or
Q4_K-with-Q8-embedding text recipes, and retains protected vision/norm/recurrent
storage. `CRISPEMBED_LIGHTON4B_NATIVE_CONTEXT` and
`CRISPEMBED_LIGHTON4B_QUANT` are default-off in addition to the existing component
and quant gates. Grouped projections and both decoder block validators now admit
those gated quantized matrices; existing F32/F16 paths remain available.
Chunked prefill preserves the old sixteen-token component boundary and uses
independent layer caches up to the existing4096-token context ceiling.

Hosted portable [controls41997276699](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41997276699)
pass native compilation and nine gate/type/negative controls at`fe27027bb`.
The [receipt](tests/results/qwen35-ocr/lightonocr3-4b-native-context-controls.json)
retains the initial missing-declaration compiler failure and corrected positive run.
Next gate: actual
Q8/Q4 payload admission and native document inference against the pinned original
BF16 execution. Full-position logits, earliest differing stage with magnitudes,
free IDs/text/EOS and held-out documents remain required. The historical negative
290/291 synthetic decoder receipt and its exact thresholds remain unchanged;
it is evidence to preserve, not a prerequisite requiring an F32 model run.
No native quality or release qualification follows from structural admission.
### LightOn4B image composition — 5 November

`feat/lighton4b-image-compose-20261105` composes the PR146 mapped vision geometry,
shared still-image processor and2560-wide image-prefill/positions behind a new
default-off gate. Existing shared engine sources and historical closures remain
unchanged. [Component scope](docs/lighton4b-image-compose.md) records the exact
source and1024-patch limit. Model-free hosted controls are prepared; actual native
processor/vision arrays, quantized full inference/logits and EOS parity remain
open. No Q8/Q4 qualification or public model admission follows from composition.

### Actual LightOn4B native document assembly — 5 November 2026

`feat/lighton4b-native-document-20261105` assembles the tested quantized owner,
image composition, separate format-5 tokenizer and exact quantized streamed-head
function from`eb6b9cb40`. The test-only binary takes source RGB pixels, dimensions
and teacher token IDs; it computes processor patches, native vision/tokenizer,
embedding splice, all32 decoder layers and vocabulary logits. It retains all177
teacher-forced positions separately from independent greedy generation. No
original hidden state or logit is accepted as native input. Initial hosted build
controls precede actual Q8/Q4 smoke and full original BF16 comparison. No synthetic
F32 correction or F32 checkpoint is required to execute that separate experiment.

Integrated hosted [build41998205271](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41998205271)
passes actual native-runner compilation, nine payload-owner controls and all
streamed projection controls (including quantized dequant/dot/seam and gate
checks). [Receipt](tests/results/qwen35-ocr/lightonocr3-4b-native-document-build.json).
Actual separately bounded Q8 [smoke41998868478](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41998868478)
and Q4 [smoke41998910591](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41998910591)
are pending at`b34a07e82`. They use one teacher score and two free tokens only;
full177-position/complete greedy execution and paired BF16 score review remain
separate. Sources/images/candidates are pinned; preflight uses effective
cgroup/host available RAM and free disk, with peakRSS and timing retained.
No model quality follows from building or launching these smoke runs.

Initial Q8/Q4 smoke runs41998868478/41998910591 authenticated both full
candidate hashes and completed resource preflight, then exited4 at tokenizer
metadata admission before native vision/decoder execution: the adapter expected
an obsolete source-only profile. [Q8](tests/results/qwen35-ocr/lightonocr3-4b-q8-native-smoke-initial.json)
and [Q4](tests/results/qwen35-ocr/lightonocr3-4b-q4-native-smoke-initial.json)
retain the exact initial source/hash/gates/preflight. The corrected adapter
matches the exported`lightonocr3-4b` profile. Corrected smoke waits for its hosted
metadata/tokenizer controls. Initial subsecond sampledRSS is not a true process
peak; corrected workers use GNU time child rusage for peakRSS/CPU/wall timing.

Corrected actual smoke at`fd150b98f` is complete: Q8
[41999580781](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41999580781)
and Q4[41999584163](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41999584163)
each execute native154-token image prefill, one full-vocabulary score and two
independent greedy tokens. Q8 yields`[27,17251]`/`<figure`, matching the original
prefix; Q4 yields`[20353,29]`/`<table>` and already fails at the first token.
[Reviewed receipts/resources](tests/results/qwen35-ocr/lightonocr3-4b-native-smoke-review.json)
preserve all exact sources and initial profile failures. No EOS/full-document
quality follows. Guarded original first-score comparisons are pending as
[Q8 42000741513](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42000741513)
and[Q4 42000808436](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42000808436);
then execute full177 teacher positions and independent cap256 generation for
both candidates, preserving the Q4 regression. Original BF16 internal tracing
is a separate continuation; current original capture contains scores only.

The user-requested full runs now execute on the exact reviewed smoke source
`fd150b98f488a6884a6e8d8127e7dfb263cab237`, preserved as
`audit/lighton4b-native-full-fd150-20261105`: [Q8 42001328483](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42001328483)
and [Q4 42001333207](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42001333207).
Each retains all177 original-prefix score rows and independent greedy generation
at unchanged cap256 with a180-minute hosted bound. Scalar teacher/cache stepping
is unchanged from smoke; no new batching, reference precision or threshold
waiver. Smoke's127/133-second prefill/two-token measurements suggest a potentially
long full autoregressive panel; no full timing or completion is inferred yet.
Retain partial/failure artifacts and the Q4 first-token rejection even if later
positions improve. Final paired full-vocabulary/decoded review remains pending.

### LightOn4B qualification consolidation and completed captures — 5 November 2026

[The qualification umbrella](docs/lighton4b-qualification-consolidation.md)
folds source/evidencePR152/157/161 into a child of runtimePR155 without changing
any runtime `src/` byte, ggml gitlink or VERSION. Exact source heads, raw
receipts, initial failures and local2a62 candidate-negative evidence remain
preserved. No old runtime branch was merged over current source. Existing
producer branches/jobs remain immutable; close supersededPR152/161 only without
deleting their source refs. No new PR or unrelated CI is authorized.

Both actual plain captures completed at exactfd150b98 source: Q842001328483
retains177 teacher rows and160 independently decoded IDs/EOS, differing from
original177-ID French figure at ID9; Q442001333207 retains177 teacher rows and
256 independently decoded IDs, cap/noEOS, incomplete HTML table ending `<td`.
Their exact native receipt hashes are separately admitted for comparison only;
quality remains negative/unqualified. Targeted177-position Ref comparisons are
the next specifically authorized jobs after one consolidation push. Original
reference, prompt/cap, thresholds, defaults, release and app pin stay unchanged.
The independent four-case BF16 capture is complete, including the retained
receipt cap/noEOS source failure. Mixed candidate bytes are packed/readback-
verified; its separately authorized two-case calibration closeout is below.

Scoped full-comparer retries are required after42011206392/42011236969 stopped
at a missing diagnostic I/O import before any comparison. The repair imports
no old protocol/runtime tree: it restores bounded score I/O plus the exact
standalone Ref source/target, with successful import/help checks. Preserve the
reviewed zero-position failure record; do not call it numerical rejection.
Completed independent BF16 reference cases retain549 scores: table222EOS,
Arabic6EOS, receipt256cap/noEOS and65EOS for the frozen `handwritten_letter`
case, which is actually a red serif A logo. Receipt completion and handwriting-
coverage limitations block broad qualification; never replace/tune frozen cases.

### Completed actual BF16/Q8/Q4 parity comparison — 5 November 2026

Corrected targeted [Q842012564139](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42012564139)
and [Q442012559942](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42012559942)
complete every177 original-prefix248,320-score comparison. All rows finite,
0/177 strict passes each, first observed/budget failure0. Q8max2.93674088/
mincos0.958800077; Q4max11.067977/mincos0.666163504. Their red job conclusions
are expected numerical/decoded rejection, with `status=compared` and no harness
error. Q8 independently160IDs/EOS differs from177-ID original; Q4 caps256/noEOS
and leaves incomplete HTML. [Exact reports/recomputed review](docs/lighton4b-qualification-consolidation.md)
retain all sources, payload/report hashes, per-position errors/magnitudes and
complete decoded outputs. Original BF16 `v1` remains frozen; no model/reference
forward, F32 prerequisite or budget/default change was introduced. Both plain
candidates remain unqualified. Only PR155/runtime and PR157/evidence remain open.
The separately authorized lean mixed calibration42013855293 is complete for
table/Arabic only: both native generations reachEOS, table218 differs from222
source IDs and Arabic6 IDs/text match. All228 score rows are finite,0 strict
passes; red is actual rejection, not timeout/harness failure. See
[completed calibration evidence](docs/lighton4b-qualification-consolidation.md#completed-sequential-mixed-calibration).
Receipt source-completion and logo/handwriting-coverage limitations remain; no
native heldout or model qualification follows. Next runtime claim requires
same-input earliest-operator attribution, not another blind model batch.

The separately authorized lean mixed calibration42013855293 covers table/Arabic
only; its outputs and heldout qualification remain pending, with receipt source-
completion and logo/handwriting-coverage limitations unchanged.

### Reviewed checkpoint layer0 same-input attribution — 5 November 2026

[The bounded layer0 attribution](docs/lighton4b-layer0-attribution-results.md)
retains exact source-environment BF16 hidden reproduction (394,240 values),
initial hosted one-ULP failure42022722133, and explicit unanchored operator
run42023499031. All80 same-input/same-weight native stage checks pass unchanged
budgets; no local layer0 implementation defect is identified. Original Python
with dequantized Q8/Q4 weights itself reaches hidden max0.03973293/0.18586349
against frozen BF16, versus official same-weight F32 max0.03580666. These are
single-layer F32 operator diagnostics, not new model references or pure quant-only
errors. BF16 original source rounds activations at boundaries that native keeps
F32, including Q/K normalization before F32 recurrence. Keep full decoded Q8/Q4
rejections and hosted BF16 replay failures unchanged. A separately gated BF16
boundary candidate requires an original same-input oracle, local operator
measurements and actual decoded A/B before any runtime/default/quality decision.
No production source, VERSION, ggml, reference, budget or application pin changed.

### Reviewed LightOn4B same-input vision attribution — 5 November 2026

[Operator42023264258](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42023264258)
atf9a14c1be reconstructs all573,440 original layer0 values bit-exactly with
original torch2.13.0+cpu/numpy2.3.5/two-thread settings. Source-fed norm1 first
differs at87 values/max0.001953125/RMS4.82146e-6; independent QKV/attention/MLP
differences remain. See [complete operator metrics](tests/results/qwen35-ocr/lightonocr3-4b-vision-layer0-source-fed.json).

[Mixed-type norm A/B42024288946](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42024288946)
at3b194f40b preserves exact original reconstruction and all frozen baseline
composed hashes, but is negative for promotion: norm1 differences87→52, norm2
73→76; merged RMS0.0223861→0.0199821 while first-logit RMS worsens
0.545670→0.591688 (max2.61007→2.67622). Both independent ordinary Q4 arms
decode`<table>` (IDs20353,29), versus source`<figure` prefix. The
[full negative A/B receipt](tests/results/qwen35-ocr/lightonocr3-4b-vision-norm-ab.json)
retains magnitudes/errors and source/artifact pins. Experimental norm code remains
on the existing vision feature branch; this qualification update imports evidence
only. Both experimental gates remain default-off and no quality/release/default
promotion follows. Next: same-input normalization moments/affine contraction
isolation using retained13414500337, before more ordinary full-model smokes.
Initial42022655060 stopped before build/model access on obsolete Kaggle1.8.3
authentication; known-working2.2.2 corrects only the producer dependency.

### Rejected linear-block BF16 activation candidate — 5 November 2026
The first separately gated linear BF16-boundary candidate42026091939/f201bc8c9
is independently rejected: earliest input norm max0.015625, then QKV0.0625 and
hidden official/Q80.03125/Q40.015625 against the original activation oracle.
All legacy recovery hashes remain exact. Its wrapper's green conclusion is a
reporting defect (retained stage flags fail); successor aggregation returns
nonzero for local failures. Pure same-input original F32 quantization separately
starts at QKV: Q80.08341026/Q40.90670824 against magnitude24.30494, reaching
hidden0.01743889/0.15934277. These are actual original-code candidate losses,
not native implementation proof. Bounded norm-only42027758298 at28e4180b8
compares existing sequential/precise RMS and BF16 rounding before any new full
candidate or decoded claim; source/cache-mode controls remain isolated.
### LightOn4B decoder norm operator continuation — 5 November 2026

Norm-only42027758298/28e4180b8 completes: precise RMS reduces F32 maximum
0.0001449585→0.00000762939 and BF16 maximum0.015625→0.00390625, still failing
0.002. At flat330868, native0.587890625 is a BF16 midpoint rounding down while
original0.5878906846 is one F32 ULP above and rounds up. Preserve both red
comparisons and wrapper aggregation limitation; native legacy/cache-mode controls
pass. [The report and limits](docs/lighton4b-layer0-attribution-results.md#earliest-input-normalization-reduction-precise-alone-remains-negative)
remain distinct from runtime qualification. Source mean/scale isolation42028839817
atbdefd15c4 is executing with exact original norm reconstruction required before
source-fed rsqrt/affine alternatives. No expanded decoder or new quality/default
claim follows before these actual first-operator results.

Source mean/scale isolation42028839817/bdefd15c4 completes exact original norm
reconstruction: original means fed to native F32 sqrt/reciprocal yield all154
scales and394,240 F32/BF16 outputs bit-exact; source-scale affine also exact.
F64-rsqrt is negative (3 BF16 differences/max0.00390625). This narrows the local
cause to mean reduction before rsqrt. Pinned Torchcf30153c4c13 sum/mean/AVX2 source
motivates test-only grouped-order alternatives42029945232/215f463bc, with no
production RMS change until actual mean/output comparison. All prior strict and
decoded rejections remain. See [the completed operator split](docs/lighton4b-layer0-attribution-results.md#source-meanscale-isolation-closes-rsqrt-and-affine).

### LightOn4B verified vision math, bounded decoded negative — 5 November 2026

The vision feature branch retains all default-off alternatives.
[Source-header42026490991](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42026490991)
atd7415c4db isolates compiler contraction: original PyTorch2.13 BF16 moments
and affine code compiled with `-ffp-contract=fast` matches both frozen norms,
while `off` reproduces the separate-affine negative.
[Actual production-helper42027253266](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42027253266)
at9c11a924c then matches both573,440-value norms and all1,120 mean/rstd entries
per norm exactly. Unset/empty/0 retain prior bytes. Independent small-manifest
range review confirms identical SHA values, including signed-zero bits; no large
raw arrays were downloaded for review. See the
[operator attribution](tests/results/qwen35-ocr/lightonocr3-4b-vision-norm-operator-attribution.json)
and [production controls](tests/results/qwen35-ocr/lightonocr3-4b-vision-fma-norm-operators.json).

Initial[42028040544](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42028040544)
atfd102fa25 fails safely before native candidate/ordinary inference: an AVX512
runner changes reconstructed original layer0 at3,965 values/max0.015625. Its
[negative receipt](tests/results/qwen35-ocr/lightonocr3-4b-vision-fma-norm-avx512-initial.json)
remains. Corrected[42028668863](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42028668863)
at6c3cb6ed9 explicitly pins original AVX2 ATen/oneDNN/MKL dispatch, preserves
exact original layer0 and both source-fed norms, and passes all frozen portable
native baseline hashes. Contracted norm reduces layer0 RMS0.000781620→0.000691054
and merged RMS0.0223861→0.00973525 (max2.46484→1.21094), below legacy shared
F32 merged RMS0.0112389. Q4 first-logit RMS still worsens0.545670→0.560135
despite max2.61007→2.38528. Both independent ordinary arms decode`<table>`
(IDs20353,29), versus original`<figure` prefix.
[Complete A/B](tests/results/qwen35-ocr/lightonocr3-4b-vision-fma-norm-ab.json)
retains magnitudes, controls and source/artifact pins. This is a verified operator
fix/component improvement with negative decoded selection, not model qualification
or a cross-platform claim. Runtime defaults, release and app pin stay unchanged.

The next independent boundary is source-fed QKV.
[Retained-only42030085653](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42030085653)
at403d94e21 reconstructs all1,720,320 original QKV values byte-exactly. Original
eight-register/eight-lane reduction matches every171 native difference plus2,207
controls (2,378 total) for both FMA and separate mul/add. Double variants still
differ68/71 and serial FMA78; generic extra precision is not source math.
[Selected receipt](tests/results/qwen35-ocr/lightonocr3-4b-vision-selected-dot.json)
is selected-only evidence, not full-operator or decoded proof. Next: preserve
the gated verified norm improvement in existing PR155, then gated source-order
linear implementation and full source-fed operator validation before more ordinary
smokes. Large vectors remain in pinned remote artifacts. This commit imports
evidence only, with no runtime source changes.

The pinned mean-order comparison42029945232/215f463bc is complete: source-derived
eight-lane grouping matches all154 means/scales and394,240 F32/BF16 norm values
bit-exactly. Sixteen lanes and precision-only sum→mean rounding retain3/2 BF16
differences at0.00390625. [Complete result](docs/lighton4b-layer0-attribution-results.md#exact-source-derived-mean-order-at-the-retained-boundary)
retains source hashes, unchanged budgets and all old negatives. Measured order is
now scoped only to default-off BF16 linear RMS in5ba80426d; actual-helper
42031297677 covers widths2560/128 before composed layer0 or expanded decoder.
No qualified runtime/source/default/alias/release or app-pin change is implied.

Actual gated-helper42031297677/5ba80426d is complete: all154 input scales,
394,240 F32/BF16 input-norm outputs and630,784 real original GDN128 pre-weight
normalized BF16 values are bit-exact. Legacy/cache/direct-entry controls pass;
old alternatives remain red. [Complete helper evidence](docs/lighton4b-layer0-attribution-results.md#actual-gated-rms-helper-both-widths-exact)
is bounded normalization proof, not complete GDN/decoder quality. Composed
same-input layer0 replay42032626361/5b47ed44e now measures the next projection,
with actual same-process mode interleaving and immutable/mixed-mode cache checks.
No decoder expansion/default or decoded-quality promotion precedes that result.

Composed exact-RMS42032626361/5b47ed44e completes all arms and is correctly red:
input norm exact, first remaining QKV max official0.015625/Q8-Q40.03125. Hidden
improves to official/Q40.00390625 and Q80.0078125, still over0.002. All112 legacy
stages plus genuine same-process mode interleave/immutable/mixed-cache controls
pass. [Complete composed limits](docs/lighton4b-layer0-attribution-results.md#composed-layer0-after-exact-rms-next-qkv-failure-retained)
preserve every old rejection. Focused Q8 dot42036721968/f62b28879 now anchors
source normalized/projection bytes and observes actual F32 operands/route before
pre/post-BF16 accumulation hypotheses; no decoder/GDN/model forward is repeated.
Only verified default-off RMS/BF16-block code is a candidate for scoped PR155
integration; QKV/full-block/decoded/platform/release gates remain open.

### Completed real Q8 QKV accumulation attribution — 5 November2026

Focused42036721968/f62b28879 observes20 accepted actual native F32 llamafile
calls with full independent weight/input byte matches and exact observer/repeat
neutrality. All1,261,568 native outputs match eight-lane FMA. Pre-round error
max2.67029e-5/RMS7.38513e-7 passes; BF16 rounding creates841 differences/max0.03125.
At flat18513, source7.890624523 and native7.890625477 cross midpoint7.890625.
Sixty-four-lane FMA/unfused/F64 alternatives retain564/568/502 BF16 differences,
all max0.03125; none is a proven dot fix. Original GEMM partial sums remain
unobserved. [Complete route/operand/hypothesis evidence](docs/lighton4b-layer0-attribution-results.md#real-q8-qkv-dot-tiny-pre-round-error-crosses-bf16-boundaries)
retains all strict and decoded failures. Only already-verified default-off RMS/
linear-boundary code is integrated into existing PR155 at7d1e73464; old path,
quantized storage and known QKV failure remain. Assembled model-free/vision and
full decoder/decoded/platform/release checks remain separate; no default change.

### LightOn4B actual vision operators integrated, Q4 decoded negative — 5 November2026

PR155 preserves all earlier alternatives/defaults and decoder source. Full
original/actual source-fed nn.Linear QKV/out/up/down bytes match at1/4 threads
in42032345547. Original Conv3D42036525469 identifies four partial sums reduced
left-associatively; actual separate gated Conv42037359930 matches all573,440
patch bits at1/4 threads and independently of NN/PATCH alternatives. The earlier
wrong Conv-as-linear path remains separately gated and its negative42033651799
receipt is preserved. No matrix algebra/precision/cosine shortcut is promoted.

[Assembled42038802495](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42038802495)
atedbd2b782 passes actual norm/full NN/full Conv/gate/native build controls and
decoder20 controls. Exact source ZIP13414500337 is preserved in artifact13420770687
member`linear/retained-source-13414500337.zip`, SHA77682c5a,238,129,493 bytes,
expiring3 February2027. Only task-owned script retention changes; no bulk local
arrays, original regeneration or runtime release. All receipts are under
`tests/results/qwen35-ocr/`.

Initial final-smoke42040210848 stops before ordinary execution on an unnecessary
missing historical norm-off receipt, despite complete norm-only overrides. Its
negative is retained; the scoped fallback repair changes no source vector/budget.
[Actual42041219151](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42041219151)
at3a0c7ffc6 then preserves all30 fixed old baseline hashes with decoder gate0.
Patch/position/embedded match original raw SHA values. Layer0 RMS improves
0.000691054→0.000141771 (35,896→1,466 differences); merged RMS improves
0.00973525→0.00866825 but max worsens1.21094→1.67969. First-logit RMS worsens
0.560135→0.568348/max2.38528→2.45592. Both independent two-token decodes remain
wrong`<table>` (20353,29), versus source`<figure`. The complete30-stage smoke
receipt preserves this real quality negative despite intermediate improvements.
All gates stay off; no model/EOS/document/quant/publication/release/app promotion.

Next is one retained-only source-fed attention pooling probe (65 values/max0.00390625),
with exact original and actual-native byte controls before rotation/QK/softmax/PV
attribution. Tiny GELU tails remain separate. This commit imports evidence only;
actual runtime stays in existing PR155.

### 2026-11-05: source-exact vision attention, combined Q4 quality negative

PR155 runtime head `26bce947d` preserves separate default-off gates. Retained
source-fed QK/PV attention reduced 65 to 20 pooled differences (42047075420),
then original AVX2 vector-header attribution 42052003211 and self-contained
SLEEF-compatible production 42053439752 close all 5,017,600 F32 probabilities,
8,960 reciprocals and 573,440 actual pooled values to bit-exact. Initial setup
failure 42050508555 remains retained. Final integration 42055105090 passes
old-gate bytes, exact pool, no invalid/divzero, native/context builds, context 9
and decoder 20 model-free controls. Gate requires x86_64 AVX2/FMA and nearest
rounding; no Torch runtime dependency. License and runtime stay in PR155 only.

Ordinary Q4 A/B 42056882067 at `88aa296dc653c87c493f1357605196df1799f0e9`
preserves all 30 fixed baseline hashes and decoder candidate is explicitly 0.
Candidate patch/position/embedded are exact; layer 0 differences 35,896 to 40,
RMS 0.000691054 to 0.0000239534. But merged RMS worsens 0.00973525 to
0.01839050, first-logit RMS 0.56013479 to 0.59042975, and both decodes still
wrong `<table>` against original `<figure`. Quality remains negative; no default,
release, app-pin or decoded promotion. Runtime-generated rotary and source-fed
activation (14,029 F32 differences/max 1.5367e-7) are next attribution boundaries.
Full source/operator/negative receipts and 90-day artifact identities are under
`tests/results/qwen35-ocr/lightonocr3-4b-{vision-attention,softmax}-*.json`.
This qualification commit changes evidence only, not runtime or workflow.

### 2026-11-05: remaining first-block differences fully attributed

Retained-only 42060487656 at `915c1cd325a0bbe9e77885c17354d0c706e6a3bd`
passes original byte controls and exactly reproduces actual candidate layer0
from verbatim production rotary and GELU expressions. Rotary alone causes 32
final differences; GELU alone 8; both 40. No unexplained first-block remainder.
Native cosine differs at 2,488 and sine at 696 values (max 5.96e-8), leading to
2 rotated-Q / 1 rotated-K differences and 5 pooled differences. Native GELU
differs at 14,029 values (max 1.5367e-7), while installed AVX2 Gelu.h strict/
contracted helpers match all original activation bytes. Rotary is earliest.
Complete receipt `tests/results/qwen35-ocr/lightonocr3-4b-first-block-boundaries.json`
contains exact source/artifact identity (13432171897, SHA
`77fac62ebb8f4e3bb073984927cc0158ec8977e38788b34fe24f808399ca32ac`, 90-day retention).
Prior combined Q4 decoded-quality negative remains; no runtime/default promotion
in this evidence-only qualification commit.

### 2026-11-05: verified GELU and actual MKL rotary backend, Q4 still negative

PR155 head `fb94a5715` preserves all gates off. Initial source-math 42061899237
at f0ea7ff1b is a retained numerical failure: inverse frequencies all exact,
but fused SLEEF trig grid differs at 633 cosine and 237 sine values. Direct installed
SLEEF headers in 42062871623 give those same differences and nonfused is also
negative, so ROTARY_AVX2 is rejected and stays0 in quality candidates.

Self-contained source-derived GELU matches all 2,293,760 activation bytes. Final
integration 42064278334 at `9da1757cd3103180cfa809406452719e2368a87e` passes
old/unset/empty/0, original/combined first-block controls, native/context builds,
context 9 and decoder 20 plus env docs. Original build is oneMKL 2024.2 (20240605),
AVX2; direct reference-only vmsCos/vmsSin HA calls match all 2,000 original grid
angles bit-exact. No MKL/Torch product dependency or reference table is added.

Ordinary Q4 GELU 42065352208 at `40c68f35f81c8403eb22b27b642037df3fd34c8d`
preserves all 30 baseline hashes, decoder 0 and rejected rotary 0. Actual layer 0
has 32 differences (RMS 2.28155e-5 / max 0.0078125), matching known rotary attribution.
Merged RMS improves baseline 0.00973525 to 0.00775425 (max 1.21094 to 0.734375), much
better than previous candidate 0.01839050. First-logit RMS 0.56432682 remains worse
than baseline 0.56013479 (max 2.48687 versus 2.38528), though better than prior
candidate 0.59042975. Both decodes remain wrong `[20353,29]`, `<table>`, against
original `<figure>`. Quality stays negative/unqualified; no default/release/app
promotion. Native elapsed 177.66 s, peak 4,510,707,712 bytes; not a speed claim.

That run's test-only activation replay still hardcodes legacy GELU, so its 14,029
activation differences do not observe the verified production helper. Actual
native composed score/decoded path is unaffected. Observer is fixed in PR155
for future runs, without runtime change or a duplicate model job. Complete
source/failure/MKL/negative receipts and 90-day artifact identities are under
`tests/results/qwen35-ocr/lightonocr3-4b-{source-trig-initial-negative,trig-dispatch-gelu-proof,gelu-integration-mkl-control,gelu-composed-negative}.json`.
No further model jobs in this lane. A possible next bounded operator-only action
is retained same-input merger GELU/erf attribution, keeping earliest MKL rotary
dependency explicit. This qualification commit changes evidence only.

### 2026-11-05: final measured merger correction, Q4 quality still negative

PR155 final head `579aa53c1` preserves default-off corrections and alternatives.
Merger attribution 42069010152 at `c398b710b34987b960ce54dddfb8feeed35a3b5d`
passes complete original and actual merged byte controls using retained final
vision-layer inputs and a bounded 54.5 MB original parameter range. Norm/up and
installed original Gelu.h are exact. Native std::erf differs at 33 source-input
and 26 actual-input activations (max 1.52588e-5), propagating to 84/58 merged
values (max 0.00048828125). Source-derived FMA erf plus verified exp closes all
573,440 activation and 358,400 merged values on each input to exact bytes.

Focused production 42069996673 at `ca8e6dcade7fc85ec7adecb8dc904ee64c0db009`
passes those complete original/actual controls and actual gated production
outputs, unset/empty/0 preservation, nonfinite/unsupported-rounding guards,
native/context builds, context 9, decoder 20 and environment docs. Separate
MERGER_ERF_AVX2 gate remains off by default and uses the supported x86_64
AVX2/FMA nearest-rounding profile; existing std::erf and fallback are preserved.
Runtime and workflow changes remain in PR155 only, not this evidence commit.

Final ordinary Q4 42070806605 at `e7730d91e7b7b6f9bec5c59b33c612ddcc97254b`
uses all verified vision corrections, with rejected rotary and decoder gates
explicitly 0. All 30 fixed baseline hashes reproduce; all eight source-fed
first-block operators have zero differences, including the corrected activation
observer. Ordinary native inference is independent of the source-fed arrays.
Actual layer 0 retains exactly the 32 known MKL-rotary differences, RMS 2.28155e-5
and max 0.0078125. Merged RMS improves baseline 0.0097352499 to 0.0077542505
(max 1.21094 to 0.734375). First-logit RMS 0.5643236502 remains worse than
baseline 0.5601347910 (max 2.48687124 versus 2.38527584), though slightly better
than prior GELU candidate 0.5643268159. Both decodes remain wrong `[20353,29]`,
`<table>`, unlike the original `<figure` prefix. Quality stays negative and
unqualified; no default, release or app-pin promotion.

Same-run native elapsed is 105.17 s baseline / 115.84 s candidate, user/system
CPU 75.42/56.22 s versus 100.42/55.81 s, peak RSS 4,524,982,272 versus
4,510,666,752 bytes. This is one Q4 image and two-token smoke, not a throughput
benchmark, EOS or full-document qualification. Actual GGUF merger weights were
not separately downloaded; complete actual merged byte control establishes
compatibility of the original parameter range. The oneMKL rotary dependency
remains unresolved in the product; no reference table or Torch/MKL product
dependency is added. Exact sources, raw-byte controls, observer scope, timings,
90-day artifact identities and limitations are in the three merger-erf receipts
under `tests/results/qwen35-ocr/`. No further work or runs in this lane.

### Genuine BF16 quantized-weight first-position oracle — complete, rejected

Source `048fd683f` completed the single bounded CPU worker against immutable
original `8d3b2331`. The original full score SHA `a4bece2310…5ffd` is exact.
All three arms use genuine BF16 parameters, one fresh image/text prefill each;
no F32 model or native forward is run. Complete mapping/readbacks verify all
723 tensors, 249 changed quantized text matrices and 474 protected originals,
unchanged buffers and tied embedding/head. Q8 first ID27 stays `<` but score
max/RMS error is0.47265625/0.07158037, cosine0.99953436. Q4 changes toID20353
`<table` with max/RMS2.546875/0.59156984, cosine0.97588336. Both strict gates
reject independently of native implementation. Dequantized weights are explicitly
rounded to BF16 (maximum rounding Q8.0009689331/Q4.0018157959), distinct from the
prior F32-dequant activation diagnostic. Original/native full decoded negatives,
EOS policy and frozen177-position reference remain unchanged. Worker terminal
error is intentional numerical rejection after complete capture, not an OOM;
peak cgroup31,310,606,336 of32,212,254,720 bytes.
[Full exact receipts and limits](docs/lighton4b-bf16-quant-first-score-results.md).
No runtime/default/release/app-pin change follows.

A possible subsequent source-BF16 mixed diagnostic is plan-only: Q8 embedding1,
linear-attention120 and dense-attention32 matrices; Q4 FFN96; preserve474 originals.
It would authenticate both full existing public files sequentially and stream
selected BF16 subsets into one resident original model, without publishing a
conversion. Freeze exact name sets, source/candidate hashes, one-position cap,
prepared inputs and comparison gates before dispatch. This existing image is
exploratory mechanism evidence after the Q4 observation, never new held-out
calibration or architecture-quality selection. No mixed worker is dispatched.

### Fixed mixed original BF16 exploratory mechanism check — complete, rejected

Source `50307be7f` completed exactly two one-token original BF16 prefills under
the predeclared153Q8 embedding/attention +96Q4 FFN policy. Original first-score
SHA and all723 original parameter hashes agree with the prior oracle; all249
final mixed hashes exactly match their corresponding earlier Q8/Q4 arm hashes.
All474 protected originals and tied output head remain unchanged. Mixed selects
ID27 (`<`) with probability0.76989954, but complete-score max1.578125/RMS0.28579991/
cosine0.99251625 rejects unchanged gates. This existing-image experiment was
declared after the Q4 first-token observation: it is exploratory mechanism
evidence, not held-out calibration or architecture-quality selection. No native
inference ran, and one token cannot qualify native/full-original decoding orEOS.
Smaller chunks/cache advice pass capacity guards; cgroup peak29,645,406,208 bytes
of32,212,254,720, no OOM/retry. [Full receipts and exact scope](docs/lighton4b-bf16-mixed-first-score-results.md).
Two small authenticated legacy-native first rows also give joint native-versus-
BF16-quant residual Q8 max0.46874571/RMS0.09304085, Q4 max0.76940751/RMS0.08628066.
This mixes runtime and effective-weight precision, not isolated implementation
error or subtractable quantization loss. No additional worker/runtime fix, model
upload, default, alias, release or app-pin promotion follows.

### 2026-11-05: complete configured rotary arithmetic, vision raw parity and Q8 score improvement

PR155 evidence/runtime handoff is `269ed8dbf993ed5e60dfef2bddc79e6066abcbed`.
The complete rotary asset is configuration-defined arithmetic, not captured
image/activation outputs: source width 1024 / heads 16 gives 16 frequencies, original
default theta 10000, native axes bounded 1024 gives coordinates 0..1023. All
coordinates/frequencies/functions occupy 128 KiB. Public reproducible generator,
source config/default-function pins, exact raw/text hashes and MIT/generated
arithmetic plus Apache2 config provenance are retained in PR155. No MKL code,
binary or product dependency is introduced. Separate ROTARY_TABLE gate is off
by default and preserves old/rejected alternatives and unsupported fallbacks.

Domain proof 42096520795 at `79fbff4e74ba084c35804ba96178a15d2e3e2da0` checks
independent regeneration, all 32768 direct original MKL values and compiled
bytes. Production integration 42098420346 at
`7648267c79453b277b6ae3f8c43aa54769903264` repeats 681,459,712 F32 values over
3,873 layouts, all 3,280 admitted single-frame h/w pair and 1,024 total-token
counts plus temporal/multigrid edges. Mathematical coordinate-domain coverage
is complete; finite packing cases are not a claim of enumerating all combined
grids. All 22 reader/production fallback/precedence controls, source tables,
attention and full first-block bytes, native/context builds, context 9, decoder 20
and environment docs pass. Raw bank SHA is
`30ea508c92d92a8400604e276fac161a1a85f7e89cd79877f227684a6d330e0c`.
Reference generator/code remains outside product artifacts; only the configured
constant bank and reader enter the gated runtime.

Q4 ordinary 42099925931 at `a1bb8c924607e2631435a973512aeee94ea5f0be` and
independent retained-only hash audit 42102908743 establish all 29 emitted
processor/vision stages SHA-identical to original for one image. All 66 shared
float files and 30 fixed baseline hashes were independently checked. Five
original-only intermediates (merger norm/up/activation and rotary cos/sin) are
not emitted by ordinary runner; they have separate operator controls. Position
raw layouts differ (original chronology+THW, native THW), so raw inequality there
is not alone a position-math failure. First downstream shared mismatch is text
embedding: 391,330/394,240 values, max 0.000380992889, RMS 6.30394e-5; later error
is not attributed solely to embedding. Q4 first-logit RMS worsens 0.5601347910 to
0.5879641585 (max 2.38528 to 2.44462), and both decodes remain wrong `<table>` /
[20353,29] versus source [27,17251] `<figure` prefix. Native elapsed baseline/
candidate 130.86/153.89 s, peaks 4,524,945,408/4,510,699,520 bytes: diagnostic
one-case measurements, not throughput claims.

One corrected Q8 smoke 42104609427 at
`f120d61a97a82acc7d3e4a2f2e02a5a1354e5ee4` passes immutable 5,815,503,232-byte
model SHA, 10 GiB available-RAM / 12 GiB scratch guards, all 5 original canonical
prepared-input hashes and 29 raw vision hashes. Decoder candidate and rejected
SLEEF rotary remain 0, caches off. Original first-row RMS/max is now
0.0742289135 / 0.460906029. Compare both same-model/same-image historical sources:
fd150 original F32-vision smoke approximately 0.130495042 / 0.568259001 (independent
float64 review RMS 0.1304950347489), and 891d early BF16 candidate
0.2005369525 / 1.092198968. Source commits and hosted workers differ; no same-source
A/B, table-only causal or speed claim. All three Q8 prefixes were already correct
[27,17251], `<figure`, so no new-prefix win is claimed. Current Q8 native elapsed
139.13 s, user/system 134.01/57.80 s, peak 6,317,207,552 bytes; fd150 127.69 s /
6,316,945,408 bytes, 891d 105.43 s / 6,317,084,672 bytes, diagnostic across hosts.

Full 177-token/EOS and whole-document quality remain untested in this lane. All
248,320 Q8 logits still differ from BF16; Q4 prefix remains incorrect. Future
observer now separates exact_original_prefix_ids from full exact_original_ids;
the latter cannot test a two-token prefix against 177-token source completion.
Independent prefix audit protects current evidence. Raw/profile/integration/Q4/
Q8 receipts contain exact sources, both historical baselines, complete artifact
hashes / 90-day retention, performance and limitations. All defaults, release and
app pin stay unchanged. This PR157 follow-up changes only receipts and plan/
history; runtime and generated asset remain in PR155.

### Corrected native mixed form diagnostic

### Frozen-case runner and mixed storage admission — 5 November

`feat/lighton4b-frozen-cases-20261105` extends the exact`fd150b98f` prototype in a
separate isolated lane. The immutable active full panels remain unchanged. An
explicit default-off`CRISPEMBED_LIGHTON4B_MIXED_ATTN_Q8_FFN_Q4` admits only the
fixed policy: all96 FFN matrices Q4_K, all152 linear/full-attention matrices Q8_0,
the same Q8_0 tied embedding/head, and the existing protected F32 vision/norm/
recurrent tensors. Uniform old Q8/Q4 policies remain distinct and arbitrary
mixed storage is rejected. Metadata-policy controls precede actual file use.
The generalized worker will authenticate frozen image/cap/original-reference
case manifests and weights; no source image, prompt, gold or budget tuning.

Hosted[42005163384](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42005163384)
at`7f49713bc` passes native preflight compilation,74 metadata-policy controls,
old owner and streamed projection controls without model payload access.
Subsequent source binds the mixed metadata key exactly and adds the generalized
worker`tools/ci-heavy/lighton4b_frozen_case.py`. It authenticates the reviewed
four-case protocol/PNG/RGB freeze and explicit original-capture/weight SHA256s,
then compares native pixel/ID/modality/grid arrays exactly to authenticated
original prepared inputs before any payload-backed inference. Original arrays
are comparison-only, never inputs to the native decoder. Source-capped cases
remain negative diagnostics. The frozen cap256 and calibration/heldout split
are unchanged. Actual mixed weights, original four-case admissions and decoded
panels remain pending; no admission or quality is inferred from preparation.

Final-source frozen worker[42006252927](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42006252927)
at`84691b26494e61d82efcc436b083b48a1a639236` passes all three fixed-case
contract tests,74 exact mixed/uniform storage controls, nine owner controls and
old streamed projection controls; both actual native/preflight binaries compile.
[Receipt](tests/results/qwen35-ocr/lightonocr3-4b-frozen-case-build.json) retains
exact executable hashes. No model payload or source capture was consumed.
The worker remains blocked on independently reviewed original per-case capture
SHA256s and actual mixed pack SHA256; these are explicit input admissions rather
than inferred quality. Preserve active full panels and all initial negatives.

### Consolidated LightOn4B native spine — 5 November

PR155 now folds PR159's exact mixed policy/frozen-case worker and preserves
PR154's already-contained payload-owner history. Unique PR144 vision-owner
controls/platform wiring, PR147 structural inspection controls/header receipts,
and PR153 actual preprocessing replay/initial dependency negatives are retained
with their original source/run identities. Existing implementation blobs were
kept; the newer mixed recipe accessor is not overwritten by the older inspector.
Archived completed component records live in HISTORY. Historical original guards,
arrays, budgets, negative outcomes and source branches remain unchanged.

The failed direct-quant precision alternative stays only on its retained PR156
branch; it is not added to this spine. Original full runs42001328483/42001333207
continue on exact`fd150b98f`; no run is cancelled, repinned or interpreted as
complete. New model dispatches and new PRs are paused while the user-requested
PR/CI consolidation proceeds. No new runtime release or quality promotion.

Consolidated`cf1e7248c` automatic checks exposed four missing test clean-exit
routes and owned-file clang18 style violations; both are repaired locally.
Aggregate red/skipped build jobs followed failed static prerequisites and are
not execution evidence of a platform/numerical regression. The source-pin failure
for`qwen35_linear.cpp`/`qwen35_math.h` predates consolidation: their pre-merge
bytes were unchanged from PR155. Reviewed exact-byte amendments use the existing
append-only journal and leave every frozen receipt/hash/budget intact. Four old
mathematical function bodies remain byte-identical to main.
[Static repair record](tests/results/qwen35-ocr/lightonocr3-4b-consolidation-static-repair.json)
records initial runs and limits. All713 formatting checks,264 clean-exit mains,
three case contracts,13 quality-audit controls and15 git-verified source pins
pass locally; no model inference/build or new CI dispatch is implied. Repairs
are held locally for the coordinated queue-preserving push.

Both exact`fd150b98f` full native captures completed: Q8
[42001328483](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42001328483)
and Q4[42001333207](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42001333207)
retain all177 original-prefix score rows. Independent Q8 generates160 IDs and
EOS but differs from the original177 IDs at position9; raw original-output
CER0.2134146/WER0.3888889. Q4 generates256 IDs, reaches the unchanged cap without
EOS and truncates an HTML table; CER0.8277439/WER0.9888889. These are explicit
decoded-parity negatives, not quality qualification.
[Exact reviewed receipts/resources](tests/results/qwen35-ocr/lightonocr3-4b-full-native-review.json)
retain remote archive/source/weight/protocol identities and limits. Full177-row
numerical comparison is a separately controlled continuation; no reference, cap,
prompt or strict budget changes. Large arrays stay remote.

### Single sequential mixed calibration job

The reviewed mixed candidate is4,683,041,248 bytes, SHA256
`d2eb57d1f98d5c455f46f95b6c6095f38521df19927d486848b668222e9fc474`,
retained by pack42006450732/artifact13405370923. A single scoped hosted job
stages this candidate once, builds once and runs only the two predeclared
calibration cases sequentially, with original222/6 EOS-ended positions.
[Scope and bounds](docs/lighton4b-native-calibration.md) preserve the heldout
receipt's capped-without-EOS source failure and prohibit qualification.
The actual four-case capture schema is bound by source/protocol/case hashes;
it has no invented `requested_dtype` field. Reviewed source42e5ce6f9 and batch
metadata fix BF16. Reused binaries require exact source/build-receipt/executable
hashes. Local transfer-overrun/hash/source/binary-tamper and selector controls
pass; no broad CI or new PR is required.

### PR155 bounded gated BF16 vision norm integration — 5 November 2026

Preserve all existing mixed-policy/preflight/inspection targets and legacy shared
vision. The gated BF16 vision owner now retains both previous norm alternatives
and `CRISPEMBED_LIGHTON4B_VISION_BF16_FMA_NORM`, whose actual source-fed operators
match original AVX2 bytes in42027253266. All gates remain default-off. The
[candidate guide](docs/lighton4b-vision-norm-candidate.md) records exact sources
and **negative decoded qualification**: composed42028668863 improves merged
RMS0.0223861→0.00973525 but worsens Q4 first-logit RMS0.545670→0.560135 and
keeps incorrect`<table>` output. No release, default or app pin changes.

Required assembled-source gate is the single targeted hosted
`tools/ci-heavy/lighton4b_vision_norm_integration.py`: actual production norm/raw
SHA/mean-rstd and unset/empty/0 controls, finite/tie BF16 rounding, native-context
and image-compose controls, compiled ordinary native runner argument rejection
and environment-doc freshness. No model inference or broad CI is requested.
Source-fed QKV selected-dot42030085653 is positive on2,378 positions, including
all171 historical differences, but a linear runtime change needs full operator
validation before another composed smoke. It is not part of this norm change.

Initial assembled[42031440977](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42031440977)
atb75e722a7 stops before artifact transfer/build/model execution because this
branch's generic heavy job does not expose its read-only actions token. The
[initial failure](tests/results/qwen35-ocr/lightonocr3-4b-vision-norm-integration-initial.json)
remains. The scoped workflow repair adds only read-only actions permission and
`GH_TOKEN` to that existing job, preserving calibration-native exclusions/jobs.
Runtime source and budgets stay unchanged; only the targeted assembled job retries.

[Assembled retry42032227007](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42032227007)
at16b849573 passes exact norm/source/raw-SHA/moments/gate controls and builds
all four targets. Native-context9 controls pass. It exposes an existing renamed
image-compose test helper falling through without `return0`:45 passing assertions
print success, followed by undefined execution/spurious line98 failure. The
[second initial receipt](tests/results/qwen35-ocr/lightonocr3-4b-vision-norm-integration-test-initial.json)
is retained. Add only explicit helper `return0` and clearer failed-control
metadata; preserve every assertion, runtime byte and numerical gate. Retry only
the same targeted assembled-source job.

[Assembled42033147414](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42033147414)
at43b2d2c35 passes actual production norm/source-SHA/moments/gate controls,
BF16 finite/tie rounding, native-context9 and image-compose45 controls, ordinary
native-runner compilation/bad-argument rejection and environment-doc freshness.
The [complete integration receipt](tests/results/qwen35-ocr/lightonocr3-4b-vision-norm-integration.json)
pins all seven relevant runtime hashes; BF16 source09394e54 and shared768 norm
remain unchanged by this evidence-only update. Both initial workflow/test-helper
failures remain preserved. Gated norm integration build/control gate is closed;
model/decoded quality remains negative and every new default remains off.

### Scoped decoder BF16 linear-boundary integration — 5 November2026

Existing PR155 receives only the verified default-off linear-block boundary path,
source-order RMS and precision-tagged caches, preserving old F32 execution and
both vision gates. [Scope and measured limits](docs/lighton4b-decoder-bf16-boundaries.md)
retain exact input/GDN RMS controls and composed42032626361's first-QKV failure;
no dot alternative/default/quality promotion is included. New model-free gate/
rounding/delta-isolation controls require actual assembled hosted execution.
Full attention/final norm, full decoded output and final platform/release checks
remain separate; source-fed arrays/probes stay outside production artifacts.

### PR155 scoped vision nn.Linear and Conv3D assembly — 5 November 2026

Preserve decoder7d1e73464 and all earlier mixed-policy/preflight/inspection
sources/targets. `CRISPEMBED_LIGHTON4B_VISION_BF16_LINEAR` now applies only to
true nn.Linear. Four complete actual operators match original bytes at1/4
threads in42032345547. Conv3D is a separate default-off
`CRISPEMBED_LIGHTON4B_VISION_BF16_CONV` path with source four-partial/left-fold
GEMM order:42037359930 matches all573,440 original patch values at1/4 threads
and independently of NN/PATCH gates. Old F32 patch and rejected patch-as-linear
remain behind existing/default-off `CRISPEMBED_LIGHTON4B_VISION_BF16_PATCH_LINEAR`.
Unset/empty/0 controls preserve all historical bytes. Shared768 vision stays.

Combined42033651799's negative remains in the full receipt: applying nn.Linear
order to Conv3D changed20→34 patch values, while merged RMS improved
0.00973525→0.00772041 but first-score RMS worsened0.560135→0.568035 and both
ordinary Q4 arms still output wrong`<table>`. Those results do not qualify current
NN-only/Conv-corrected composition. All runtime defaults remain off; no release,
model/decoded/EOS/document/publication or app-pin promotion.

Single targeted `tools/ci-heavy/lighton4b_vision_linear_integration.py` must replay
complete actual norm/NN/Conv original-byte/gate controls, native builds/controls,
and decoder20-control census on assembled source. It preserves exact original
ZIP13414500337 (SHA77682c5a,238,129,493 bytes) remotely without regeneration.
Only this script's artifact retention is90 days; all other workflow retention
stays unchanged. Reference/source probes remain test-only, with no bulk local
artifact download or model forward in this assembled gate.

[Assembled42038802495](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42038802495)
atedbd2b782 passes exact norms, all four complete nn.Linear outputs at1/4
threads, original Conv3D573,440 outputs at1/4/independent gates, old-path byte
controls, native builds/controls and decoder20 controls. The
[complete integration receipt](tests/results/qwen35-ocr/lightonocr3-4b-vision-linear-integration.json)
pins nine actual runtime files. Exact source ZIP13414500337 is preserved as
`linear/retained-source-13414500337.zip` in artifact13420770687, SHA77682c5a,
238,129,493 bytes. Artifact API confirms expiry3 February2027; no original arrays
were regenerated or bulk downloaded locally. This closes assembled operator/build
controls, not full-model quality. Runtime bytes are unchanged by this receipt.

Next single targeted Q4 `tools/ci-heavy/lighton4b_vision_linear_conv_ab.py` holds
decoder candidate explicitly0 to isolate verified vision norm+NN+Conv changes.
The paired ordinary baseline must match all30 fixed norm-only source42028668863
stage hashes before judging candidate first logits/independent two-token text.
Source/operator rechecks remain required; no default/quality/release promotion.
Only the two task-owned integration/final-smoke scripts retain artifacts90 days;
all unrelated workflow retention stays unchanged.

Initial final-smoke[42040210848](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42040210848)
at80a553c7b passes original layer0 and source-fed corrected operators, then
stops before ordinary inference on an unnecessary absent historical norm-off
receipt. Complete fixed norm-only30-stage overrides were already supplied. The
[initial failure](tests/results/qwen35-ocr/lightonocr3-4b-vision-linear-conv-smoke-initial.json)
remains. The scoped driver repair uses complete explicit overrides directly and
retains the old fallback protocol otherwise; no runtime, hashes, gold or budgets
change. Retry only the same targeted Q4/legacy-decoder smoke. Previous actual
source-order native candidate42033651799 completed in180.3s/4.51GB peak RSS;
this diagnostic is not a speed claim or current whole-source qualification.

[Final Q4 vision smoke42041219151](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42041219151)
at3a0c7ffc6 completes with decoder candidate explicitly0 and all30 fixed
baseline hashes preserved. Actual patch/position/embedded now equal original
SHA bytes exactly. Layer0 RMS improves0.000691054→0.000141771 and differing
values35,896→1,466 (max0.03125→0.015625). Merged RMS improves
0.00973525→0.00866825 but max worsens1.21094→1.67969; first-logit RMS worsens
0.560135→0.568348/max2.38528→2.45592. Both independent outputs remain
incorrect`<table>` (20353,29) versus original`<figure` prefix. The
[complete30-stage receipt](tests/results/qwen35-ocr/lightonocr3-4b-vision-linear-conv-smoke.json)
retains absolute magnitudes/errors, sources and actual90-day raw artifact expiry.
Quality remains negative/unqualified; no defaults, budget, release or app change.

Next bounded operator lane uses retained QKV/cos/sin/pool arrays to isolate first
remaining source-fed attention-pooling mismatch:65 values/max0.00390625. Recreate
original pooled bytes, require actual candidate output to match retained old bytes,
then compare Q/K rotation, BF16 QK matmul, F32 softmax and BF16 PV accumulation
on identical original operands. Tiny GELU tail differences remain separate.
No new full model batch or runtime attention fix precedes that attribution.

### PR155 partial attention dot-order correction — softmax still incomplete

Source-fed42044794137 establishes exact Q/K rotations, first QK mismatch33 values
(max0.125), exact source eight-register QK, and exact four-partial PV. Gated
production42047075420 reduces pooled65→20 differences, max0.00390625→0.001953125
and RMS6.969e-6→3.994e-6, with actual/observer/disabled-gate byte controls exact.
The default-off `CRISPEMBED_LIGHTON4B_VISION_BF16_ATTENTION` applies these QK/PV
orders only; previous attention and all earlier paths remain preserved.

Whole attention is **not exact**. Even original softmax reciprocal plus source/std
exp leaves12 probability differences; best vector normalization leaves15. No
softmax guess, full-model quality or default promotion follows. Actual Q4 decoded
quality remains negative from42041219151. Focused assembled
`tools/ci-heavy/lighton4b_vision_attention_integration.py` must reproduce exact
primitives, verified partial candidate bytes, old gates, native build/context and
decoder controls. Reference probes stay test-only; no model forward at this gate.

[Focused assembled42048810358](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42048810358)
atc3abc6057 passes exact QK/PV source primitives, original/actual/observer and
disabled-gate controls, and the verified partial-candidate SHA4de43a53. Native
runner/context build and decoder20 controls pass; environment docs are fresh.
The [integration receipt](tests/results/qwen35-ocr/lightonocr3-4b-vision-attention-integration.json)
preserves65→20 pooled differences (max0.00390625→0.001953125) explicitly as
**incomplete whole attention**, with no new model run or decoded promotion.
Softmax still has12 differences even under forced original reciprocal, and best
reduction15; all new gates remain off. Runtime bytes do not change in this receipt.

Prepared next attribution: original installed PyTorch vector-header softmax
controls, compiled at original AVX2 and default dispatch with strict/contracted/
fast-math flags, versus the retained full F32 softmax/probability/reciprocal bytes.
Check actual header/git/library identities and exp0 before source inference; stop
on linkage/original controls. No guessed exp approximation is imported into runtime.

### 2026-11-05: exact source-fed vision softmax integration

Reference retry [42052003211](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42052003211)
at `13909256012d8e85483a121e1c9c26db884dc3aa` reproduces all 5,017,600
F32/BF16 probabilities and 8,960 reciprocals with the original AVX2 vector headers.
The initial namespace-only compile failure 42050508555 is retained; no arrays or
model were transferred before it failed. Standalone Torch.exp differs at 493,502
values, so it cannot replace the original softmax vector exp.

Production [42053439752](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42053439752)
at `7284cec3e988bd302f1b8529bb08201ddea00abc` validates a self-contained adaptation
of pinned SLEEF xexpf (Boost 1.0 notice retained), explicit FMAs and original
8-lane reduction. All F32 probabilities, reciprocals and 573,440 actual pooled
values match original bytes: old 65 differences, partial QK/PV 20, exact softmax 0.
Empty/0 and ATTENTION-off preserve previous bytes. No Torch dependency is added.

The separate default-off `CRISPEMBED_LIGHTON4B_VISION_BF16_SOFTMAX_AVX2` requires
ATTENTION and x86_64 AVX2/FMA with nearest rounding. Unsupported platforms,
nonfinite input and unsupported shapes preserve the previous softmax. Integration
also skips an unused legacy division on the new path; focused final verification
is pending. Source-fed cosine/sine remain distinct from runtime-generated rotary
tables. Prior negative decoded evidence remains; no quality, default, release or
app-pin promotion. Exact source, artifact identities and 90-day expiry are in
`tests/results/qwen35-ocr/lightonocr3-4b-softmax-{vector-initial,vector-source,production}.json`.

Final focused integration [42055105090](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42055105090) at `102994438f5b25db1d40dfc6b452da9c4b3102ca` passed all exact source F32 probability/reciprocal/pooling checks, preserved old gates, checked no invalid/divide-by-zero exception on the exact path, built native/context and passed context 9 + decoder 20 model-free controls and env docs. Artifact `13429762220`, SHA `d74896b641020d77bd326179763d4cd9ca4412b81ec989d3a0f161b2f45c078b`, retained 90 days. Next: one ordinary Q4 composed first-score/two-token A/B with decoder candidate explicitly 0, all vision corrections enabled only in candidate, and all 30 fixed-baseline hashes required. Runtime-generated rotary and decoded quality remain unqualified until measured.

### 2026-11-05: exact-attention candidate Q4 quality remains negative

Ordinary [42056882067](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42056882067)
at `88aa296dc653c87c493f1357605196df1799f0e9` passes all 30 fixed baseline hashes
and source-fed norms/QKV/pooling/out/up/down byte controls. With decoder candidate
explicitly 0 and all verified vision gates enabled, patch/position/embedded match
original bytes. Layer 0 differences fall 35,896 to 40, RMS 0.000691054 to
0.0000239534 (max 0.03125 to 0.0078125). This is still not composed parity.

Merged RMS worsens 0.00973525 to 0.01839050 (max 1.21094 to 2.57422), and first-logit
RMS worsens 0.56013479 to 0.59042975 (max 2.38528 to 2.55264). Both independent
smokes still decode `[20353,29]`, `<table>`, against original `<figure`. **Quality
remains negative and unqualified; all correction gates stay off.** Source-fed
activation still has 14,029 small F32 differences (max 1.5367e-7), and runtime
rotary generation remains a separate boundary. Next bounded job must isolate
those on retained identical inputs before any further correction.

Full numerical/decoded/resource receipt: `tests/results/qwen35-ocr/lightonocr3-4b-softmax-composed-negative.json`.
Artifact `13430388075`, SHA `1e45293758c7c914da4d40d8c96bb4a67a3b3af4a33cd4eaab50a4db201f264b`,
retained 90 days. Two-token smoke is not EOS or full-document qualification.

Bounded retained-only next attribution prepares verbatim extracted production rotary/GELU expression helpers, original installed AVX2 Gelu.h controls (strict/contracted), and four first-block compositions (original, native rotary, native activation, both). Require original bytes and combined reproduction of retained actual 40-difference candidate before attribution. No model download/full-model smoke, production correction or gate change. Reference target is excluded unless its generated-source directory is explicitly supplied.

### 2026-11-05: all 40 remaining first-block differences attributed

Retained-only [42060487656](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42060487656)
at `915c1cd325a0bbe9e77885c17354d0c706e6a3bd` passes original controls and
reproduces the actual combined candidate first-block bytes exactly from verbatim
extracted production rotary + GELU expressions. Native rotary alone causes 32
final differences; native GELU alone 8; combined 40. No first-block remainder.

Native cosine differs at 2,488 and sine at 696 values (max 5.96e-8), producing 2
rotated-Q and 1 rotated-K differences, then 5 pooled differences (max 0.00012207).
This is the earliest remaining first-block mismatch. Native GELU differs at
14,029 values (max 1.5367e-7), while installed original AVX2 Gelu.h strict and
contracted helpers reproduce all source activation bytes. No production change
is inferred without equivalent self-contained math and old-gate verification.
Prior combined Q4 quality remains negative. Receipt and artifact identity are in
`tests/results/qwen35-ocr/lightonocr3-4b-first-block-boundaries.json` (artifact
`13432171897`, SHA `77fac62ebb8f4e3bb073984927cc0158ec8977e38788b34fe24f808399ca32ac`, 90 days).

Prepared source-derived default-off GELU_AVX2 and ROTARY_AVX2 helpers: pinned
SLEEF double-float tanh plus original GELU cube grouping, and small-range u35
sin/cos. Nonfused operations retain explicit F32 rounding; Boost 1.0 retained.
Eligibility remains x86_64 AVX2/FMA and nearest rounding; rotary supports fixed
64-dim/theta10000 with coordinates below125, otherwise old path. Pending bounded
operator checks include full supported trig grid/inv-frequency, all retained
activation bytes, original/old-gate controls and corrected composed first block.
No production math is promoted before those checks or ordinary decoded A/B.

Production-math operator 42061899237 at f0ea7ff1b is **rejected**, before any quality
smoke: old/unset/empty/0 and prior actual 40-difference controls pass; all 16
inverse frequencies are exact. But fused u35 trig grid differs at 633 cosine and
237 sine entries (max 1.19e-7 / 5.96e-8), so the new rotary gate is not qualified
and stays off. GELU had not yet been evaluated when the strict trig guard stopped.
Initial numerical failure receipt is retained. Next one bounded job compares
installed vector-header trig and nonfused source alternative, and evaluates GELU
independently even if trig remains negative; no smoke until exact correction.

Operator 42062871623 at d6686c456 validates self-contained production GELU:
all 2,293,760 retained activation values are bit-exact; original AVX2 Gelu.h and
old/unset/empty/0 controls pass. Rotary remains rejected: direct installed AVX2
sin/cos headers give the same 633/237 trig-grid differences as fused SLEEF,
and nonfused SLEEF is also negative. Combined rejected rotary changes 67 first-
block values, so it must not enter a quality candidate.

Source inspection identifies a separate potential backend: UnaryOpsKernel.cpp
uses at::vml::vcos/vsin, and vml.h specializes F32 to MKL vmsCos/vmsSin with HA,
FTZDAZ_OFF and ERRMODE_IGNORE when MKL is enabled. Next focused integration
confirms MKL build/symbol availability and a direct HA reference control if
available, without adding any MKL dependency to product code. GELU-only candidate
keeps original rotary path, verifies first-block parity against original GELU
with native rotary, builds native/context and runs model-free gate controls.
Only after this passes may one ordinary Q4 A/B enable GELU. Prior quality remains
negative; rejected ROTARY_AVX2 gate stays off.

GELU-only integration [42064278334](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42064278334)
at `9da1757cd3103180cfa809406452719e2368a87e` passes all 2,293,760 activation
bytes, old gate controls, and exact first-block reproduction of original GELU
with native rotary (32 differences remain, attributed to rotary). Native/context
builds pass, context 9 + decoder 20 controls pass, env docs current. Rejected
ROTARY_AVX2 stays explicitly 0 in the next ordinary Q4 A/B; decoder candidate 0.

Actual backend control is now confirmed: original CPU build has oneMKL 2024.2
(build 20240605), AVX2. Direct reference-only vmsCos/vmsSin HA mode calls on all
2,000 finite grid angles match Torch exactly, while installed SLEEF vector
headers do not. No MKL/Torch dependency is added to product. Retain this as a
rotary backend dependency, not permission to import closed-source math or a
reference lookup table. All exact source/config/control and artifact identities
are in `tests/results/qwen35-ocr/lightonocr3-4b-gelu-integration-mkl-control.json`.
Quality remains negative pending the authorized GELU-only composed Q4 A/B.

### 2026-11-05: verified GELU improves deep vision, decoded prefix still negative

Ordinary [42065352208](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42065352208)
at `40c68f35f81c8403eb22b27b642037df3fd34c8d` preserves all 30 fixed baseline
hashes with decoder and rejected rotary candidates explicitly 0. Candidate
first block has exactly the attributed 32 rotary differences, RMS 2.28155e-5,
max 0.0078125. Merged RMS improves 0.00973525 to 0.00775425 (max 1.21094 to
0.734375), also improving the prior exact-attention candidate RMS 0.01839050.
First-logit RMS is 0.56432682 against baseline 0.56013479 (max 2.48687 against
2.38528): better than prior candidate 0.59042975, still worse than baseline.
Both independent smokes remain wrong `<table>` / `[20353,29]` against original
`<figure>`. **Decoded quality remains negative and unqualified; defaults stay off.**

The test-only replay in that run still hardcodes legacy GELU, so its 14,029
activation differences are not a measurement of the gated production helper.
Production GELU is independently byte-exact in 42064278334; actual native
composed score/decoded paths use production and are unaffected. Fix the replay
observer to use the actual gated math for future runs, with no runtime change
and no duplicate model job. Full numerical/decoded/resource receipt and 90-day
artifact identity: `tests/results/qwen35-ocr/lightonocr3-4b-gelu-composed-negative.json`.
No further model jobs authorized in this lane. The earliest remaining first-
block mismatch is confirmed MKL rotary; another bounded operator-only option is
retained same-input merger GELU/erf attribution, which must not obscure that
backend dependency or claim decoded improvement.

### 2026-11-05: bounded retained same-input merger/erf attribution

Next one operator-only job uses retained original and actual layer 23/merged
arrays, plus only the 54.5 MB pinned original merger-parameter range. Require
complete original BF16 merger bytes and complete actual native merged bytes
before attribution; actual GGUF weights are not separately downloaded, so record
that parameter-compatibility limitation explicitly. Reconstruct only norm/up/
activation/down for the merger, not the vision model or decoder. Compare native
verbatim std::erf expression and installed original Gelu.h on identical up inputs.
A test-only source erf polynomial/exp alternative may be measured, but no
production change or quality claim before actual/source controls pass. Preserve
all reports/arrays remotely for 90 days; unrelated workflow retention unchanged.

Merger attribution [42069010152](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42069010152)
at `c398b710b34987b960ce54dddfb8feeed35a3b5d` passes complete original and
actual merged byte controls, norms/up and installed original Gelu.h. Native
std::erf differs at 33 original-input and 26 actual-input activation values
(max 1.52588e-5), propagating to 84/58 merged values (max 0.00048828125).
Test-only source FMA erf + verified exp matches all 573,440 activation and
358,400 merged values on both inputs exactly. A separate default-off
`CRISPEMBED_LIGHTON4B_VISION_BF16_MERGER_ERF_AVX2` now adapts only this measured
operator; unsupported platforms/rounding/nonfinite inputs retain the preceding
path, and existing std::erf path is preserved. Source BSD/SLEEF notices remain.
Focused source/actual/gate/guard/build verification pending. No full-model smoke
or decoded-quality claim; latest ordinary Q4 result remains negative.

Final focused merger integration [42069996673](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42069996673)
at `ca8e6dcade7fc85ec7adecb8dc904ee64c0db009` passes original and actual
complete merger controls. Gated production matches all 573,440 activations and
358,400 merged outputs on each input; unset/empty/0 preserve preceding bytes,
nonfinite/unsupported-rounding guards reject unchanged. Native/context builds,
context 9, decoder 20 and env docs pass. Final receipt pins runtime/artifact
identities, retained 90 days. Operator success still does not qualify quality.
One final authorized ordinary Q4 A/B now includes all verified vision corrections,
with rejected rotary explicitly 0 and decoder candidate 0, all 30 fixed baseline
hashes required, first scores/independent two-token decodes and native timings.

### 2026-11-05: final verified-vision Q4 result remains decoded-negative

Final ordinary [42070806605](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42070806605)
at `e7730d91e7b7b6f9bec5c59b33c612ddcc97254b` includes norm, true Linear,
Conv3D, attention, tanh GELU and measured merger-erf corrections. Rejected rotary
and decoder candidates are explicitly 0 in the wrapper. All 30 fixed baseline
hashes reproduce; corrected source-fed layer 0 has zero differences for all
eight observed operators, with the replay activation observer now corrected.
Ordinary inference is independent of those source-fed arrays.

Actual layer 0 retains the 32 attributed MKL-rotary differences (RMS 2.28155e-5,
max 0.0078125). Merged RMS improves baseline 0.0097352499 to 0.0077542505
(max 1.21094 to 0.734375). First-logit RMS is 0.5643236502 against baseline
0.5601347910 (max 2.48687124 against 2.38527584); it is only slightly better
than prior GELU candidate 0.5643268159. Both native outputs remain `[20353,29]`,
`<table>`, unlike the original `<figure` prefix. **Decoded quality remains
negative and unqualified. All correction gates stay off by default.**

Same-run native elapsed: baseline 105.17 s, candidate 115.84 s; user/system CPU
75.42/56.22 s versus 100.42/55.81 s; peak RSS 4,524,982,272 versus 4,510,666,752
bytes. These are one-case measurements, not a throughput benchmark. Two-token
smoke does not qualify EOS/full-document behavior. Actual merger parameters were
not independently fetched from GGUF, but complete original and actual merged
byte controls establish compatibility of the bounded original parameter range.

Full source/operator/stage/decoded/timing/limit receipt:
`tests/results/qwen35-ocr/lightonocr3-4b-merger-erf-composed-negative.json`.
Artifact `13436852207`, SHA `1165cfd00895e99840e939f79fc6aa00c730f3aa57316f132c70dec386f1e4e8`,
retained through 2027-02-03. No further work or runs in this lane; remaining
MKL rotary dependency is explicit and no source lookup table or new product
Torch/MKL dependency has been introduced. No release or app-pin change.

### 2026-11-05: complete model-arithmetic rotary profile proof, before integration

The next bounded lane generates configuration-defined rotary constants, not
captured outputs: complete coordinates 0..1023, all 16 frequencies, sine/cosine,
128 KiB raw. Native geometry caps h,w at 1024, so frames/multiple grids cannot
escape that domain. Generator enforces source config SHA, Transformer default
theta/head dimension, frozen Torch git/NumPy/oneMKL2024.2 AVX2 HA. No image,
activation or checkpoint is read. MIT generator/output and existing Apache2
config provenance, no vendor implementation or binary shipped.

Production is unchanged pending proof. Targeted job regenerates twice, checks
all constants against direct original MKL, compares compiled reader against all
3280 admitted single-frame h/w pairs and every total token count4..4096 plus
frame/multigrid boundaries, tests disabled/unsupported/fallback output retention,
and checks no native MKL/Torch dependency. Unsupported profile/CPU/rounding or
range must fall back. Scope and reproduction are in
`docs/lighton4b-rotary-arithmetic-profile.md`. No fixture fitting or quality claim.

Complete arithmetic profile [42096520795](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42096520795)
at `79fbff4e74ba084c35804ba96178a15d2e3e2da0` is proved: independent duplicate
generation, all 32,768 original MKL constants, compiled 128 KiB raw bytes, and
681,459,712 source-vs-reader F32 values across 3,873 layouts are bit-exact.
This includes all 3,280 admitted h/w pairs and all 1,024 total token counts plus
frame/multigrid boundaries. All 17 reader fallback controls pass; native binary
has no Torch/MKL dependency. No image, checkpoint or captured activation is read.
Raw SHA `30ea508c92d92a8400604e276fac161a1a85f7e89cd79877f227684a6d330e0c`.

The generated model-arithmetic bank and reader now enter production behind a
separate default-off ROTARY_TABLE gate. Exact profile/CPU/rounding/length/range
checks precede lookup; on rejection the original rotary generator remains.
This is a complete configuration-derived arithmetic asset with explicit MIT /
Apache2 configuration provenance, not a reference fixture or fitted image table.
Focused integration will regenerate committed data, repeat the whole domain
through the actual private production helper, verify new fallback/precedence
controls, source tables and first-block bytes, native/context builds and decoder
controls. No quality claim before actual composed inference is measured.

Production table integration [42098420346](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42098420346)
at `7648267c79453b277b6ae3f8c43aa54769903264` passes full committed-asset
regeneration and the actual private runtime helper: 681,459,712 F32 values across
3,873 layouts, all 3,280 h/w pairs and 1,024 token counts, remain bit-exact.
All 22 reader/production fallback and precedence controls pass; native reader
links no Torch/MKL. Retained source controls now match all original cosine/sine,
pooled attention and complete first-block bytes, closing the 32 rotary
mismatches. Preceding first-block bytes are preserved when table disabled.
Native/context builds, context 9, decoder 20 and env docs pass. Exact generator
manifest is updated from the actual qualified run, not manually recomputed data.

One source-pinned ordinary Q4 A/B now enables every verified vision gate plus
the complete rotary profile, rejected SLEEF rotary0 and decoder candidate0.
Require all 30 frozen baseline stage hashes, independent decoded outputs and
first-score magnitudes, plus both native timings. No quality/default/release
promotion from source/component parity alone; latest decoded result is negative.

Ordinary Q4 table run 42099925931 at a1bb8c924 passes all 30 fixed baseline
hashes; all 29 processor/vision stages have zero numerical differences through
layer 23 and merged output. Raw-byte equality is not inferred from numerical
zero: an independent report-only audit now verifies every archived shared float
stage against the pinned original manifest, baseline against frozen hashes, and
original two-token prefix separately from the full 177-token completion. It may
fetch only the earliest downstream source float array for absolute/RMS error.
No checkpoint load or inference is performed by that audit.

Q4 decoded prefix remains wrong `<table>`/[20353,29] versus source [27,17251],
and logit RMS 0.5879641585 remains worse than baseline 0.5601347910. Measured
native elapsed is 130.86 s baseline / 153.89 s candidate; detailed final receipt
follows raw audit. Correct future native observer metadata: `exact_original_ids`
means full-completion equality, whereas smoke needs `exact_original_prefix_ids`
and the compared source prefix. Earlier incorrect `<table>` conclusions remain
valid, but a two-token smoke cannot equal the full 177-token ID sequence.

### 2026-11-05: single-image ordinary vision raw parity, Q4 still decoded-negative

Q4 [42099925931](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42099925931)
at `a1bb8c924607e2631435a973512aeee94ea5f0be` closes every recorded ordinary
processor/vision stage through all 24 layers and merged output. Independent
report-only [42102908743](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42102908743)
verifies the complete retained ZIP, every one of 66 shared F32 files, all 30
frozen baseline hashes, and **29 processor/vision SHA identities** against the
pinned original manifest. This is one image, not whole-model/corpus qualification.
Five original-only vision intermediates (merger norm/up/activation and rotary
cos/sin) are not emitted by ordinary runner; separate operator controls cover
them. Position raw layouts differ (original chronology+THW, native THW), so that
raw inequality is not alone a position-math failure.

First downstream shared difference is text.embedded: 391,330/394,240 values,
max absolute 0.000380992889, RMS 6.30394e-5. Later decoder/quantization errors
are not attributed solely to embedding. First-logit RMS worsens baseline
0.5601347910 to 0.5879641585 (max 2.38528 to 2.44462), and both Q4 prefixes
remain wrong `<table>`/[20353,29] versus original [27,17251] (`<figure`). Full
completion has 177 tokens; the old `exact_original_ids` field compares that full
sequence and is not a smoke-prefix test. Independent prefix audit confirms the
Q4 mismatch and future metadata now distinguishes prefix from completion.

Same-run native elapsed baseline/candidate 130.86/153.89 s, user CPU
104.36/143.37 s, system CPU 64.92/68.73 s, peak RSS 4,524,945,408/4,510,699,520
bytes. This is not a throughput benchmark. Exact source, raw stages, first-score,
decode, timing and limitations are in the rotary-table Q4 and raw-audit receipts.
Defaults and quality remain unqualified, with no release/app-pin promotion.

### 2026-11-05: one authorized corrected Q8 smoke

Q8 immutable file is 5,815,503,232 bytes; prior observed native peak is
6,317,084,672 bytes. Dedicated new smoke requires at least 10 GiB actual available
RAM and 12 GiB free scratch, four threads and caches off. It loads only Q8 once,
checks full model SHA, canonical original prepared-input hashes, all 29 raw
vision stages, original first-row scores, two-token prefix and timings. Historical
Q8 source `891d07da39e9c361a206f2ec4b40fe8339712e0f` already matched `<figure`
prefix; its scores are compared with immutable report/ZIP hashes, explicitly
not a same-source A/B or table-only effect. No 177-token run or broad CI.

### 2026-11-05: corrected Q8 first-score improvement, two-token limit explicit

Single corrected [Q8 42104609427](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42104609427)
at `f120d61a97a82acc7d3e4a2f2e02a5a1354e5ee4` passes the complete immutable
5,815,503,232-byte model SHA, 10 GiB available-RAM / 12 GiB disk guards, all five
canonical original prepared-input hashes, and all 29 recorded processor/vision
raw SHA identities. All verified vision gates and complete table are enabled;
rejected SLEEF rotary and decoder candidate remain 0, caches off, four threads.

Against original BF16 first-row logits, corrected Q8 RMS is 0.0742289135 and
max absolute error 0.460906029. Compare both historical same-model/same-image
receipts: original F32-vision `fd150b98f` smoke RMS approximately 0.13049504
(published 0.130495042; pinned float64 stage review 0.1304950347489), max
0.568259001; earlier BF16-vision `891d07da` RMS 0.2005369525, max 1.092198968.
These are different runtime sources and hosted workers, not a same-source A/B,
a table-only causal claim or a speed benchmark. All three Q8 runs already match
the original two-token prefix `[27,17251]`, `<figure`; there is no new-prefix
win. No full 177-token completion, EOS or full-document qualification is claimed.
All 248,320 current logits still differ from BF16 original; downstream residual
remains, and Q4 still generates the incorrect `<table>` prefix.

Current Q8 native elapsed 139.13 s, user/system CPU 134.01/57.80 s, peak RSS
6,317,207,552 bytes. Historical fd150 elapsed 127.69 s, peak 6,316,945,408;
891d elapsed 105.43 s, peak 6,317,084,672. Timings are diagnostic across sources/
hosts. Full source, original and both historical score comparisons, prompt/vision
controls, prefix/completion distinction, capacity and timing are retained in
`tests/results/qwen35-ocr/lightonocr3-4b-rotary-table-q8-smoke.json`. Artifact
`13450873762`, SHA `9a16e85ba59ca254a2d2d509cf21f0864fe7da4911b49c8312d6afdd2e461c09`,
retained through 2027-02-03. No default, release or app-pin promotion follows.

### Corrected native mixed form diagnostic

One hosted first-score/two-token smoke uses the immutable mixed candidate from
[42006450732](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42006450732),
the complete rotary table and all verified vision gates. It authenticates the
original BF16 prefill and independently captured BF16 mixed-recipe first score,
and requires all29 vision stages and five prepared inputs to match the original
bytes. This observed form is excluded from calibration/heldout qualification;
two prefix IDs cannot establish document completion or EOS parity. Decoder BF16
rounding, direct quantization and rejected rotary alternatives remain off.

The scoped [corrected mixed smoke42107457845](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42107457845)
completed at9e24c7c16. All29 vision stages and five prepared inputs are original-exact.
Independent IDs27,17251 decode `<figure`, matching the first2 original IDs.
First-score versus original BF16: max1.48261547, RMS0.284899447, cosine0.992588001;
versus independently captured BF16 mixed recipe: max0.163356781, RMS0.0274295614,
cosine0.999928425. Both strict numerical comparisons fail. Native time141.19s,
peak RSS5,179,695,104B. This separates the remaining runtime residual from recipe
loss without establishing a full decoded result; no EOS/full/heldout claim.
[Complete report and receipt](tests/results/qwen35-ocr/lightonocr3-4b-corrected-mixed-form/native-report.json)
preserve exact model/table/profile/reference hashes and active/disabled gates.

### Corrected mixed form full177 comparison — prepared, waiting for native output

Native job42109519607/source189fc91bb is still in progress. One bounded
read-only comparator is prepared against the unchanged frozen177-row original
BF16 protocol and actual crispembed-diff target. It requires independently
reviewed complete artifact/producer/normalized-receipt hashes, fixed mixed model
provenance, all5 input and29 raw vision controls, all177 native row hashes and
independent full greedy IDs/text/EOS. The normalized receipt is explicitly
comparer-derived; no mixed-to-Q4 relabeling or frozen protocol/budget change.
[Exact admission, resource bounds and dispatch prerequisites](docs/lighton4b-corrected-mixed-full-comparison.md).
Four new admission controls and existing model-free controls pass; actual Ref
controls run inside the single hosted comparison. No dispatch before native
completion; observed form remains exploratory, not held-out quality selection.
No native/original inference, model upload, runtime/default/release change or newPR.

### Corrected mixed full form — complete numerical and decoded rejection

Native42109519607/source189fc91bb completes177 teacher rows and independent
greedy156 tokens/EOS248046, versus frozen BF16177 tokens. First differing ID is
zero-based25. Single read-only comparison42118693149/source957eb9513 authenticates
complete native/archive/producer/normalized receipt and original BF16 source
identities; all5 inputs and29 vision raw-byte controls pass. All177 rows are finite
and all177 fail unchanged0.002/0.99999 gates. First row max1.48261547/RMS0.284899443/
cos0.992587984; worst row5 max10.1740723/RMS1.51052773/cos0.763862431. Earliest
observed score difference and budget failure remain0. Exact independent IDs/text
reject despiteEOS; raw BF16-agreement CER197/656=30.03049%, WER40/90=44.44444%
(case/punctuation retained, Unicode whitespace words), not human-ground-truth OCR
accuracy. [Complete receipts,177 metrics, texts, artifact identities and limits](docs/lighton4b-corrected-mixed-full-results.md).
The comparer performs no inference and passes actual Ref equal/change/tamper
controls; its red status is complete numerical/decoded rejection, not harness
failure. Both artifacts remain remote90days. Existing observed form is not heldout
or architecture-quality selection. First-position genuine-BF16 mixed oracle
cannot partition full177-row/decoded errors into quantization versus runtime.
No additional jobs, runtime/default/release/app-pin change, newPR or model upload.

## 6 November: four-case vision generalization closed within measured scope

[Actual source/native vision42166765060](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42166765060)
at`6838c8106` passes all34 retained form source-control hashes and all136 native
processor/vision stage hash pairs across frozen table, Arabic, receipt and
letter. All maximum/RMS errors0; actual rotary arrays exact for all four grids.
No vision divergence or runtime correction was found; no decoder/generation ran.
[Evidence and limitations](docs/lighton4b-vision-generalization.md) preserve the
initial dependency-only failure, immutable source pins, original receipt cap,
historical CPU-dispatch uncertainty and90-day remote arrays. Next correctness
attribution belongs at the downstream native text/decoder boundary; full decoded
quality remains open and all new gates remain default-off. No new PR or release.

### Genuine BF16 mixed full generation — complete, native residual confirmed

Source89eda20c6 completed one CPU worker:178-token genuine BF16 mixed EOS versus
native156/EOS and official177/EOS. Source/native share33IDs, diverge at33. With
genuine BF16 mixed as reference, nativeCER134/675=19.85185%,WER30/95=31.57895%;
reverse-denominator metrics labeled separately. Source mixed still differs from
official BF16 at25 (CER27.43902%,WER44.44444%). All178 finite score hashes retained
remotely; all249 effective mixed/723 original parameter hashes,474 protected/tied
head, both score anchors and actual179 totalroot calls pass.17 hosted controls
pass distinct6+6+5 paths; benignwrapt startup warning and historical duplicate
mixed-test coverage are preserved. [Complete evidence and precision limits](docs/lighton4b-bf16-mixed-freegen-results.md).
Genuine BF16 rounding differs from native F32-dequant storage, so residual alone
is not an isolated logic defect. Next boundedsource replay captures actualshared-
prefix step33 operators/all32hidden/headinput, checking all34scores against this
retained capture; runtimeagent independently probes finalhead BF16 rounding.
No F32 model, gold rewrite, heldout qualification, default/release/app-pin or upload.

The next single scoped corrected mixed form capture preserves177 teacher-score
rows plus independent greedy output up to256 tokens, using the same immutable
model, original BF16 source and independent mixed BF16 first row. All prepared
input/29 vision-stage controls remain mandatory. Expected CPU duration60–100min;
180min cap, retained failure diagnostics, no new PR or broad CI. The first-row
comparison does not substitute for the subsequent complete177-row replay.

### Bounded parallel quantized conversion candidate

A separate default-off candidate schedules existing Q8_0/Q4_K dequantization
on complete block boundaries, retaining the original converters, F32 matmul,
quant admission gates and bounded transient allocations. First acceptance is
48 model-free serial/parallel byte-equality cases, uneven partitions, boundary
sentinels and explicit-off/type/size/quant-gate controls on hosted CPU. No full
model F32 cache or decoded-quality claim. Only after these pass may one bounded
actual same-input A/B measure timing and score/decoded equality. Historical
run sources, receipts and the rejected direct-quant branch remain unchanged.

Focused [42164147108](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42164147108)
passes all48 conversion byte-equality cases at35cf71ec1. Next single bounded
native A/B uses one build/model/prepared input, serial first then parallel,
1 teacher row and2 independent greedy tokens per arm; every emitted artifact
must be byte-identical. Serial-first cache warmth is explicitly uncontrolled,
so wall ratios are diagnostic, not a clean isolated speed claim. No full decoded
quality inference follows from a prefix or conversion equality.

The bounded [actual A/B42164504290](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42164504290)
passes at37beb2e4a: all76 emitted files are byte-identical between conversion
gate0/1, including decoder stages, scores and independent `<figure` prefix.
Serial177.97s/5,179,629,568B RSS versus parallel130.42s/5,176,004,608B RSS;
wall ratio1.3646 is diagnostic because serial-first cache warmth is uncontrolled.
User CPU165.08→169.41s and system75.8→95.0s increase. Original BF16 score remains
strictly failing (RMS0.284899447); no full decoded/quality qualification. Candidate
remains separate/default-off; no additional job. Full receipts preserve exact
model/source/table/reference pins in
[the A/B report](tests/results/qwen35-ocr/lightonocr3-4b-parallel-dequant/native-ab.json).

The next single controlled worker runs conversion gate order0,1,1,0 (two
opposite-order pairs), sharing one immutable model/build/prepared input and
requiring every emitted artifact to remain byte-identical. Per-arm GNU time,
RSS and repeated-arm load/cgroup memory are retained. Warm reverse-pair timing
is reported separately from the coldest first arm. Default-off integration
waits for these checks; no additional matrix or full-document rerun.

Balanced [42165624595](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42165624595)
passes atbf10b06d2: serial/parallel/parallel/serial wall111.21/82.38/84.06/116.36s,
with all76 emitted stage/score/ID/text files byte-identical across all4 arms.
Warm reverse pair116.36/84.06 yields1.38425 ratio; mean ratio1.36728. RSS remains
about5.18GB, while parallel user/systemCPU increase. This supports the opt-in
conversion scheduling on this worker; no full-document/general speed or quality
qualification. Only1 teacher row and2 IDs per arm; original numerical failure
is unchanged. The source-pin amendment preserves all historical receipt bytes,
and the nonpthreadWASM path explicitly excludes thread launch. Default stays off.
[Full balanced receipt](tests/results/qwen35-ocr/lightonocr3-4b-parallel-dequant/balanced-ab.json).

### Mixed step33 precision attribution — complete, decoded correction verified

Original source8eeb captures50actual stages; all34 IDs/score hashes remain exact
against178-row mixedBF16 source. Native headRNE AB42168142185/b988 preserves229
OFF artifacts/156IDs, whileON reproduces all178 source IDs/text/EOS. All47
nonhead step33 arrays are byte-identical. Read-only Ref42174566100/5222 completes
96raw stage comparisons plus26 same-causal-context official/mixed/native triples.
Embedding max0.000105858 becomes source-bit-exact withBF16RNE; firstbudgetfailure
is input_norm max0.0165167/RMS0.00256818. Later raw numerical debt remains: headON
max0.125/RMS0.0302963 and all178 scoreSHA differ despite exactdecodedoutput.
Actualhead401/1778 tie is18.5/18.5; independentRNE of all248,320OFF values exactly
equalsON vector. Row5 official→mixedBF16 max10.578125/RMS1.54315937 confirms
large quant-model loss without native implementation; mixed→native residual
max0.656324/RMS0.0785952. [All stages, triples, controls and source versions](docs/lighton4b-mixed-step33-results.md).
Artifact13483410105 preserves178source rows/all rawpaired stages/26official and
native rows90days until2027-02-04. Complete numerical failure is expected, no
setupfailure, inference or F32model in consumer. Runtimeagent owns gated correction;
no defaults/quality qualification. Official177 output remains different, observed
form remains excluded fromheldout/architecture selection. No additional jobs.

### Mixed full generation first differing token33

Authenticated original-BF16 mixed and native mixed have identical33-token
independent prefix. Source row33 has an exact top tie: IDs401/1778 both18.5;
Torch argmax selects lower401. Native F32 logits are18.551120758/18.558383942,
selecting1778 by0.007263184. Offline BF16 RNE maps both to18.5 and restores401.
Row32 still picks68100; row33 RMS0.0299801/max0.136086/cosine0.9999511. This
identifies an output dtype boundary sufficient for the first token difference,
without attributing all residuals to it or claiming later/full parity.

Next single hosted same-worker experiment tests HEAD_BF16 default-off against
on with full independent greedy cap256 (one teacher row each), preserving exact
original178-row mixed receipt and prior native156-ID EOS baseline. Model-free
RNE/special-value/lowest-ID/source-row tests must pass before model acquisition.
Selected step33 cached hidden/operator probes are test-only and their recomputed
layer0 hidden must match actual forward bytes. No source weights, prompt, EOS,
protocol budgets or existing gates change. Expected45–70min total,180min cap.

### Full mixed runtime head-output dtype A/B

[42168142185](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42168142185)
completes atb98883abe. Optional HEAD_BF16 output rounding reproduces all178
original-BF16 **mixed-recipe** IDs, EOS and686-byte text exactly (SHA c9075ce2…).
Gate-off reproduces prior156-ID EOS output, divergence33, and229 shared
stage/score hashes. All5 prepared inputs/29 vision stages remain exact;
66 prefill artifacts and47 selectedstep33 hidden/operator arrays are unchanged
across arms. RNE/NaN/Inf/lowest-ID/source-tie and explicit-off controls pass
before model acquisition. Full raw report and hashes are retained in
[the receipt](tests/results/qwen35-ocr/lightonocr3-4b-head-bf16/native-ab.json).

This establishes decoded runtime fidelity for the observed mixed form, not
unquantized-original or heldout quality. All178 score hashes still differ
from the BF16 mixed source; actual row33 max0.125/RMS0.0302963/cosine0.999949698
fails the unchanged strict budget. Against the unquantized BF16 original,
firstID difference25 persists, raw CER improves197/656→180/656 (30.03→27.44%),
and WER remains40/90 (44.44%). No full178 numerical acceptance claim.

OFF156tokens takes1388.25s/RSS5,185,196,032B; ON178tokens1561.55s/5,185,175,552B.
Different completion lengths prevent a speed interpretation. Gate stays
default-off, no release/default/model alias change. Existing historical
source-pin amendments and15git-verified frozen receipt pins remain intact.

The [pinned upstream blueprint audit](docs/lighton4b-upstream-blueprint-audit.md)
compares llama.cpp`bbc2e4b65705132843b9d142f4471dfb8085b233` and official
Qwen3.5-4B geometry without inference. It finds no demonstrated missing native
GDN/attention operation. Upstream's tiled V-head storage permutation and
pretransformed A/RMS parameters differ from our HF-order runtime contract; they
must not be copied selectively. All4096 lane indices pass the integer layout
control. UpstreamQ4_K_M protects selected FFN-down/V tensors; our frozen
mixersQ8/FFNQ4 is a different policy. Any next recipe needs separate calibration,
actual importance-vector coverage and heldout decoded/EOS evidence after
same-weight arithmetic controls. No runtime or recipe change, CI or release.

## 6 November: bounded Q8 restoration sensitivity measured

[Five-arm calibration42185018279](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42185018279)
at`67f47d435` completes table/Arabic only; heldout receipt/letter untouched.
Exact donor groups0/152/32/96/248 and payload hashes were frozen before forward;
all248 loaded base/donor pairs and475 protected tensors pass. Table first-score
RMS Q4/mixers/down/FFN/fullQ8 is0.706260/0.654575/0.650900/0.632844/0.0712989;
Arabic0.364631/0.293539/0.325577/0.291611/0.0394947. Mixer/fullQ8 fix table's
observed two-token`<figure` prefix; down/FFN do not. All strict score gates still
fail and no full decoded/EOS qualification follows. First recorded decoder
response is block0; mixer block0 max/RMS0.155319/0.00558722(table),
0.110185/0.00433838(Arabic), growing through32 blocks. These are changes versus
nativeQ4, not original internal stages or operator attribution.
[Complete evidence](docs/lighton4b-restoration-sensitivity.md) preserves timing,
firstscore/block hashes,predeclared protocol and90-day remote arrays. FullQ8
reduces RMS about90%, while selectiveFFN restoration alone is insufficient on
table; further policies require separate calibration/source controls. Current
owner has noQ6 support. No production admission/runtime/default/release change.

### Corrected plain Q4 remains capped and unqualified

[Native42183620520](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42183620520)
completes execution at444386169 using the immutable plainQ4f873eb3d… payload,
all verified vision gates and BF16 head output (mixed gate0). Five prepared
inputs and29 vision arrays match the frozen original exactly; head RNE/gate
controls pass. The independent generation still hits256 tokens without EOS,
ending in incomplete HTML `<td`. All256 IDs and581-byte text (SHA9b2b5352…)
are identical to historical native42001333207/fd150b98, before vision/head fixes.
This is a preserved quality failure, not a fixed plainQ4 result.

The authenticated **same-weight BF16 first row** (048fd683f/03119ea4…/e59d6054…)
already selects20353 `<table`, matching native and differing from unquantized
original27 `<figure`. Original figure/table margin+2.125 becomes−1.0 under Q4
in the genuine original code: the first layout regression is weight-induced.
Corrected native versus same-Q4 BF16 firstrow max0.15625/RMS0.0267200/
cosine0.999943264 still fails strict tolerance. Versus unquantized original,
max2.453125/RMS0.587978416/cosine0.976136772 fail; decoded rawCER543/656
(82.774%) andWER89/90(98.889%) remain unchanged.

Native time2618.62s, peakRSS4,526,112,768B. One teacher row and all256 independent
greedy rows are retained remotely, with complete hashes in
[the native receipt](tests/results/qwen35-ocr/lightonocr3-4b-corrected-plain-q4/native-report.json).
New full same-weight BF16 source attempts rejected an originala4→02ca baseline
drift before quantization despite exact723 original tensors/five inputs;
dual-vendor CPU-profile diagnostics are separate and never replace the frozen
a4/e59 anchors. No full same-weight reference admission, EOS/document, heldout,
strict score, default or release qualification follows.

## 6 November: mixer architecture partition measured

[Six-arm42187953019](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42187953019)
finds table prefix fixed by Q8GDN120,not full-attention32 alone. Table first-score
RMS baseline/GDN/attention/mixers/mixers+down/fullQ8 is
0.706260/0.642260/0.664900/0.654575/0.558216/0.0712989;
Arabic0.364631/0.336366/0.327429/0.293539/0.256652/0.0394947. All12strict gates
still fail; two-token prefixes only,heldout untouched. Attention-only preserves
blocks0–2 bytes and first responds at3; GDN responds at0. Repeated controls versus
first panel pass198/198 fullscore/layer hashes. All248 donor pairs/475protected
hashes and5prepared-input hashes/case pass. [Evidence](docs/lighton4b-mixer-partition-sensitivity.md)
retains raw hashes,timing,stage magnitudes and the disjoint projection classes of
GDN120: QKV24,Z24,a+b48,out24. Next calibration question can split these classes
with high-precision controls; no production/model/default/release promotion.

### Unchanged Q4 full original/native mechanism comparison

The [authenticated full Q4 comparison](docs/lighton4b-plain-q4-full-results.md)
uses sourcebd8759304 with exact frozen Intel originala4/Q4e59 anchors and all
723/249/474 hashes. Genuine BF16 Q4 independently generates256 tokens/noEOS and
an incomplete HTML table, reproducing the main format/cap change inside the
original framework. Corrected native42183620520 matches171 IDs, then differs;
raw native agreement against genuine Q4 is CER110/583 and WER17/48. This is not
absolute OCR accuracy, EOS completion or a quality promotion. Existing row171
vectors show source27287=20.5 versus1058=20.375, while native ties both20.5 and
correctly selects1058. RMS0.03414869 remains; no hidden/operator arrays at171
exist, and F32-dequant versus BF16-rounded parameter representations remain
separate. All three source-profile failures and the measured AMD/Intel split are
retained. Next is complete read-only archival and, only if authorized, one
observer-neutral same-prefix172-token stage replay; no new inference is dispatched.

The read-only [Q4 archival consumer42192667516](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42192667516)
finishes with expected numerical failure and reportstatus`compared`: actualRef
controls pass, all172 shared-causal rows fail retained budgets, and all256 source
rows plus172 native rows are remotely preserved90days in artifact13491795001.
No inference runs. RMS is nonmonotonic: row0=.02672002, row125=.49875835
(max3.03125, cosine.98704768, samewinningID), row171=.03414869
(max.203125, firstIDdifference). These are retained numerical negatives, not
uniformly small residuals. Future observer-neutral attribution should capture125
and171 with actual inputs/weights; no hidden/operator arrays exist at either row.

## 6 November: GDN projection-class screen measured

[Eight-arm42191354208](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42191354208)
completes table/Arabic calibration only. Table first-score RMS Q4/QKV/Z/a+b/out/
GDN/mixers+down/fullQ8 is0.706260/0.668973/0.698002/0.707848/0.616934/
0.642260/0.558216/0.0712989; Arabic0.364631/0.348032/0.357053/0.364840/
0.352079/0.336366/0.256652/0.0394947. QKV/Z/out restore table's two-tokenprefix;
a+b does not and slightly worsens both RMS values. Output-only24 adds125829120
bytes and is best table singleclass,while QKV is best Arabic singleclass.
All16strict original score gates fail; heldout/fullEOS untested. Controls248donor/
475protected plus5inputs/case pass; repeated264/264 score/block hashes match
prior panel. [Evidence](docs/lighton4b-gdn-projection-sensitivity.md) retains
all32 stages,magnitudes,hashes,timing and90-day remote arrays. A separately named,
fixed Q4_K+24GDNoutputQ8 exploratory recipe can next receive complete calibration
output comparison; it is notQ4_K_M and does not qualify a model/default/release.
### Optional dequantized text weight dtype isolation

A separate default-off BF16_QUANT_WEIGHTS experiment casts only admitted named
Q8_0/Q4_K text weights to BF16 then back to F32 in existing transient buffers.
It covers ordinary matrices, gathered embedding rows and tied head tiles;
protected F32 vision/norm/conv and unrelated types/names remain untouched.
No quantized storage change or full-model F32 cache. Full4B decoder caches
record the mode and reject toggles between cached steps. First hosted gate
is checkpoint-free projection/embedding/streamed-head byte equivalence to
independently rounded F32 matrices, explicit-off/storage controls and genuine
positive cache-toggle controls with the existing shared synthetic decoder.
Historical synthetic numerical rejection remains separate, unchanged and
insufficient for checkpoint qualification. Source-fed actual weight hashes
and operator inputs are next; no full generation or speed claim yet.

Focused [42196101066](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42196101066)
passes16 dequantized-weight/operator controls and353 decoder controls including
valid cache-mode toggle rejection at7ff9d2ded. The separate synthetic F32
numerical comparison still rejects prefill.cache.21.recurrent, with its full
original receipt unchanged/preserved; this is not waived or required to qualify
the optional storage-dtype mechanism. No checkpoint or full-model storage.

Next one hosted source-fed test streams all249 actual plainQ4 tensors in
≤65536-element chunks, hashes raw and BF16 values against the authenticated
03119ea4 oracle, and feeds the admitted5aa5a802 step33 embedding/head/FFN inputs
through OFF/ON/OFF-repeat operators. Selected sharedQ8 embedding/head and Q4FFN
source weight hashes must agree across oracle/trace. Exact source embedding and
gate-off repeat are required; all projection numerical residuals are reported
without threshold waivers. No autoregressive generation or speed/quality claim.

The separate plainQ4 full producer444386169/42183620520 is now retained with
this controller: corrected vision+head still yields the identical256-ID capped
table as historical42001333207, noEOS. Its unchanged reportc726b09d… and genuine
BF16 plainQ4 full reference1096b5f0… at4939c9a6e70a6651fa6072aab71665a30db0c71e
remain separately frozen. First171 native/source IDs agree before a BF16 tie
residual; no unquantized-original quality or document/EOS qualification.

### BF16 dequantized text-weight isolation

Checkpoint-free [42196101066](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42196101066)
passes16 projection/embedding/head/gate/storage checks and353 decoder controls,
including valid cached-mode toggle rejection. The separate synthetic original
numerical rejection remains preserved atprefill.cache.21.recurrent; no waiver.
Actual source-fed [42198497821](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42198497821)
atbe9eb625b verifies all249 raw quantized and BF16 weight hashes against the
authenticated original oracle, in≤65536-element chunks, including tied embedding/
head. Source-fed ON embedding/up/down arrays are byte-exact; gate differs1/9216
(max0.0004883), head24/248320 (max0.03125/RMS0.00007093, still strict failure).
OFF-repeat raw bytes are identical. Time38.49s/peakRSS2,928,726,016B. These fixed
source inputs isolate weight dtype; no generation, speed or quality claim.
[Full receipts and hash proof](tests/results/qwen35-ocr/lightonocr3-4b-bf16-weight-precision/source-operators.json).

Next one real same-Q4 image OFF/ON smoke uses BF16 head and verified vision,
1 teacher score plus independent16-token cap per arm. OFF must reproduce all
shared frozen correctedQ4 stage/score bytes and16IDs; prepared/vision/positions
stay exact across arms, ON embedding must equal independent BF16 RNE of OFF.
The new native-only weight option stays off on WASM; a standalone simulated
preprocessor guard runs before model staging, explicitly not a WASM runtime test.
Existing source pin chain and cache controls remain intact. No full Q4 quality
claim follows from this bounded smoke; integration waits for its checks.

### Real plainQ4 weight-dtype smoke: partial negative

[42200784414](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42200784414)
completes at4bd327394 with BF16_QUANT_WEIGHTS OFF/ON. OFF reproduces87 frozen
correctedQ4 shared stage/score hashes;34 prepared/vision/position artifacts
remain identical across arms, and ON embedding equals independent BF16 RNE.
Both produce the same16 IDs, matching the genuine same-Q4 source prefix,
ending in partial `<table>…<th` without EOS. No full-document test. The
standalone simulatedWASM preprocessor guard passes and disables this native
oracle option there; no actualWASM runtime qualification.

Same-weight BF16 firstscore RMS changes0.0267200→0.0257732, but max error
worsens0.15625→0.1796875; both fail unchanged strict tolerance. Against the
unquantized original, ON RMS0.5882684/max2.46875 also fail. This option is not
a plainQ4 quality fix. OFF takes195.46s, ON417.00s (observed cost, not a speed
benchmark; serial-first/cachewarmth uncontrolled), peakRSS4.525/4.522GB.
The gate stays default-off, with immutable quant storage, bounded transient
weight/row/tile conversion and cached-mode toggle rejection. All historical
source pins/negative evidence remain unchanged.
[Full measured receipt](tests/results/qwen35-ocr/lightonocr3-4b-bf16-weight-precision/native-smoke.json).

## 6 November: named24GDNoutputQ8 full calibration improves but remains negative

[Actual four-run42199032449](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42199032449)
at26e6ae663 finishes EOS for both Q4/candidate on table/Arabic. Candidate table
CER441→224edits/607(72.65%→36.90%),WER99→61/106(93.40%→57.55%),matchingprefix0→36;
212→228tokens versus222original. Both Arabic outputs exactly match6original
IDs/text/EOS. Strict firstscore budgets still fail; table remains wrong. Verified
file4156787616bytes SHA40e54560ed349c077100c4e39276d29c02b98d6bec3611ac7b3a88d5a771c710
keeps699payloads and replaces24wholeout matrices. All723 producer hashes,112recipe
controls,48parallel cases and132serializedsmoke SHA pairs pass. Independent raw
ID/text and character/word edit audits reproduce metrics.
[Evidence](docs/lighton4b-gdn-out-full-calibration.md) records complete decoded
outputs,source/protocol pins,RSS/time and remote90-day candidate/arrays. No broader
qualification or default/release follows calibration. Next one bounded job must
first independently rehash whole prior archive/candidate/all723tensor payloads,
then unchanged candidate versus plain baseline on heldout legacyhandwritten_letter,
which is actually an A/logo65-tokenEOS source,not representative paragraph OCR.
Receipt stays deferred/capped. Coordinate latest PR1554850481ba before integration;
current model measurement remains frozen26e6ae663.

### 6 November2026 — unchanged GDN-out recipe heldout diagnostic completed

[42209944112](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42209944112)
at0effa01fd5 freezes calibration engine26e6 and verifies the complete prior
archive/model,723 payloads,1004 F32 arrays and four fresh calibration closures
before the predeclared A/logo case. Both Q4 and unchanged24-out-Q8 candidate
produce `A`/EOS in2 IDs; original BF16 has65 IDs and a figure description.
RMS improves0.643224→0.597031 but decoded agreement does not improve; both
CER215/216 and WER37/38. Native105.98/105.96 seconds, RSS4,523,798,528/4,647,583,744.
[Full evidence](docs/lighton4b-gdn-out-logo-heldout.md) preserves independent
source/raw-text metrics and closes prior whole-archive rehash TODO. Legacy
`handwritten_letter` is a red A/logo, not paragraph OCR. Receipt remains untouched
and originally capped; no promotion. Any next candidate/heldout or integration
requires separate coordination and preservation of the frozen source/gates.

### Actual original-BF16 selective Q6 candidate: measured calibration only

[Q6 conversion/screen42212846887](docs/lighton4b-q6-candidate-screen.md) atc3d6b5f88
builds4,195,863,232-byte candidate76911f05… by direct original-BF16 quantization of
32 matrices and691 byte-exact copies, with Q8 tied head and full723/native/Python
hash audits. Old plain first-score controls match exactly. Table RMS.70626033→
.70573124 barely changes while maxerror4.22656→4.35938 and original-token
probability.40558→.27142 worsen; Arabic RMS.36463124→.31669830 and probability
.87177→.90418 improve. First tokens are unchanged; all4 cap1 withoutEOS and strict
Ref comparisons fail. No complete decoded/heldout quality or default promotion.
Initial Q6 loader failure and713-pass/converter proofs are retained. Candidate and
raw native first-score/prefill data are90-day remote artifact13500128433; no hub
upload or further model job. Current decision is whether this mixed calibration
screen justifies any later evaluation, separately from the held-out lane.

### Fixed24 GDN-output Q6 screen: first table token restored, full decode pending

[Actual42219710049](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42219710049)
at10d3fad88 converts24 matrices directly from original BF16, copies699 payloads
exactly including the Q8 tied head, and passes both immutable Q4/Q8-output score
controls on table/Arabic. [Complete evidence](docs/lighton4b-gdn-out-q6-first-score.md)
preserves all723 audits,700 new/713 old Q6/112 Q8-output model-free controls and
six actual strict-score failures. Table first token changes20353→27, matching
original; RMS .706260→.604549 (Q8-output .616934), original-ID probability
.405578→.544192. Arabic keeps67321 but original-ID probability worsens
.871767→.840039; RMS .364631→.359155. Every arm is cap1/noEOS, so the complete
table is not yet proven fixed. All protected vision/input hashes match; first
retained difference is decoder layer0, with actual magnitudes/errors preserved.
Candidate83e065c4…/4,095,839,136 bytes and raw arrays remain remote90days in
artifact13503268909. No heldout, F32 model, new reference forward, model-hub upload,
default or release change. Next: review one bounded full-generation calibration
worker for this exact candidate against frozen original/Q4/Q8-output decodes.

### Exact24-Q6 full calibration: equal Q8 decodes, residual original disagreement

[Full42223984643](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42223984643)
at30c2332da passes the700 controls and both smoke/full70-stage/prefill/argmax/EOS
barriers. [Complete evidence](docs/lighton4b-gdn-out-q6-full-calibration.md) records
Q6-output24 exactly matching retained Q8-output24 IDs/text/EOS on table228 IDs and
Arabic6 IDs, both under cap256. Arabic is exact genuine BF16. Table remains
non-exact at ID36: CER224/607=.369028, WER61/106=.575472 versus genuine BF16,
compared with plainQ4 .726524/.933962. All234 Q6/Q8 raw score hashes differ;
six strict first-score negatives remain. This is decoded agreement, not numerical
parity or human OCR accuracy. Candidate83e065c4… saves60,948,480 bytes versus Q8;
full raw scores remain90days in artifact13506428243. Q6 observed table/Arabic
seconds1085.18/76.67 and peak RSS4.526/4.535GB are retained; older Q8 workers are
not a controlled speed comparison. PR155 head90d2 was reverified; policies stay
default-off. No heldout, release/model alias, new reference forward, full F32
model, cap waiver or further model job. Remaining original-table disagreement
and Arabic probability regression remain explicit limits.

### Fixed-Q6 observed-logo diagnostic: decoded disagreement unchanged

[Post-selection42230729575](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42230729575)
atc7e6720ab preserves the frozen24-output83e065 candidate. [Full negative evidence](docs/lighton4b-q6-logo-post-selection.md)
records Q6 returning exactly prior Q4/Q8 `A`, IDs32/248046, primary EOS/no cap,
versus the65-ID BF16 caption: CER215/216=.995370, WER37/38=.973684.700 controls,
70-hash table anchor, actual154-token/560-patch input admission and36 protected
logo stage hashes pass. Q6 first-score RMS.593816 (Q8.597031/Q4.643224) and
original-ID probability.091132 do not repair output. Layer0 Q6/Q8 RMS.001250457,
max.01825738 and magnitudes are retained, with163.11s/4.585GB peak RSS. Raw arrays
remain90days in artifact13510375701. This case was already observed: explicitly
post-selection, not clean heldout or representative handwritten-letter OCR.
No recipe change, quality/default/release promotion, F32 model or new reference
forward. Next bounded work is source/tool integration for reproducible BF16→Q6
conversion and the tested closed harnesses in existing PR155; evidence stays PR157.

### Default-off exact selective Q6 LightOn4B candidate

User-requested Q6 support is prepared separately from the running calibration
source. [The candidate](docs/lighton4b-selective-q6.md) gates Q6 ownership and
native admission behind`CRISPEMBED_LIGHTON4B_Q6_K`, an exact custom marker,
UINT32 M-header15 and full32Q6/216Q4/1Q8 layout. The tied Q8 output and474F32
protected tensors remain explicit; old recipes stay unchanged. Selection follows
pinned llama.cpp value-family/FFN-down higher-bit layers, with the Q8 tied-head
exception clearly labeled. Source must original BF16 or unquantized F16, never
Q8→Q6 requantization. Model-free controls cover independent Q6 scalar decoding,
actual projection/BF16 conversion and header/type negatives; one bounded hosted
model-free build is next. No model job or quality claim before calibration review.

Initial Q6 model-free42206305308 compiles all targets but fails control703:
actual project_rows_cpu still rejects Q6 while full projection/dequant controls
pass. The negative is retained. Both streamed projection and grouped-GDN type
validators now gain the same default-off native Q6 admission, with explicit
stream and synthetic grouped prefill/cached-decode equivalence tests. One bounded
model-free retry follows; no checkpoint or calibration job is started.

Q6 structural/operator controls now pass713 in42207472045, with old native/mixed/
BF16 controls and native/preflight builds retained. Initial negative42206305308
remains preserved. Guarded Q6 support is ready for scoped PR155 integration;
actual candidate conversion/calibration remains pending the current recipe review.
No Q6 model job has run.

### Integrated default-off24-output Q6 and verified Q8 native admission

PR155 selectively incorporates tested source10d3fad88 owner/typed metadata/profile
selection/preflight and the700/112-check C++ fixtures, preserving old713-check32-Q6
and all earlier gates. Exact635be5d9 ancestry and currentmain were verified first;
no conversion worker or reference probe is added to runtime artifacts. See
[native policy details](docs/lighton4b-gdn-output-native-policies.md). Hosted
42218056668 and actual42219710049 supply the unchanged-source controls. No default,
registry, release, EOS or full-decoded-quality promotion: separate calibration
full generation remains pending; PR157 retains all score negatives and provenance.

### Reproducible BF16→Q6 tooling integrated with the guarded native owner

PR155 now carries the exact tested streaming row helper/converter and closed
32-Q6/24-output first-score, full-calibration and observed-logo harnesses, plus
source protocols and scoped controls. See the
[end-to-end reproduction guide](docs/lighton4b-q6-conversion-and-calibration.md).
Fresh Q6 weights come directly from original BF16; protected quantized payloads
and the Q8 tied head are copied exactly. CMake's helper staysEXCLUDE_FROM_ALL;
production artifacts gain no reference probe or model alias. Workflow changes
are four exact read-only/manual selectors plus Q6-only retention routing; all
unrelated jobs, steps and gates remain intact. Source files match the tested
c7e6720ab tree, with compiled runtime hashes pinned to10d3/90d2. Calibration and
logo evidence stay in PR157, including the remaining table/known-logo negatives.
No additional model job, default/quality/release promotion or model-hub upload.


### External-text imatrix format/coordinates verified on Kaggle CPU

[Complete verification](docs/lighton4b-imatrix-verification.md) preserves the
cancelled queued GH job and Kaggle v1/v3 fixture negatives alongside v2/v4 passes.
Actual C++ means match all248/897,024 normalized values, including24 inverse V-head
input permutations. Eight Python controls, strict production target rejection,
legacy valid loading and no-silent-fallback checks pass; no weight quantization
or model forward ran. Public header census distinguishes plainQ4 from publisher
Q4_K_M (216Q4+33Q6 including head), separate F16 projector and external-text
calibration. Publisher English KLD is not OCR evidence. Source corpus contents,
license and calibration source weights remain unauthenticated; no pretrained image
imatrix is assumed. Next is reviewed Kaggle-only fresh-source weighted plainQ4,
with exact unweightedf873 control and248 actual application checks, preserving
protected tensors/gates and all reference/model-quality limits.

### Independent upstream llama.cpp CPU baseline completed on observed cases

[Full source/result evidence](docs/lighton4b-independent-llama-baseline.md) pins
upstream6c01da627, publisher8406c78c and testedworker4d2184ede. Authorized Kaggle
CPUv3 finishes all9 Q4_K_M/Q6_K/Q8×form/table/Arabic arms with exact original
prompt-ID hashes and geometry, no original rerun. FullQ6 table222IDs/text/EOS
and Arabic6 exactly match BF16; form still154/656character edits. Q4M form170EOS
189edits improves over historical capped plainQ4 but uses different weights/vision;
Q4M table256cap/noEOS315edits remains negative. Q8 table223EOS10edits and
form160EOS140edits remain nonexact. All Arabic exact. Independent raw hashes,
EOS/cap,27output hashes and full-matrix edit audits pass. No same-weight/operator,
human accuracy or broad qualification claim. GH cancellation and Kagglev1/v2
setup failures preserved; no new GH dispatch or PR/default/release/model upload.
Next bounded work requires a separately frozen conversion/arithmetic attribution,
not promotion based solely on these observed three-case outputs.
### External-text weighted plain Q4: verified application, partial decode negative

[Complete calibration evidence](docs/lighton4b-imatrix-q4-calibration-results.md)
retains the initial Kaggle ensurepip failure and the authorized source 3ee2b69dd
retry. Regenerated f873 and both frozen first-score hashes are exact. All 248
actual applications/normalized mean hashes and 475 protected payloads pass;
all 248 Q4 projections change, tied Q8 head/vision remain exact. Candidate
65fcdbd4… (4,030,958,240 bytes) is retained privately in Kaggle output with full
producer SHA, Range-verified bytes and all 734 output paths. No GH dispatch,
F32 model, model-hub upload, recipe search or heldout claim.

Table first ID 20353→27 matches BF16 and one-position KLD improves .181511→.125953;
raw RMS worsens .706260→.865078 due in part to a logit shift (centered RMS improves).
Arabic KLD improves .030166→.015504; all 6 full IDs/EOS/text remain exactly BF16,
CER 0/12 and WER 0/2, also matching retained Q4/Q8. Table full inference hits the
strict 45-minute child limit after 225 score rows 0–224, with no generated IDs/text
or completed-EOS summary; no table CER/WER or decoded fix is claimed. All raw
negative/status flags are retained and their incomplete-run meanings explained.
Independent read-only arithmetic and source/hash controls pass. No retry or
extra inference; further table completion/quality qualification remains pending.

### Publisher source-revision declaration correction

The bounded publisher Q4_K_M header declares official b710 in `general.name`;
[the correction receipt](tests/results/qwen35-ocr/lightonocr3-4b-publisher-declared-source-revision.json)
pins the exact original spelling, header/range hashes and full LFS identity.
Earlier wording that the revision was undisclosed was too strong. A declared
revision is not independent source tensor-content verification, and does not pin
the producing converter/quantizer commit or calibration corpus. Old raw evidence
and its hashes remain unchanged; no quality, same-weight or release promotion.

### Physical upstream import audit completed; runtime bridge next

[Authorized CPU audit5199609f4](docs/lighton4b-upstream-physical-import.md)
verifies all249 actual Q4/Q6 matrices native/independent F32 hashes bit-exact,
426 frozen name/shape/type mappings,96 lossless row maps and168 out-dot bridges.
Out-column128/256 block incompatibility is confirmed; negative unpermuted dots
err0.00356691–2.58265. Inverse RMS subtraction loses4 values and inverse A log
loses106, so physical source gamma/A must be consumed directly; conv/dt/linear
norm inverse maps are exact. No inference/F32 model/requantization or quality
claim. Root authorized narrow default-off runtime/import implementation plus
focused Kaggle controls; coordinate owner/header integration with the separate
weighted-HF recipe and avoid duplicate expensive workers. Same-source decoder
comparison must freeze F32 head output (HEAD_BF16=0), not silently reuse the
genuine-BF16-oracle head cast. All old alternatives/defaults remain unchanged.

### Format6 physical import controls pass; same-feature decode next

[Focused Kaggle controls](docs/lighton4b-upstream-physical-import.md#format6-runtime-and-no-checkpoint-controls)
at0610af26d pass557857 physical checks,1147 HF-weighted,713 oldQ6,84 tied-head,
39 publicfence with four actual header-only public rejections, all native/mixed/
BF16 legacy controls and actual native-document/preflight builds. Six Python
transport/header/map cases pass. Initialv1 missing-protocol setup failure remains
retained;v2 compiles/tests without checkpoints. All19 actual source blobs and30
small outputs independently rehashed. No full imported candidate or decoded
quality proof yet; current goal remains matching actual upstreamQ4M outputs.
Next source-fed upstream MTMD feature+native decoder and composed three-case
comparison are separately pinned and queued after the weighted candidate job.
No default/alias/release/public admission or full F32 model.

### Guarded 33-Q6-head capability and public no-ship boundary verified

[Complete model-free evidence](docs/lighton4b-imatrix-q4km-controls.md) preserves
Kaggle namespace/link fixture negatives and source 6d751828e PASS: new 1,147,
old 713/700/112, independent head 84/65,792 values, public boundary 39, all 248
importance hashes and 15 historical source pins. PR155 integration 69abebb7e
merges main additively and preserves 21 tested source blobs; raw upstream qwen35
and experimental formats 5/6 reject before public backend/payload loading, with
no registry/release alias or shipping approval. A later allocation-reuse
preflight 11131b7fc stops before any checkpoint; its 31 raw logs remain, and the
quality producer a4f2c908f restores original streamed arithmetic. Original-F16
one-pass weighted 216-Q4/33-Q6 and complete table/Arabic decoded evaluation remain
pending; the previous 225-row timeout is not decoded-quality proof. No GH job,
F32 reference model, heldout read, new PR or quality promotion.

### Weighted Q4KM-style candidate first-score evidence — 7 November

[Producer receipts](docs/lighton4b-imatrix-q4km-candidate-results.md) preserve
actual sourcea4f2c908f, bootstrap0f53bde5, controller1,796.45s and candidate
SHA5d133ae02c12611572c02e2d43bd06f4fecc5e059f94709a13bdb36458fadb29
(4,041,905,312bytes). All248 weighted body applications,216Q4/33Q6/474F32 types,
723 payload hashes and474 protected equalities passed; both frozen null score
hashes reproduced. Table firstID20353→27, BF16-first-ID probability.405578→.503789,
but the prior weighted plain-Q4 achieved.590433. Arabic firstID67321 unchanged,
probability.871767→.858263; rawRMS.364631→.336954. Table rawRMS worsens
.706260→.776426; RMS and probability are not decoded-quality selection evidence.
No originalF32 model, requantization, heldout read, shipping/default or release.
All63 small files are retained with exact hashes; full candidate and rawhead stay
remote without an asserted fixed Kaggle retention expiry. Complete table/Arabic
continuation is running from sealed source191406b82 with exact preserved producer
binaries; separate post-selection form follows, then the physical same-weight lane.

Complete-decodev1 setup negative is retained with8 raw files: missing
`/usr/bin/time` stopped native process creation after authenticated runtime/model
and exact Arabic prepared inputs. Corrected sourcee822a6de8 replaces the external
timer with Python child resource accounting and checks native executable loaders,
argument guards and calibration asset paths before model copy. Three local
trust-boundary controls pass; one corrected Kaggle CPUv2 is submitted with the
same immutable candidate/binaries/precision and original budgets. No model rerun
for conversion, recipe change or decoded-quality claim.

Producer CPU metadata omission is explicit:4 logical/affinity CPUs and cgroup
quota400000/100000 are recorded, but vendor/model/flags are blank due to unstripped
`/proc/cpuinfo` keys. Raw receipts are unchanged and exact null firstscore gates
still pass. Future sourceb978b1cef strips keys and covers tabs with a fixture test;
no conversion rerun or inferred vendor follows from this metadata correction.

Read-only independent score consumer authenticates six selected BF16-expanded
rows and reproduces firstscore controls within1e-12, with no model/original forward.
Table centeredRMS.685013→.569416 and source||candidateKLD.181511→.137862
(prior weighted plainQ4.623312/.125953); Arabic centeredRMS.364349→.330996 while
KLD.030166→.032228 (prior weighted plainQ4.360166/.015504). These mixed one-position
posthoc metrics do not select a quality winner or compare with publisher corpus
KLD. Reproducible source8bae598d3 has3 focused mathematical controls; full decoded
calibration remains running on its immutable source, and the recipe is unchanged.

The [physical import setup review](docs/lighton4b-upstream-physical-import.md#actual-persisted-physical-import-and-initial-decoder-setup-negative)
now preserves the actual 723-tensor readback and full candidate hash, both built
executables and initial missing-PyYAML failure before either engine forward.
The corrected source-feature-only Kaggle retry is pending its measured result;
no decoded quality, performance or release qualification follows from this proof.

### Weighted Q4KM-style complete calibration — 7 November

[Full receipts/transcriptions](docs/lighton4b-imatrix-q4km-full-calibration-results.md)
from immutable sourcee822a6de8 finish table214IDs/EOS (no cap), CER160/607=.263591
and WER47/106=.443396 against frozenBF16, beating the pinned llamaQ4_K_M table
315/607=.518946 and88/106=.830189 with256cap/noEOS. Arabic6IDs/EOS/text match both
exactly (CER/WER0). CandidateSHA5d133ae0… and original producer binaries are fixed;
wholemodelrehash, five inputs/case,140 same-native-producer stage pairs and220 raw
vocabulary rows pass controls. Actual small token/text bytes and independently
recomputed distances are retained, with16 raw API files and exact hashes. Table
stilldiffers fromBF16 atID39 and has160char/47word edits; these are not BF16stage
parity or humanOCR accuracy claims. Controller3927.82s/table3676.83s/Arabic210.24s;
CPU/system/explicitlycumulativeRSS scope and earlier negatives remain preserved.
No new original/F32model, heldout read, recipe/default/shipping/release change.
Separate fixed-model post-selection form is running sourceb978b1cef/bootstrap0faac598…;
physical same-weight diagnostics proceed in parallel and remain separate.

### Named quantized-payload attribution — 7 November

[Read-only named comparison](docs/lighton4b-weighted-publisher-payload-comparison.md)
joins the original-F16 weighted723-payload audit with the completed physical
import:225/249 quantized tensors byte-identical after96 verified whole-row maps,
including all33Q6/tiedhead and192Q4 (2,552,432,640 bytes). Only24GDN out_proj raw
hashes differ (141,557,760 bytes), with HF versus retained physical column order.
Every native256-element block maps across2physical256blocks under the exact128
head-tile permutation; source/maps/all249namedSHA/type/shape/offset records are
retained. Raw out-hash differences are NOT a canonical dequantized-weight error
measurement or decoded-quality cause. Floating norm/A, vision inputs and actual
quantized-activation versus dequant-F32 arithmetic remain separate. No model,
quantization, reference forward, default or shipping change; fullform is pending.

### Weighted Q4KM-style form negative — 7 November

[Complete form bytes/review](docs/lighton4b-imatrix-q4km-form-result.md), source
b978b1cef/bootstrap0faac598, retain182 independentIDs/EOS (no cap), valid full
model/runtime/platform/input guards, but CER217/656=.330793 is worse than pinned
llama189/656=.288110; WER43/90=.477778 improves46/90=.511111. Both are mandatory,
so no aggregate/one-metric promotion: this fixedcandidateFAILS the all3 observed
floor, despite table/Arabic wins.13rawAPI files, actualtext/IDs, frozenreference
texts and independenthash/EOS/182-row-manifest/edit-distance review are saved.
Controller3030.72s/form2857.43s; CPUmetadata nowcapturedIntel4cores, cumulativeRSS
scope and previousmetadataomission remainexplicit. No neworiginal/F32model,
heldoutclaim, recipe/default/release/shippingchange. Root-approvednext bounded
lane is original-F16→24tiledQ4 tensorreproduction, then distinctHF-tiled-out tag
with699otherpayloads/HFgamma/logA unchanged andONLY outputactivationP; do not apply
physical-format6 scalar mode to HF tensors. No newmodeljob from this evidence.

### Physical same-weight baseline complete: no promotion

The [actual three-case source-feature decode](docs/lighton4b-upstream-physical-decoded-results.md)
is complete at frozen `ac34f72ca`: exact physical text/captured-feature/prompt
controls pass, but form174/EOS has202 character edits versus upstream189;
table256/cap has no EOS; Arabic6/EOS matches. Word edits improve on form, both
edit distances improve on table, but the required floor/completeness is not met.
All81 small raw outputs, full ID/text evidence, source/max-error magnitudes and
independent metrics are preserved; arrays stay remote. The separate arithmetic
smoke and actual-main primitive closure are independent receipts. No alias,
release, default, heldout or full-runtime-parity qualification.

Physical native-ops actual negative and actual-main trace closure are preserved in
[the bounded result](docs/lighton4b-physical-native-ops-negative.md):38 OFF stage
hashes exactly close to fresh ac34; ON firstscore worsens RMS0.1023485→0.1296631
and max0.576516→0.752944 despite faster ordered prefix timing. Cap2/noEOS is not
quality proof. Independent read-only closure verifies664 raw per-case hashes and
actual first4 input/RMS/QKV/Z/a/b plus first16 layer0 main output. Keep master off;
next is source-fed GDN/attention attribution and focused closed ablation controls,
not promotion or another unbounded model panel.

### LightOn4B tiled-output helper controls — 7 November 2026

Kaggle CPU 143168048/v1 at617534eff passed19 synthetic checks plus19 retained-bundle repeats and5 Python protocol tests in76.18s, with zero checkpoint/inference. [Receipts and limitations](docs/lighton4b-hf-tiled-out-controls-results.md) retain exact source/helper/runtime hashes. Original-F1624tensor reproduction is a separate pending gate; no new runtime recipe or quality promotion.

### LightOn4B actual original-F16 output-coordinate proof — 7 November2026

Kaggle CPU143168450/v1 at24208e2ac reproduced all24 old-HF payloads and all24 publisher-tiled payloads directly from immutable original F16, with48 statistics hashes and72 independent dequant hashes exact,294.67s/no forward. [Full evidence and magnitudes](docs/lighton4b-hf-tiled-out-controls-results.md) preserve canonical weight RMS0.000596409/max0.0468936 and slightly worse tiled unweighted source RMSE. The remaining24 packed differences are coordinate-dependent quantization; no decoded promotion follows. A distinctly gated HF-only output-layout candidate/699 protected-payload audit and decoded tests remain next.

### Same-input GDN localization completed; no production correction

Corrected operator-only Kaggle `143170539/v2`, source `0bbe9d876`, passes
actual native helper/state, first-sixteen actual attention and all six observer
neutrality byte controls. Raw convolution is exact; earliest SiLU RMS is
`1.04e-8` (max `9.54e-7`), and final gated post-norm RMS `8.23e-9`
(max `4.77e-7`). Backend controls have tiny nonzero differences. Initial v1
raw RMS comparison is invalid because fusion skipped its buffer; output flags
correct materialization and change only those source RMS hashes, preserving all
other stage hashes. No model/decode/full-F32-model job or production GDN change
was made. Source-fed native inputs, zero-state and four-vs-sixteen batch limits
remain explicit; see [raw evidence and source blueprint](docs/lighton4b-gdn-source-primitives-results.md).

[Six same-feature cap2 arithmetic ablations](docs/lighton4b-physical-prefix-ablations.md)
complete at7ccb0c468: all38 OFF/all golden hashes close; none improves firstscore
RMS (OFF0.1023485/all0.1296631/quant0.1287035/RMS0.1023507/layers0.1269996/
head0.1039377). Every arm is only `<figure`, cap2/noEOS. No promotion or recipe
selection; ordered timings cannot waive quality. Next bounded lane is actual-input
source attention/F16-cache/softmax primitive attribution, with no speculative
production change or full-model qualification claim.

### LightOn4B HF-only tiled-output native controls — 7 November2026

Kaggle CPU143171211/v3 atc89aaa4cb passed66,710 profile/type/metadata/permutation +39 full-width output/cache controls and all selected old recipe/physical/Q6/stream/public-fence controls,134.98s/no checkpoint. [Raw receipts and both preserved fixture negatives](docs/lighton4b-hf-tiled-out-controls-results.md). Exact runner/library bundle retained remotely. Next is independently audited699-protected/24-replaced candidate packing and full observed form/table/Arabic decode with adequate90min case caps; default/release/quality fences remain unchanged.

### HF tiled-output complete decoded negative (2026-11-07)

Kaggle CPU143174221/v1 completed atB2/C89 with candidateSHA`cc6ce27eded435b8ac278229a8c6ff553f1654d865ff14a1b67c597fa0ca5254`:699other payloads protected,24original-F16-proven tiled Q4 outputs exact. Form182EOS remains exactoldHF candidate andCER217/656 (llama189/656),WER43/90; table256cap/noEOS worsens fromold160/607,47/106 to237/607,70/106; Arabic6EOSexact. Independent rawIDs/text/EOS/Unicode-metric audit passes. No quality/shipping/heldout claim. Full report63a586c0 and allsmall artifacts/actualtranscriptions are preserved in [decoded results](docs/lighton4b-hf-tiled-out-decoded-results.md). Separate artifact-only common-prefix/stage/body audit pending, no new inference.

### HF tiled-output artifact-only causal audit (2026-11-07)

Kaggle143195841/v1 source0d90fd0b2 passes actual4GB model/all723payload hashes and independently authenticated699old/24original-F16 publisher payloads, allscore argmax/hash/finite controls. All3prefill inputs+positions exactold; earliest observed difference layer0 (tableerrorRMS0.00273095/max0.0423252, magnitudes0.202175→0.202302), layer31RMS0.0532514/max1.26601, firstlogitsRMS0.162988/max1.0. Formall182/Arabic6 causalrows compared; tableonly0..113 (firstselectiondiff303→430),142laterrows excluded. Full32stage/rawmagnitudes/counts and actualtranscriptions retained in [decoded negative](docs/lighton4b-hf-tiled-out-decoded-results.md). No new inference or same-weight originalBF16 parity claim; quality remains negative.

### Physical F16 full-form initial setup negative

The first full-form worker at `fb8a5ecf1` stopped before entering the model worker: a hosted `sitecustomize` warning polluted the stdlib guard test stdout. [Raw setup evidence](tests/results/qwen35-ocr/lightonocr3-4b-physical-f16-attention/full-form-v1-setup-negative/evidence.json) is retained. The one-line test isolation at `4a63d73be` passes all eight focused checks; numerical code, immutable weights/features and release fences are unchanged. The bounded retry is submitted; no decoded or speed result is claimed yet.

### Main SDK linkage and first real-WASM control

The actual native main archive now passes all five closed-helper link checks. The first Emscripten 6.0.2 control compiled the actual shared attention/helper objects, then failed final linking because its standalone harness omitted production `EMSCRIPTEN_SYSTEM_PROCESSOR=wasm` and excluded the vendor WASM quantizer source. [Raw native pass and WASM setup negative](tests/results/qwen35-ocr/lightonocr3-4b-physical-f16-attention/sdk-link-v1-negative/evidence.json) are preserved; `d7a35a13d` corrects only the harness profile and adds source-membership guards. No full WASM or decoded qualification is claimed.

### Physical F16 attention full-form measured result

[Authenticated full-form evidence](tests/results/qwen35-ocr/lightonocr3-4b-physical-f16-attention/full-form-v2/evidence.json): source `4a63d73be`, unchanged physical weights/features, frozen old-ON baseline 38 stages and both score rows exact. The new gate completes all 177 teacher positions and independent 167-token EOS generation. Against original BF16, native CER 175/656 and WER 45/90 improve on retained upstream 189/656 and 46/90 for this form. It remains numerically different (upstream first-score RMS 0.105889/max 0.558670), and is not release qualification. Full arm including teacher scoring took 241.94 s; sampled RSS 3,023,495,168 B. Independent teacher-row numerical review and same-configuration table/Arabic plus representative held-out/composed-vision gates remain pending.

### Actual native SDK and real WASM linkage verified

[Corrected Emscripten control](tests/results/qwen35-ocr/lightonocr3-4b-physical-f16-attention/sdk-link-v2/evidence.json) at `d7a35a13d` passes the actual main SDK archive link and real Emscripten 6.0.2 shared-decoder/helper closure plus Node execution (five checks each, 456.24 s). The public helper remains the unsupported closed stub; only the experimental decoder target receives the private ABI definition. This verifies linkage, not a complete OCR WASM artifact or model qualification. V1 negative remains preserved.

### Actual177 original-prefix teacher scores after physical F16 attention (2026-11-07)

Artifact-only Kaggle143200239/v3 sourcebcbd50b18 passes177whole-vocabulary originalBF16/nativehash+causalcontextguards, no inference. All43,952,640logits: RMS0.386425/max8.82935, original/nativeRMSmagnitudes2.28140/2.26667; meanKLD(BF16||native)0.0123239,169/177top1, nativeoriginaltokenprobabilitymean0.861789. Row0RMS0.335973/max1.60669;row1710.257192/1.35267;EOS1760.655251/3.33821. Pinnedupstreamonlyrow0 admitted(RMS0.105889/max0.558670,exactproducerclosure); no misalignedgreedyrowssubstituted. BothsetupnegativesV1/V2 retained, V3fourcontrols+independentaggregateauditpass. [Fullrawreceipts,magnitudes/probabilities/limits](docs/lighton4b-f16-teacher-results.md). Differentweight/vision/arithmeticdomainsremainexplicit; no sameweightparity/generalshippingclaim.

### Same-configuration table/Arabic calibration negative

[Raw calibration evidence](tests/results/qwen35-ocr/lightonocr3-4b-physical-f16-attention/calibration-v1/evidence.json) at `fa3aab156` reuses the exact completed-form binary, ten library/binary hashes, gate tuple and physical weight bytes. All 222 table and six Arabic teacher positions complete. Table independent generation hits cap256 without EOS: BF16 CER316/607 and WER88/106 versus retained upstream315/607 and88/106; this is not a qualification pass. Arabic completes six tokens/EOS with exact IDs and text against both references. Worker413.19s; table219.14s, Arabic13.90s. The original cap256 negative stays fixed; a separately frozen extended-token upstream/native table comparison is authorized to determine completion, without promoting the gate.

### Frozen held-out selection (2026-11-07; no inference)

Prepared [LightOn4B held-out v1](docs/lighton4b-heldout-v1.md) and its hashed-input [protocol](docs/lighton4b-heldout-v1.json): historical receipt, two-column page, owned inventory grid; two real documents plus one controlled table. Six source/gold hashes checked. No candidate outputs inspected or model jobs launched. Current LightOn4B cases, identical receipt aliases and derivatives excluded; historically used other OCR lanes, not pretraining-clean. German official-page reserve is explicitly outside primary quota. Prior visual annotations require expert-human adjudication, and embedded literary-text rights remain a distribution limitation. Execution blocked on generic cap1536/context2048 test driver with prompt<=512, exact source/binary/gate/prompt and geometry admission, licensing/reference review and separate hosted capacity authorization. Native composed vision is primary; source-feature decoder isolation cannot rescue a failed case. All three cases must independently meet actual upstream Q4_K_M CER/WER and completion, with positional inventory cell controls; no aggregate hides failures. Resource quotas and partial/raw retention are frozen.

### Composed projector executor controls (2026-11-07)

[Model-free hosted controls](docs/lighton4b-composed-vision-controls.md) source91025 passed actual supportedCPU/privateABI255297 and nine actual CLI guards, unchanged production/CMake bytes,116.32s. No model acquired/forward executed. Raw receipt52fd2c and file inventory preserved; no qualification claim. Next authorized observed-form paired composed/source-feature diagnostic uses same decoder and complete greedy or explicit cap; canonical projector weight/dtype identity remains unproven, actual upstream visual intermediates unsupported.

### Extended table completes but does not remove the regression

[Authenticated cap512 evidence](tests/results/qwen35-ocr/lightonocr3-4b-physical-f16-attention/table512-v1/evidence.json) at `f789609c2` completes upstream and native generation at 282 tokens/EOS. Native BF16 CER349/607 remains one character worse than upstream348/607; both WER97/106. The original cap256 result is not replaced. All old256 native raw-score hashes, all38 prefill stages and IDs reproduce exactly after the explicit test-driver-only cap opt-in; full upstream observer OFF/ON IDs, probabilities, decoded text and EOS are exact. Source69.47s/native182.16s on this worker are diagnostic timings, not a promotion. Actual loaded metadata confirms selected Q4 matrices use CPU_REPACK/extra while QKV Q6 and tied head use mapped buffers. A same-input operator probe must establish numerical consequences before any physical-only runtime fix; no global vendor change or release is authorized by this result.

### Observed composed-vision negative (2026-11-07)

[Paired form result](docs/lighton4b-composed-vision-negative.md) source8be/receipt1458: source-fed167EOS175/656char45/90word vsoriginalreference, composed194EOS259/65647/90, actualupstream189/46. Both floors fail for composed; no ship. Oldsourcefed allrow+38stageanchors exact, pairedpatches/textembeddings/positions exact, earliestcomparable mergedvision RMS.011237/max1.68147; firstscoreRMS.192548 vsfed.105889. Independentrawtext/IDs/edits and12 vector hashes checked; firstscoreRMS FP64 reduction differences2/1ULP explicitly retained, maxexact. Fullvectors remainremote. No human-GT claim or canonicalprojectorweight-equivalence claim. Hold additional table/Arabic model runs while tracing actual F16projector canonicalweights/precision and earliestavailable sourcevisionstages; implement only measured gated corrections.

### Projector-only attribution initial setup negative (2026-11-07)

[Preserved first attempt](docs/lighton4b-projector-attribution.md) source0f92/receipt5f684: standaloneCPP andmtmdcompiled, finalreference linkfailedobsolete-lcommon at250.86s. Build-before-transferguard stoppedall2GBparametertransfer/canonical/visionforward; no numericalstageclaim. Narrowreference-onlyc010 removesunneededcommondependency, no math/profile change. Preservefailurebeforeboundedretry.

### Physical Q4 repack route measured, integration remains experimental

[Operator evidence](docs/lighton4b-q4-repack-operator-results.md) preserves exact
source `3b41475c8`, raw receipt `4dc28c17`, two build profiles and bootstrap. All
five actual N16 raw projections close; preferred Q4 routes match across both
pinned backends while changing raw arithmetic slightly. Q6 N16 retains a
separate backend residual. No decoded attribution follows. Next is bounded
default-off physical buffer-cache lifecycle/source-fed verification, then
same-feature decoded comparison; current Q4 is not qualified.

### ProjectorV2 qualified evidence and observer invalidation (2026-11-07)

[PreservedV2](docs/lighton4b-projector-attribution.md): raw64eb/sourcec010 completes318.87s, canonical297/298 allauthenticated333.5Mvalues (198F32exact/99F16 max2^-25;287nativeF16roundexact/10edgecasesunresolved), actualsourceOFF/ONmergedbyteclosure and validpreprocessingRMS.000221817/max.0156863. Postcomputeintermediatebuffersalias, so rejectALLintermediatemagnitudes despite rawmeasuredstatus/nonzero/finalneutrality. CorrectedreferenceLIVEcallback+arithmeticclosures+RGB/resize/normalizationdecompositionpreparedc1ed, no productfix orqualityclaim; awaitpeerreview/boundedretry.

Physical Q4 repack initial hosted runtime controls at `26763167f` pass57
supported lifecycle checks and2 main closed-stub checks, then stop before
source-fed work on a reference-adapter missing-declaration compile error.
[Preserved partial receipt](docs/lighton4b-q4-repack-operator-results.md) keeps
that distinction explicit. Reviewed include/build-order repair `5f6dfb9f0`
leaves runtime bytes unchanged; one bounded retry is pending, with no model
inference or promotion.

Q4 repack cache retry source `5f6dfb9f0` passes the complete bounded control
worker (`c7130c6d`,491.644s): all30 actual-input OFF/ON projection bytes exact,
lifecycle57 plus255297/142/39/84/5/2 compatibility controls.
[Raw and independently qualified evidence](docs/lighton4b-q4-repack-operator-results.md)
preserves the initial compile negative and stale outer-bootstrap inventory
limitation. No model forward/decoded or new real-WASM qualification. Next is
the reviewed table512 OFF282row/38stage anchor then ON comparison; no promotion
until all observed/composed/held-out gates pass.

### Physical Q4 repack model negative: keep gate off

[Completed same-feature table OFF/ON](docs/lighton4b-q4-repack-operator-results.md)
source `f079dcec6`, receipt `5acbdab9`,684.813s: OFF closesall282raw/38stage
anchors and282EOS; ON295EOS regresses CER349→365/607 andWER97→104/106.
First-scoreRMS0.188629→0.202156; actual216-entry1.663GBquantcache/zeroF32
weightcache costs sampledRSS2.959→4.632GB. Alternative staysdefault-off and
unqualified, with no speed or quality promotion. NativepairedstageL0RMS
3.266e-5 growsL31RMS0.07623; actualupstreamtextinternalstageswerenotcaptured.
Prioritize composed-vision attribution/fix; do not infer a new text-kernel fix
from this negative. Preserve all raw text,IDs,receipts and immutable sources.

### Live projector V3 and precision-policy closure (2026-11-07)

Preserved valid live-callback projectorV3 receipt427b/sourcec1ed, all32 callbacks once, patch/position and FFN residual identities, actual upstream OFF/ON merged-byte closure. Independent17 small-array hashes verify source normalization/HWC→CHW and341 differing resize channels/max2. Dtype-aware audit closes198 F32 parameters exactly and99 native matrices/100 F16 source tensors after required rounding; V2's10 F16 mismatches were sourceF32 parameters incorrectly judged after an unnecessary cast. All297/298 canonical transforms close; original checkpoint identity remains unproven. Valid actual patch RMS.0008215/layer0 .003005/layer23 7.98955/merged .011237 locate growing arithmetic divergence; report-derived metrics and independent raw subset are distinguished. V2 aliased stage claims remain rejected. Separate default-off Pillow22/F16-matrix/F32-state production draft awaits hosted component controls and complete decode; no quality/default/release promotion.

### Gated vision model-free controls preserved (2026-11-07)

Source0eca's separate Pillow22/F16-vision draft passes690.72s hosted controls, raw31e6d6e5. Independent58hashes,8actual-upstream resize pairs and actualformRGB/packedpatch bytes all exactV3, closing earliest pixel/normalization divergence. Synthetic24block2×2 graph37/mainstub7/Pillow17+main17 pass; no checkpoint acquired, no actual-weight/decoded proof. Initial title/slug400 rejected submission retained. Published raw controls/cache/logs/bootstrap and limits; next pinned vision-only297tensor actual-stage worker must reproduce oldlegacy stages before comparing newsource-compatible output. Default gates/public release remain unchanged.

### Actual vision-component map-gate setup negative (2026-11-07)

Source d338 worker stopped131.69s at reference map admission: OCR flag was enabled after mapper call while controller correctly cleared inherited flags. All297 tensor SHAs/source precision policy and synthetic graph passed;1.334GBvision-only parameters staged, no actual-weight vision/text forward or stage metrics. Original raw760db939 retained privately/remotely; public redacted receipt/logs bind original+public hashes without access locators. Scoped b59e reference adapter gate-order fix and actual metadata-only sparse-map control run before transfer; same297 schema1de40, seven local tests and peer review pass. Production/GGML/CMake/numerical helper unchanged; retry remains new evidence, no promotion.

### Actual source-compatible vision byte proof (2026-11-07)

Corrected b59 component completed280.59s, raw039b024f: actual sparse metadata admission before1.334GBtransfer, all297tensorSHA/source-declared precision exact. All29legacy anchors remain exact; newPillow/F16matrix/F32state pipeline matchesALL28actual live upstream arrays (patch/position/embedded/24blocks/merged), RMS/max0. Independent9rawfiles18.2MB +full cross-manifest hash census pass; full73owned/28source remote rehash required before composed-form model staging. Ordered vision-only138.00s→15.47s/~1.50GBRSS is component evidence, not balanced/fullspeed proof. No text checkpoint/originalBF16/upstream rerun; no decoded/heldout/general claim or default promotion. Full composed form follow-up preservesold194EOS/allraw+text/vision anchors before only2gatechange; fixed167source-feature parity is measured independently.

### Corrected pixels-only composed form: observed positive, no shipping

[Full composed form](docs/lighton4b-composed-form-vision-results.md), source
`b98567cfd`, raw`aec0d0b1`,778.920s: old194EOS/all194score+38text+29vision
anchors close before onlyPillow/F16vision gates change. Corrected167EOS matches
all167 source-feature rows/text/IDs/EOS and28 actualsourcevision+processor
bytes. CER259→175/656,WER47→45/90 vsupstream189/46.73 componentmembers
rehashbeforeweights; Q4repack0/HEADBF160/F16attention1, same843e weights.
Initial24.18s missing-dependency setupnegative retained. One teacherrow; BF16
output reference isnot humanGT. No shipping/default/alias promotion; corrected
fullcomposed table/Arabic andrepresentativeheldout gates remain.

## Corrected composed table/Arabic closure

Source `a03412aeb` completed: merged upstream vision exact for both cases; native all282/6 score rows and38 text stages match frozen source-feature baselines. Arabic6EOS exact; table282EOS remains349/607 CER versus upstream348/607, WER97/106 both. No ship. See [results](docs/lighton4b-composed-vision-calibration-results.md). Next bounded lane is actual upstream text-stage attribution, not another vision change.

### Upstream text trace initial setup negative — 7 November 2026

[Preserved source9986 attempt](docs/lighton4b-upstream-text-trace-results.md) stopped before upstream build/model transfer/forward: an extra guard incorrectly equated canonical recompressed PNG bytes with original PNG bytes. All preceding immutable receipt/artifact checks passed. Narrow corrected admission must retain both hashes and require exact original/canonical/authenticated RGB pixels; six local controls pass. No intermediate, observer-neutrality or quality result yet; no release/default change.

### Provisional held-out executor controls (2026-11-07)

Source874728 model-free CPU controls pass632.16s, raw7b090c04; all28owned artifact hashes independently exact. Actual10CLI gates, synthetic24-layer vision37/F16attention255297, both native/upstream metadata adapter builds and18Python tests pass. No checkpoint acquisition or heldout forward. Freeze this receipt before case execution; require actual source/native IDs/modalities/3-axis positions and observed167 replay before any heldout forward. References remain provisional/unadjudicated with rights limits; no release/quality claim.

### First provisional held-out transport negative (2026-11-07)

Source6ec3 receipt attempt stopped799.77s on nativebase4GBHTTP read timeout after successfulcontrols/inputadmission, before candidate conversion/observed167/anyheldoutforward. Rawfailure/stack/controlmarkers/hashreview preserved. No heldoutoutput/qualityresult or othercase submitted. Scoped0d175 retry max3transportattempts keeps completeSHAverification, explicitWorkerDeadlinerethrow, integrityfailclosed and taskownedpartialcleanup; inputs/selection/scoring/arithmetic unchanged.

### Provisional held-out metadata axis negative (2026-11-07)

Authenticated0d175 retry stops993.23s beforeanyheldoutforward: promptIDs/modalities/geometry agree, but referenceadapter t,x,y differs actual6c01batch t,y,x. Actual256tokens/768F32positions:462scalars,231tokens differ,max21/RMS7.12262; correctedreferenceplanes byteexactnative. Nativeproductionpositions unchanged. Raw14e5b81b+smallmetadata arrays/primarysource hash preserved; independent49observedtextfiles andall167rows exactAEC0. Referencefixd8a addsdistinct-axisCLI beforeweights; fullbyteadmission retained. Noheldoutqualityresult; remainingcasesunsubmitted.

### LightOn4B live text trace closed; earliest operator route attributed —7 November2026

[Complete diagnostic/evidence](docs/lighton4b-upstream-text-trace-results.md): sourceOFF/ON all282 fullscore hashes/IDs/text/probabilities/EOS/vision/dispatch exact; completed artifact reader5a8 rehashes915files633MB. All86actualinput220160F32+3axes exact, first16norm exact. Actualtext4 Z/alpha/beta whole-outputSHAs close exactly to prior4dc preferredN4; nativeactualN16 closes to borrowedN16, withrawN4prefix exact. This proves earliesttext residual isactualQ4CPU_REPACK-vs-borrowed route, notweights/layout/BF16rounding. ImageQ6N72/native16 remainsseparate. WeightedhiddenRMS layer0 .0000403→layer30 .0528045 (86rows); croppedlayer31 .129631/finalnorm .299452; logits .188629. Sameprefix126 source3/native5 gapflip RMS.0603224. Both282EOS; nativeBF16edits349/607vsupstream348/607, words97/106both, actualtranscriptions9char/7wordedits apart. Preserve allsetup/readernegatives. Priorfullrepackdecodednegative prohibitsselective/defaultpromotion; next isboundedsource-fed/selectiveattribution withcumulativecontrols, no heldoutselection/releaseclaim. No newruntimefix ormodelinference inartifactanalysis.

### First complete provisional held-out receipt: negative floor (2026-11-07)

Correctedd378 V3complete2104.71s/raw8bf1ebbd: allfourEOS, fullsourceOFF/ONneutral, observed167/38anchors andactualinput/positionbyte-seal pass. Actualmergedvision2,478,080bytes exactsource; nativepixels/sourcefeature all469rowhashes+IDs/text match. Source465EOS contentCER24/768 WER18/144; native469EOS25/768,19/144, failsfloor. Independent27selectedfiles/DPmetrics/threeactualvisionvectors+firstscore auditpass; RMSC .14145977/max.9869833 afterexactvision, source textinternalsabsent. All304artifacts2.017GBstayremote. Provisionalpriortranscription notadjudicatedGT; noqual/default/release. Remaining2fixedcasesauthorizedsequential withunchangedrecipe andrights-limitedprivate two-column text.

Artifact-only FFNthree-point closure on the same Q4 matrix: A=borrowed(nativepostnorm), B=preferred(same nativepostnorm), C=livepreferred(sourcepostnorm). A−C RMS4.9487651e-5, route-onlyA−B1.0038952e-7, input-onlyB−C4.9486903e-5; source/nativepostnorm inputRMS1.2611334e-6. The input-onlyRMS is99.99849%oftotal (normratio, notvariancefraction). Five small authenticatedvectors+audit preserved; no newinference/heldout/recipechoice. This argues against assumingFFNroutealonefixesthedrift; actualactivation-codechangesremainunmeasured. Source-fedGDNmechanismjob2f126 nowrunningwithstrictactual-sourceclosures beforeinterpretation.

### Frozen two-column provisional result preserved without literary text (2026-11-07)

Unchangedd378 completes2623.38s/rawprivate9b88195d: all4EOS654source/697native, fullsourceobserverneutral, metadata/observed167guards pass. Independentcontent526→373/2981chars,146→111/556words; provisionalfloortrue, notadjudicatedGT/qualification. All27selectedhashes+firstscore/threevisionvectors independentlyverified; merged2,580,480bytes exact andall697native rows/IDs equal sourcefeaturecounterfactual. Publicrights-safe summary/hashbinding/reader/metadata only; rawrecognizedtext/IDs/fullreport remainprivate. Pre-model audit also closespreviousreceipt304files2.017GB+1570rows finite/argmax/SHA. Inventoryunchanged/sourcefixed, reviewednextauditcase2 304files2.671GB/2215rows. No tuning/default/release promotion.

### Observed table GDN source-fed replay

Source `2f1261053` completed the bounded actual-input GDN replay, closing live source four-token conv/SiLU/postnorm/preferred output and native sixteen-token baseline, plus all 524,288 values of the actual next nonzero state. [Evidence and arithmetic limits](docs/lighton4b-live-gdn-replay-results.md) retain exact receipts, magnitudes and counterfactual errors. Native GGML softplus differs from pinned upstream; existing decoder scalar softplus is already exact and will be retained in a separately gated hybrid experiment. No decoded validation, model quality promotion, held-out selection or global repack change occurred.

The first hybrid GDN worker (`a6e5b3d3d`) failed closed before compilation/parameter transfer because the inherited compile-entry count excluded the new cache-test target. [Raw setup negative](docs/lighton4b-live-gdn-replay-results.md#hybrid-setup-negative) is preserved; `fcb9d6c72` strictly audits both targets and both helper files with unchanged contraction requirements. No operator/decoded result exists for that attempt.

Hybrid GDN V2 compiled all targets but stopped before parameter transfer at a synthetic Q6 fixture missing the existing native-context gate. [Raw negative](docs/lighton4b-live-gdn-replay-results.md#hybrid-fixture-negative) preserves the failed positive control; `cd50e9e69` explicitly tests rejection with that gate absent and enables it for the positive control. No source-fed numerical result or decoded qualification exists yet.

### Frozen provisional panel complete; receipt floor remains negative (2026-11-07)

All three unchanged d378 cases and four arms per case reach EOS. Receipt source/native content edits are 24/25 of 768 characters and 18/19 of 144 words: the floor fails. Two-column improves 526→373/2,981 characters and 146→111/556 words against its provisional transcription; inventory has identical 248 IDs/UTF-8 across all arms, zero content edits and exact 15/15 authored cells. Actual merged vision is byte exact in all three; native/source-feature row hashes agree. First-score RMS/max remain nonzero after exact vision, with no source internal text stages captured here. Independent remote audits close 912 files / 5,992,579,885 bytes / 4,696 finite/argmax/SHA-verified rows. Final inventory-only read-only audit takes 37.08s, raw00f077ec, no models/build/inference. Rights-limited book text/IDs/full report stay private; public hashes/metrics bind raw9b88. Full inventory rawd5b7 and all positive/negative limits are preserved. No source/recipe/scorer tuning, default change, alias, release or qualification. Receipt negative and provisional/human-adjudication/representativeness limits remain; calibration attribution is separate.

### Hybrid GDN actual-input component proof

The bounded `cd50e9e69` worker passes20 gate/cache controls, actual old native16 attention closure and all live source4 closures. The actual hybrid helper matches source postnorm/state/FIFO exactly on allfour predeclared same-input cases, including actual nonzero-state continuation. [Raw6b1f receipt and independent4.38MB activation audit](docs/lighton4b-live-gdn-replay-results.md#hybrid-actual-input-component-pass) preserve magnitudes, all negatives and limits. N16 RAW projection still differs2.756e-8 RMS while preferred output is exact. Default remains off; no global repack or release change. Reviewed selective integration and same-feature table/form decoded A/B are next, with no quality claim from component proof.

## Physical GDN decoded A/B negative

Source `f6a1e60d3` completed full table/form OFF/ON: OFF all282/167 rows and38 text anchors exact; ON table294EOS regresses349→364/607 character edits and97→104/106 words, while form167EOS text stays exactOFF. First-score RMS improves but does not rescue decoded quality. Gate remains default-off/unqualified; no ship. [Full evidence and limits](docs/lighton4b-gdn-full-ab-results.md). No new model job authorized by this result.

### SwiGLU same-input operator result

The bounded `38171f0d4` worker passes actual source4/nativeOFF16/ON16 activation and all9 whole projection closures, proving the declared Q4/Q4/Q6 weights and layouts. [Rawd637 receipt and independent878,720-byte array audit](docs/lighton4b-swiglu-source-probe-results.md) establish native fusedGGML==upstream fusedGGML, while native scalar differs~1.4e-9 RMS onsource4. Crucially zero integer Q8_K codes/sums flip acrossall8sets; same-Q6 output effect~6.37e-9 RMS. All48forcedQ8/F32 output closures pass. This does not explain earlier large FFN amplification alone. Production/globalrepack remain unchanged and the prior GDN decoded negative remains binding. Next: bounded source-vs-native actual postnorm/Q4 gate-up code attribution; no heldout tuning or quality promotion.

### Actual early FFN quantization-threshold cause

The bounded `2d78bc6a8` operator worker passes6actualprojection/32forcedRAW-Q8/allpackedendpoint controls. [Rawc936 and independent threshold/upstream audits](docs/lighton4b-ffn-postnorm-code-results.md) prove a1.26e-6 postnorm drift crosses exactlyone integer boundary, causing1.08e-4 reconstructed-activation drift and~4.95e-5/~4.70e-5 gate/up drift; integer-only corners reproduce it while scale-only effects are~2.7e-7/~2.5e-7. The drift starts before FFNnorm in attention output; embeddings/inputnorm/residualadds close exactly, and same-input Q4out route/projectedZab effects are isolated. Quantizer/RMSkernel bodies are unchanged; no quantizer hack or runtime change. Next is predeclared generic repack+GDN combined observed table/form A/B, retaining all single-gate decoded negatives/defaultOFF/no-ship constraints.

## Combined GDN/repack observed result: unqualified

Source `374d04387` completes four arms with OFF all282/167 rows/stages exact. Combined ON table282EOS exactly matches upstream IDs/text (348/607 characters,97/106 words). Form167EOS fails character floor194/656 versus upstream189, despite fewer word edits40/90 versus46. Both gates remain default-off; no promotion/ship or aggregate waiver. [Full mixed result and limits](docs/lighton4b-combined-gdn-repack-results.md). Next attribution requires actual same-weight upstream form text stages; no new model run is implied.

- Form live text trace v1 stopped during immutable response admission before checkout/build/weights/forward: source count was incorrectly174 (old native arm), while authenticated original source response is170 IDs including EOS. Raw negative preserved under `tests/results/qwen35-ocr/lightonocr3-4b-upstream-form-text-trace/v1`; count-only correction preserves all original hashes and same-prefix31. No numerical or quality result.

- Neutral form trace V2 ([results](docs/lighton4b-upstream-form-text-trace-results.md)): original170source rows/decoded/EOS and allOFF/ON scores close exactly; actual4/140/6/4 batching and154inputs/positions authenticated. Earliest image QKV difference2.1381e-7RMS grows through postnorm/FFN; source/shared-prefix31 score and cumulative stages retained. Same-input Q6 batch/backend attribution remains pending; no runtime or quality promotion.

- Q6 QKV operator attribution ([results](docs/lighton4b-q6-qkv-batch-results.md)):136 cases, actual source4/full140 and native16 closures exact. Threads and LLAMAFILE toggles are byte-neutral; upstream batch>=8 tiled path is absent from native3a. Full source-backed reduction proof and default-off generic route/decoded A/B remain next, with original batching differences and all form/table negatives binding.

- Actual Q6 tiled helper proof ([results](docs/lighton4b-q6-tiled-helper-results.md)): all68 retained native/upstream case hashes and1,146,880 actual source image QKV outputs byte-exact;95.13s/no model forward. Default-off physical gate/cache integration is implemented but structural multi-width controls and full decoded table/form A/B remain pending. Original graph-boundary limitation and no-ship status retained.

### Isolated external-text imatrix adapter, no weighted model

The public publisher imatrix8406c78c/10e8194a… contains248 dense `.in_sum2`/`.counts`
pairs,129×512 rows. The isolated adapter maps exact248 LightOn input vectors and
inverse-permutes only24 recurrent output input axes from tiled to HF-grouped V
heads. Six Python controls pass, including the real3.63MB source, complete248
normalized hashes and synthetic domain/count/shape/nonfinite/energy negatives.
The deterministic converted file is105aba299a…/3,621,184 bytes. Correct source
math, coordinate formula, provenance limits and pending checks are in
[the adapter note](docs/lighton4b-imatrix-adapter.md). Explicit unusable imatrix
requests no longer silently fall back. Strict adapted-profile coverage and an
actual-consumer/header-only checker are prepared; one bounded model-free hosted
build/check is next. No weight quantization, model forward, OCR capture or quality
promotion is authorized before verification. The source corpus contents and
calibration source weights remain independently unauthenticated external text.

GitHub check42238407232 remained queued and was cancelled by user instruction;
no tests or artifacts ran there. The unchanged payload-free adapter controls are
now ported to one CPU-only Kaggle worker with source/submodule pins, GPU rejection,
resource receipts and a strict20-minute controller/30-minute kernel bound. No
GitHub dispatch, weight quantization or model forward follows from this port.

Initial Kaggle CPU v1 compiles crispembed-quantize and passes six real/synthetic
Python checks, then rejects the synthetic target's unflattened5D Conv3D patch.
The actual format5 footprint is1536×1024. Correcting only that header fixture and
adding a physical-rank regression check leaves adapted bytes/means unchanged;
v1 failure logs/receipts are preserved before one bounded CPU retry. No model or
weight quantization has run, and no GitHub job is dispatched.

The tested adapter/strict opt-in is ready for existing PR155 integration. Kaggle
CPU v4 passes all248/897,024 consumer means and8 Python controls, strict ordinary
CLI target rejection, valid legacy loading and no-fallback negatives. The two
initial fixture failures remain in PR157 evidence. No production inference source
changes, new model, default/quality/release promotion or GitHub dispatch. A future
weighted plainQ4 candidate remains separately gated on exact fresh-source/unweighted
f873 reproduction,248 actual vector applications and all protected-byte checks.

### No shipping currentQ4; Q6 tied-head capability controls

The production audit finds no LightOn4B CLI model alias/payload, no format5
public loader admission, and no experimental probes in explicit release binary
lists. CurrentQ4 remains unqualified/capped and must not ship. The output-quality
target is the actual llama.cpp Q4_K_M baseline, not a naming/type-count claim.
[Production fence](docs/lighton4b-production-fence.md) records exact boundaries.

A separate checkpoint-free control adds independent Q6_K gathered embedding and
aliased head tests with odd tiles/last row, BF16/quant/explicit-off gates and
storage immutability; no dot arithmetic changes are needed. The decoder owner
lane supplies separately gated Q6-head recipe admission. All execution is a
bounded Kaggle CPU control, combined with that lane where possible; no GitHub
model/CI run, full model, quantization, public alias or release qualification.

### Weighted Q4KM-style reproducible harness integration — 7 November

Additive [source/tool integration](docs/lighton4b-imatrix-q4km-reproduction.md)
preserves actual producera4f2c908f and corrected complete-decode sourcee822a6de8,
including its initial unavailable-timer negative. The closed original-F16 producer,
sealed runtime/model continuation, separate post-selection form and authenticated
BF16-score diagnostics are explicit Kaggle tools, excluded from production
artifacts. Existing source/runtime bytes and old recipes remain unchanged; the
only C++ delta is an additional HF-profile metadata check in the test preflight.
Ten focused Python controls and15 historical source-pin checks pass. Native
preflight plus legacy stream controls already ran in the authenticated producer;
no local native build, GitHub dispatch or extra model run is needed for this copy.
Complete table/Arabic evaluation remains running; form follows on its lane while
the independent physical same-weight diagnostic may run in parallel. No shipping,
default, publisher-byte-equivalence or broad heldout-quality claim is made.

### Closed physical upstream transport and arithmetic experiment

The [physical runtime scope](docs/lighton4b-upstream-physical-runtime.md) adds
separate default-off format-6 admission/direct scalar/layout semantics and the
independently gated retained-quantized matmul/ggml RMS path. Actual 723-tensor
transport readback and focused reconstructed-prefix component controls pass;
source profile, cache toggles, legacy paths and public shipping fence remain
closed. The ongoing same-feature baseline is immutable, with exact actual input
bytes but nonzero first-score differences; full quality, actual-main primitive
closure and a fixed-runtime same-feature rerun remain acceptance gates. No
alias/default/release or BF16-reference change follows from component evidence.

### LightOn4B original-F16 tiled-output isolation — 7 November 2026

Decoder lane prepares a no-inference [paired coordinate reproducer](docs/lighton4b-hf-tiled-out-reproducer.md) after the preserved form CER failure. Five local Python protocol/negative tests pass; hosted synthetic helper compilation and numerical controls remain pending. No checkpoint worker or new runtime gate is dispatched by this change. Exact original-F16/HF and upstream-coordinate payload equality is required before preparing a distinct HF-tiled-output candidate; no quality promotion or release change.

The physical native-ops form smoke at285ab5a4e is a composed numerical negative:
ON RMS0.1296631 vs OFF/reference0.1023485; all38 OFF stage hashes match ac34,
but cap2 `<figure`/noEOS is not quality proof. Keep the gate and shipping fences
unchanged. [Immutable evidence](https://github.com/CrispStrobe/CrispEmbed/blob/678d3ca790fbdbf8eec69dda9cbcbc2996170186/docs/lighton4b-physical-native-ops-negative.md)
also closes actual first4 operator reconstruction/all664 per-case artifacts.

Closed physical diagnostic ablations are verified at4a8821e3e:142 mode/cache/
unknown/observer controls,557865 physical-policy/geometry checks, old stream and
84 Q6 controls/65792 scalar values pass. The existing master stays default-off;
unset/`all` preserves its previously measured full mode, while `quant`, `rms`,
`layers`, `head` and explicit off select bounded components. Unknown active
physical modes reject before payload/profile admission and primitive calls;
cache masks reject subset switches. No learned-model ablation or quality
qualification follows. The composed full-mode negative remains preserved.

### LightOn4B HF-only tiled-output candidate — 7 November2026

Actual original-F16 proof passed all24 HF/publisher payload pairs at24208e2ac; proof preserved separately in PR157. Decoder lane adds distinct HF-layout metadata/gate, owner and cache fingerprint plus output-only activation bridge; all699 other payloads and HF gamma/log-A/tokenizer metadata remain immutable. [Design and pending controls](docs/lighton4b-hf-tiled-out-reproducer.md). Eight local Python tests pass; native full-width operator/type/metadata/cache checks and actual candidate packing/decoded comparison remain hosted gates. Physical native-ops/cache-mask work is preserved independently.

HF-layout native controls are now measured passing atc89aaa4cb (Kaggle143171211/v3), with both initial fixture failures preserved in PR157. The next [closed observed three-case worker](docs/lighton4b-hf-tiled-out-observed-threecase-v1.json) reuses those exact binaries/libraries and verifies source/runner blob identity; it does not rebuild or change arithmetic. It admits old5d on the retained full table score/70 stage hashes before packing, audits699 protected/24 replaced payloads, and records full form/table/Arabic text/IDs/EOS against genuine BF16 and pinned llama/old-HF outputs.4h controller/90min form and table/20min Arabic, partial evidence retained. No heldout or shipping claim.

## Physical-only F16 attention continuation

The explicit private SGEMM operator at `b4a1a8dcf` closes40 conditional source
stages bytewise and12 observer pairs; evidence is frozen on the qualification
branch at `fe019dda5`. The isolated integration adds default-off
`CRISPEMBED_LIGHTON4B_PHYSICAL_F16_ATTENTION`, separate cache fingerprints,
canonical F16 K/V, source N1 paired-dot fallback and matched-profile SGEMM.
Global traits, vendor source, public loading fence and HF tiled-output flags
remain unchanged. Next gates are hosted supported/stub/WASM-guard controls,
source-fed N4/N16 plus16 N1 cache replays against pinned upstream, then a bounded
same-feature full-score and independent decoded comparison. Unsupported profiles
must fail closed; no shipping/quality claim follows from the operator proof.

### Executed HF-tiled artifact-only reader integrated (2026-11-07)

Selective four-file integration preserves byte-exact reader/test/protocol source`0d90fd0b2a24fc7990cbd8bc052c478bd28bf0f2`, executed on Kaggle143195841/v1. Sealed producer report63a586c0 and reader reportcb7a0a3e prove actual4GB/723payload hashes, allcurrent score finite/hash/argmax controls and only common-prefix historical-native comparisons; complete evidence is PR157commit`3b8436830`. [Protocol](docs/lighton4b-hf-tiled-out-readback-protocol-v1.json), [artifact consumer](tools/ci-heavy/lighton4b_hf_tiled_out_readback.py), [Kaggle controller](tools/kaggle/lighton4b_hf_tiled_out_readback.py). No inference/build/quantization, new source stages, runtime/header/CMake/workflow/default changes, or quality promotion; fullform/table negative remains. Actual tested source remains distinct from this integration source.

### Frozen physical F16 table/Arabic continuation

`docs/lighton4b-physical-f16-calibration-v1.json` freezes one sequential worker for `simple_table` and `arabic_printed_line`. It reuses the authenticated full-form executable and GGML bundle, identical physical weight bytes and exact gate tuple, authenticates both retained source-feature/input/reference sets before forwarding, and preserves full original teacher panels (222/6) plus independent cap-256 generation. No new reference forward or precision switch is involved. Artifact-only form teacher-row numerical review and representative held-out/composed-vision checks remain separate acceptance gates; nothing is released by this diagnostic.

### Executed177-row artifact-only reader integrated (2026-11-07)

Fournewreader/controller/test/protocol files preserve exactexecuted source`bcbd50b1894a465e0bc44c1f8b3ef54c879d6529` (Kaggle143200239/v3,91.86s), reportb8b6bdf1 andPR157evidence`8009816b9`. Bothinitialsetupnegativesretained. [Protocol](docs/lighton4b-f16-teacher-readback-v1.json), [consumer](tools/ci-heavy/lighton4b_f16_teacher_readback.py), [Kagglecontroller](tools/kaggle/lighton4b_f16_teacher_readback.py). OriginalBF16/nativeactual177teacherrow/contextguards anddirectionalKL/probability/magnitude/top1metrics; pinnedupstreamnumericalcomparisonstrictlyrow0only. All177RMS0.386425/max8.82935 and169/177top1 combinequantization/sourcevision/runtime, notsameweightparity. Fourcontrols+15historicalsourcepins pass; no inference/runtime/header/CMake/workflow/defaultchanges or shippingclaim. Actualexecutedreader/nativeproducer sources remain explicitly distinct from integrationhead.

### Held-out executor preparation and composed-vision prerequisite (2026-11-07)

Added model-free input/reference admission and blocked execution-plan source under tools/heldout, with four controls covering frozen quota/case order, capacity worst case, malformed archive rejection before parse and protocol mutations. No candidate outputs inspected or inference executed. [Composed vision design](docs/lighton4b-composed-vision-executor-design.md) places already-observed form/table/Arabic paired projector comparison before provisional heldout; authenticate publisher F16 versus native protected vision weights and preserve dtype confounds. Current source-feature results remain decoder diagnostics. Generic cap1536 execution, human reference adjudication, licensing review and hosted execution adapter remain prerequisites, not implemented model execution.

### Observed composed-vision executor draft (2026-11-07; unrun)

Prepared tools/kaggle/lighton4b_composed_vision.py and closed protocol: one previously observed form/table/Arabic case per sequential hosted worker, source-feature arm first then composed-native, fixed512 cap/four threads,2400s per arm/6000s whole-worker with process-group cleanup/raw partial retention. Rebuild exact tested production/CMake bytes, with separate reference-executable-only cap512 flag for both modes and fixed2048 context admission; preserves old256 and table-only512 CLI. Authenticate actual RGB/prompt/modalities/features/positions/references, all old source-fed decode rows and38 stage hashes; source-fed repeat must reproduce all retained rows/stages before composed arm. Compare actual merged vectors/firstscore and paired native32-layer stages in FP64, complete independent greedy or explicit cap failure. Upstream internal vision intermediates unsupported; projector canonical weight/dtype equivalence remains unproven. BF16 capture is a reference output, not human ground truth. Model-free --controls-only stops after supported-CPU/ABI and nine ACTUAL binary CLI checks, before model acquisition; three local admission/arity tests and Python syntax checks pass. Hosted build/controls and independent review remain required. No model job launched, no held-out outputs read. Table retained upstream256 remains incomplete; extended source reference needs separately pinned receipt before any full-reference quality comparison.

### Pinned F16 projector attribution preparation (2026-11-07; not dispatched)

Prepared reference-only tools/projector-probe with complete297-native/298-publisher canonical tensor map and explicit temporal Conv3D→twoConv2D reconstruction; source conversion/clip graph pinned6c01. Remote plan transfers only1.334GB authenticated protected native vision suffix plus672MB mmproj, no text model/fullF32 artifact. Canonical-value/F16-round/BF16-domain comparisons precede standalone source-projector OFF/ON exactactualmerged closure and materialized early/all24visual-stage comparisons on observedform. Any observer drift, unsupported stage or nonfinite value fails closed. Five model-free tests and exact source patch anchors pass; C++/worker remain uncompiled/unrun pending independent review and authorized hosted slot. Native code/default gates unchanged. Meaningful source-stage magnitudes are required before a production correction.

### Projector live-observer correction preparation (2026-11-07)

ProjectorV2 retained complete canonical297/298 parameter authentication and strict actualsource merged OFF/ON byte closure, but postcompute intermediate reads were invalid: alternating stage files shared final buffer hashes despite outputflags. Reject those stage magnitudes. Corrected reference-only live scheduler callback captures selected nodes before reuse; per-stage counts, patch+position and FFN residual identities failclosed. Separately capture input/resizedRGB and normalizedHWC/CHW, invert nativepatchnormalization exactly, and split resizepixel differences from normalization-only arithmetic. Seven model-free controls/exactsourcepatchanchors pass; await independentreview/boundedretry. No product/vendor/defaultchanges.

### Physical F16 vision/resize draft (2026-11-07; unqualified)

Separately gated Pillow22 RGB resize and source-compatible F16-matrix/F32-state vision are drafted from pinned llama.cpp6c01. The source path uses explicit F16 im2col and paired F16 SGEMM, F32 parameters/residuals and source GGML GELU, preserving the existing Torch/BF16 path and all defaults. Physical owner, supported CPU/private ABI, four-thread and geometry guards fail closed. Added model-free resize/gate and main-library stub/link targets; no local C++ build/model forward and no hosted numerical qualification yet. Next is bounded hosted compilation, source-fed actual observed-form stage controls and complete decoded comparison only after byte controls pass. ProjectorV3 live captures establish source-declared precision transforms for all297 native/298 source tensors; source F32 parameters must remain F32, while only source F16 matrices are rounded. Reference probes remain separate from production.
### Bounded physical Q4 CPU_REPACK experiment (2026-11-07)

The same-input operator source `3b41475c88f570cf899bac12ae6c4f80e4eb3400`
measured report SHA256 `4dc28c17717082a36e9f2cad3729a31a83a97c3234b07d3c00002232744a66f5`.
All five N16 borrowed projections close actual captured native outputs; the
four Q4 preferred-buffer projections agree across both pinned backends and
whole-row transports. Repack versus raw differences are small (maximum
6.12065196e-6); the separate Q6 N16 backend residual is not fixed by repacking.
These are operator measurements, not decoded attribution or qualification.

The isolated implementation adds default-off
`CRISPEMBED_LIGHTON4B_PHYSICAL_Q4_REPACK`, physical-owner-only supported-CPU
admission, immutable decoder/cache tags and public CPU_REPACK buffer allocation.
Quantized storage stays quantized; a separate bounded 2 GiB manager retains
preferred buffers, charges outstanding leases after clear, rejects source-header
mutation and never populates the existing F32 converted-weight cache. It does
not change vendor traits, the public release fence, Q6 head dispatch or other
models. Unsupported SDK/WASM profiles reject the option.

Pending: independently reviewed hosted lifecycle/budget/toggle controls, legacy
compatibility, actual source-fed preferred projection equality, then a bounded
same-feature full-score and independent decoded OFF/ON comparison. No default
or release change is authorized by component equality; current Q4 remains
unqualified.

### Physical Q4 repack controls passed; paired table512 next

Kaggle controls source `5f6dfb9f09b49002201c7702ff71a5e345294af2` completed
in491.644s with receipt SHA256
`c7130c6d7b54e6859439bbf87c8e54880c30bd5d2db33c3571ded179e6711cf5`.
All30 actual-input OFF/ON projections match the sealed raw/preferred operator
outputs bytewise. Supported lifecycle57, F16-attention255297, native-ops142,
HF-layout39, Q6-head84 (65,792 independent values), main SDK5 and closed
main-stub2 controls pass. Initial reference-adapter compile failure remains
preserved; no model forward or decoded claim follows from this panel.

[Paired table protocol](docs/lighton4b-q4-repack-table512-v1.json) freezes a
single bounded worker: exact existing source-feature table, published physical
weights, F16-attention and all other gates unchanged; fresh OFF then ON child
processes, greedy cap512/context2048. OFF must reproduce all282 completed raw
rows,38 prefill stages, IDs/text/EOS from `36a9b14b`. ON must retain actual
216-entry bounded quant cache and zero converted F32 weight entries/bytes.
Only reference-CLI cap512 admission and cache-accounting summary are added to
the tested source; production runtime bytes remain identical. No original or
upstream forward, composition, held-out qualification or promotion.

### Model-free physical vision controls passed; component stage next (2026-11-07)

Pinned source0eca worker passed in690.72s, receipt31e6d6e5. Independently verified58 owned output hashes, all8 fixed synthetic resize pairs versus actual pinned upstream22-bit resizer, and actual form RGB/normalized packed patches exactly against liveV3 captures. Supported synthetic2×2/24block vision graph37checks, main unsupported7, Pillow17+main17 pass; no checkpoint weights acquired. Initial submission title/id400 preserved separately, no worker ran from it. Freeze actual source/control receipt in next projector-only worker: complete1.334GB protected vision suffix/all297 tensor SHA, no text weights/fullF32model, exact retained legacy stages before source-F16/F32-state comparison. Actual-weight graph and decoded quality are still unqualified; no default/release promotion.
### Q4 repack decoded regression: experimental gate unqualified

[Keep physical Q4 repacking disabled](docs/lighton4b-q4-repack-experiment.md).
Source `f079dcec6` completes the same-feature table OFF/ON diagnostic with exact
OFF282row/38stage/ID/text/EOS anchors. ON295EOS regresses CER349→365/607 and
WER97→104/106; first-scoreRMS0.188629→0.202156. Actual216-entry1.663GBquantcache
retains zero convertedF32weights but sampledRSS grows2.959→4.632GB. Fullraw
receipt `5acbdab9`/independentreview are preserved in PR157`1d48ac73c` alongside
the initial compile negative and passed controls. Gate staysdefault-off and
unqualified; no speed/quality/default/alias/release promotion. Actualupstream
text hidden stages are absent, so nativepairedL0drift is not upstream stage
localization. Prioritize composed-vision attribution/correction and preserve
all observed/composed/held-out gates.

### Additive source-vision integration preparation (2026-11-07)

Prepared isolated union of tested sourceb59 with existing PR1559ca and currentmain17098, retaining publication/vendor/CLI work and repack-negative warning. Production src/GGML/CMake/native-document bytes remain exactlyb59; new source-vision scope documents off-by-default gates, supported CPU/still-image domain, effective precision and existing public format6 fence. Actual component039b proves28source arrays/29legacy anchors; full composed form remains runtime-owned and pending, so no shared push/release/quality promotion yet. Local sourcepin/env470 checks pass; no shared-host build/model work.

### Actual-stage-admitted composed form vision follow-up

Tools-only `lighton4b_composed_form_vision.py` freezes component receipt
`039b024f`/source`b59e5d3a9`, rehashes every owned component artifact and all28
actual source stages before model acquisition. The same physical843e weights,
RGB/prompt/positions and decoder/F16-attention gates are fixed; Q4 repack and
BF16 head remain0. Old composed194EOS must reproduce all194raw rows,38text
stages and29vision/processor anchors before changing ONLY Pillow/F16vision
gates. Fixed mode runs full independent greedy to EOS/cap512, records original
177-reference/upstream rawmetrics and checks all167 retained source-feature
rows/stages without discarding a completed negative. One teacher row, no new
reference forward, no human-GT/heldout/general qualification or promotion.
Protocol and controls require independent review before one bounded hosted run.

### Composed form verified; source-vision integration ready (2026-11-07)

Full composed aec0/sourceb985 preservesold194EOS/all194rows/38text+29vision anchors, then fixed167EOS matchesall167retainedsource-feature rows/stages andactual28sourcevision arrays, with source_fed_vision=false. FrozenBF16-reference CER259→175/656, WER47→45/90; actualupstream189/46. This observed form meetsfloor, not heldout/general qualification. Bothgates remainoff. Integration unionscurrentmain17098/PR1559ca/testedb59 plusfourtestedformharnessfiles; producttree exactb59. Added explicit immutable historicaldriver amendment ratherthanquietrepinning. Runtime preparescomposedtable/Arabic; no release/default promotion.

### Default-off physical GDN source-operator integration

Integrate the exact reviewed/tested `cd50e9e691530525fb998edda8a449cc0725be91` helper, cache fingerprint, unit and bounded source-fed harness. The separate `CRISPEMBED_LIGHTON4B_PHYSICAL_GDN_SOURCE_OPS` gate retains scalar log1p softplus and matches pinned source postnorm/state/FIFO on allfour fixed operator inputs, including actual nonzero-state continuation; old native16 attention and20 gate/cache controls pass. [Immutable operator evidence and both initial negatives](https://github.com/CrispStrobe/CrispEmbed/blob/638aac0ed/docs/lighton4b-live-gdn-replay-results.md#hybrid-actual-input-component-pass) retain the6b1f receipt and N16 RAW output-projection residual. Quantized projections/global repack/default-off release fences remain unchanged. Same-feature table/form full decoded A/B is still required; this integration makes no quality or shipping claim.

## Physical GDN decoded regression: gate stays off

Full table/form A/B at `f6a1e60d3` closes OFF all282/167 rows+38 text anchors. GDN ON table294EOS worsens349→364/607 character edits,97→104/106 words; form167EOS raw IDs/text unchanged. Both first-score errors improve, without decoded quality parity. Keep default-off/unqualified and no ship; [evidence and limits](docs/lighton4b-physical-gdn-source-ops.md). No runtime/default/alias/release change.

## Combined physical GDN/repack remains unqualified

Source `374d04387` completes four cap512 arms with exact OFF282/167 rows/stages. Combined ON table282EOS matches upstream IDs/text; form167EOS fails character floor194/656 versus upstream189, even with fewer word edits40 versus46. Keep both gates default-off; no aggregate waiver, promotion or ship. [Full evidence and limits](docs/lighton4b-physical-gdn-source-ops.md). No runtime/default/release change or held-out execution.

**Physical Q6 tiled observed A/B:** [full decoded evidence](docs/lighton4b-q6-tiled-full-ab-results.md) records table337/607 character edits and95/106 word edits, form175/656 and45/90; both observed upstream floors pass, all four arms reach EOS and strict OFF baselines close. First-score numerical parity still fails and the form word score regresses versus OFF. Next: unchanged-configuration Arabic and frozen held-out panel with immutable previous controls, no tuning or shipping until all gates and provisional-label limitations are resolved. Gate stays default-off.

- 7 November2026: corrected-Q6 frozen provisional-panel executor model-free controls passed from001a7cc95, receiptf8d7857e672bc7b5f094a9ca00fd63dac482d190816938f43ddfe7888c019f14 (131.89s). Independently rehashed22 owned artifacts and ten actual CLI return codes; supported Q6/GDN/Q4/F16 attention/vision units pass. No models/forwards; client-only timeout-format rejection preserved separately. Fixed three-gate panel replay remains pending, with original provisional references and rights restrictions unchanged. See `docs/lighton4b-q6-heldout-controls-results.md`.

**Corrected physical Arabic complete:** [actual evidence](docs/lighton4b-q6-arabic-results.md) preserves exact six-ID/text/EOS output with0 character/word edits. Score RMS and wall time worsen, so no numerical or speed claim. All three observed calibration floors now pass with GDN/repack/Q6 corrections, but gates stay default-off/unqualified. Continue the unchanged frozen held-out panel and preserve its provisional-reference/rights limits before any shipping decision.

- 7 November2026: corrected-Q6 receipt attempt setup-negative before any heldout forward: source001a7cc95/receipt49da9537e79636855c3f5c6bd4f4859a7e1d14820d384fbc27bef2c45bf44000,619.29s. Both observed167 full byte controls passed; metadata-only preflight omitted the separate frozen position-file exporter. No arithmetic/quality result inferred. Diagnostic shared exporter/synthetic3-axis controls prepared, with same-source hosted controls and bounded retry still required. Raw boundary/logs and client-only slug readback correction preserved in `docs/lighton4b-q6-heldout-receipt-setup-negative.md`.

- 7 November2026: repaired metadata exporter controls-v2 PASS source52e1cfcec/receipt47fbe751d1767efcf537a867d6ec74b1b9a1ae4efc7bca587ff863d4b56a4ae3,116.66s. Independently rehashed26 closed files and actual96 position bytes with distinct axes, disabled8/2 gate returns and ten legacy/decode CLI checks. No models/forwards/runtime math change. Initial49da setup negative remains preserved; source52e fixed-case retry requires new receipt binding and peer-admitted bootstrap.

- 7 November2026: corrected-Q6 historical receipt COMPLETE but still fails provisional floor: source52e1cfcec/receipt243bb2f8c9fbf8ed8f19d6b0df48bb8ecc42f4fa66744c02ee59609a419e96eb,468EOS,25/768 CER edits19/144 WER edits vsup24/18; old469 has same counts. Pixel/source-feature rows/text identical, allobserved167/old469/input-seal/vision guards pass. Independent selected15-file/edit-distance/vector review and remote9895cd92 audit close466files/2.521GB/1739rows/81oldstages, no new source forward. Negative remains no-ship; two remaining fixed provisional cases follow without tuning. See `docs/lighton4b-q6-heldout-provisional-results.md`.

- 8 November2026: fixed corrected-Q6 two-column regression COMPLETE/PASS for this provisional floor: source52e1cfcec/privatee3fb9b5b8dddcbed51678c27d203fbc2bfec645966e94f846fd31f956c84f9a3,660EOS,297/2981 character edits87/556 word edits vsold697373/111 andsource654526/146. Selected15-file/independent-edit/vector review and remote783513 audit close466files/3.150GB/2351rows/81oldstages; allguards and pixel/source-feature raw rows identical. Literary text/IDs/fullreport stay private, public safe hashes/metrics only. Receipt floor failure remains binding; inventory follows unchanged without tuning. See `docs/lighton4b-q6-heldout-provisional-results.md`.

- 8 November2026: frozen corrected-Q6 inventory COMPLETE248EOS, exact0/165 character and0/32 word edits/all15 literal cells, unchanged source-floor success. Source52e/raw4fa06 and independent64987 audit close466files/1.768GB/1078rows/81oldstages; corrected pixel/source-feature rows/text identical, actualmerged upstream exact. Complete panel integrity1398files/7,439,126,325B/5168rows includes1002 repeated observed controls. Receipt25/19 vs24/18 still fails; no qualification, aggregate waiver, tuning or release. Final panel index and explicit provisional/rights/numerical limits in docs/lighton4b-q6-heldout-provisional-results.md.

- Source-boundary attribution ([audit](docs/lighton4b-q6-source-boundary-attribution.md)): corrected native first16 QKV exactly matches sealed upstream mixed16, but original source4/image140/6/4 differs. Text QKV2.23094e-7RMS/imageQKVexact; later recurrent/FFN errors retained. Prefix ends25, so no step31 comparison. New generic scheduler is experimental pending source-fed154/position/cache controls and decoded observed A/B; no heldout outputs read or recipe change.

Source-prefill operator V1 setup negative preserved: source `1e3b0071d`, supported structural controls PASS4165, synthetic input/output filename collision before original checkpoint ranges. Fix `87d39abfe` adds disjoint-prefix regression; no numerical/decoded conclusion or default change. See `docs/lighton4b-q6-source-boundary-attribution.md`.

Source-prefill bounded operator V2 PASS at `87d39abfe`: raw receipt `89f7738a02bdb9f9a7a00207fb2f187a6dd1830c51a31f16ca98d4b0e83055d0`; all154 production-normalized rows and 1,261,568 QKV outputs exact to source4/140/6/4 at1/4threads; supported4165 controls. Independent full-vector audit reproduces old16 RMS6.8619e-8 vs planned0. No full-model/decoded/heldout claim; gateOFF, observed decoded A/B next. See `docs/lighton4b-q6-source-boundary-attribution.md`.

**Observed source-prefill A/B complete:** [decoded evidence](docs/lighton4b-source-prefill-observed-results.md) closes all OFF282/167/6 anchors, then changes only scheduling. ON table309EOS improves337→321/607 character edits and95→92/106 word edits; form168EOS175→165/656 and45→43/90; Arabic6EOS remains exact. Three observed floors pass, without numerical/speed/general qualification. No heldout data was used; any fixed regression follow-up must retain unchanged selection/references and the prior complete corrected baselines. All gates stay default-off/no ship.

- 8 November2026: planner-only provisional replay hosted controls PASSa616/14eb9001,148.19s/no checkpoints/forwards. Actual native driver1536+metadata position exporter compiled, six supportedunits/10CLI/96distinct-axisbytes+disabled8/2 passed;27ownedmembers independentlyrehashed. Same originalfixed3cases, onlyschedulerflag, observed167/168 andfullpriorcorrectedbaseline/input-seals required beforecase. No qualification or tuning; see docs/lighton4b-planner-heldout-controls.md.

- 8 November2026: scheduler-only frozen receipt COMPLETEnegative a616/abb6858c,468EOS/textIDs exactpriorcorrected,25/768 character edits19/144 word edits vsup24/18. RMSimproves.149225319→.131426518 withoutdecodedgain. Selected15files/editdistance/3vectors and independent1de4e922 rawauditPASS472files/2,513,600,033B/1739rows/81priorstages;335observed167+168 controls included. Nativefirstlayer0diffRMS2.429e-5/max.00105445 withmagnitudes recorded, sourcehiddenunavailable. Keepnegative/no-ship; remainingfixedcases sequentialwithouttuning. See docs/lighton4b-planner-heldout-provisional-results.md.

- 8 November2026: scheduler-only book attempt sourcea616/privatef231 TIMEDOUTfixed1200s at1054fullvocabrows/noEOS; prior660baseline+167/168controls/sealpassed, pairedarmnotrun. No completeplannerCER/WER/floorclaim. Initialforensicmountff39 failedbeforeaudit andinlineprivateHTTP400 requestrejectedbeforeworker; reviewedprivateinputrelay thenmirrored1457files/2,735,343,103B, audit4906 validates995archived+1054partial=2049rows/hash/finite/argmax/81stages, no models. Rights-sensitive recognizedtext/IDs/fullreport stayprivate. Inventoryfirst unchanged; separatelybudgetedstrict-prefixbookextension remainspendingtestedbundle. See docs/lighton4b-planner-heldout-provisional-results.md.

- Preserved successful frozen planner inventory child and separate post-retention NameError; independent remote audit closes472 files/1,761,212,921 bytes/1079 rows without inference rerun. Receipt failure and incomplete book timeout remain binding; no qualification.

- Preserved fixed-budget planner book replay:1536 cap/no EOS, all1054 prior rows+82 stages exact, independent98-file/1,745,200,955-byte/1536-row audit. Native1664.23s wall/6.234GB sampledRSS; capped diagnostic edits3716/955 versus complete upstream526/146. Frozen planner provisional panel1/3, unqualified/no ship; no further inference retry.

## Bounded LightOn4B vision ownership — 4 November 2026

Active branch `feat/lighton4b-vision-owner-20261104`, based on current main `17c96639a`. Adds an explicit default-off component mapping all 297 vision tensors and returning the 24-layer, width1024/head16/output2560 configuration. PR143 and the separate streamed projection work stay intact. The component validates names, shapes and F32/F16 types without reading payloads; malformed and missing tensors clear ownership. Hosted model-free and platform checks are required. Format5 production admission remains closed. Full 723-tensor ownership, original/native stage/logit/decoded parity, tokenizer and publication remain open; no release or support claim.

Initial hosted Build [41926266003](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41926266003) exposes an audit-copy duplicate symbol and iOS standalone-target placement error. Both are corrected separately; retain the initial failure. Full Build dispatch has no mode input and selects the complete matrix, including the explicit model-free ownership binary.

Corrected `fea7fc72f` actual full Build dispatch [41927088394](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41927088394) passes the Linux build and explicitly executes `test-lighton4b-vision-owner` with all297 per-tensor malformed controls. The complete dispatch passes all3 desktop builds, iOS, all3 Android legs, sibling, Flutter bundle and aggregate Build result. This is model-free ownership evidence only.

The separate contract [41928007006](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41928007006) correctly rejects drift of historically frozen `src/qwen35_vision.cpp` despite passing platform builds. Preserve this initial failure. The new ownership function is moved into `src/lighton4b_vision_owner.cpp`, restoring the historical vision implementation bytes exactly; no receipt hash, source amendment or gate is changed. Fresh hosted component build and contract evidence are required for this placement correction.

Final isolated ownership source `2b248c9cb` passes full hosted Build [41928227750](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41928227750), including actual Linux297-tensor controls, all3 desktops, iOS, Android3, sibling and bundle. Docs-only successor `daf5e5a28` passes the formerly failing [Ovis contracts41928385929](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41928385929), [decoded controls41928385638](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41928385638) and lint41928384905 without altering historical pins. Remaining model acceptance gates are unchanged.

## Retained earliest upstream drift — 5 November2026

Active isolated `audit/lighton4b-upstream-20261105`, stacked on PR150 `9ce83605e`. Frozen prefill layer outputs show smooth cumulative drift; the earliest and largest adjacent multiplicative normalized-L2 increase is layer0→1:1.37052144e-6→1.77949970e-6 (+29.84%), with max error3.21865082e-6→5.96046448e-6 against gold magnitudes1.78922069→2.71021986. This is an attribution target, not a new pass threshold. Prepare hosted exact retained layer1 replay on original/native layer0 outputs, retaining all26 source weight hashes/six frozen anchors and adding test-only source-postnorm/gate/up/activation-fed FFN boundaries. No full32-layer/original rerun, runtime edit, budget change or model qualification; all large initial arrays stay remote.

Retained upstream [41981848201](https://github.com/CrispStrobe/CrispEmbed/actions/runs/41981848201) at `132c800b6` passes22 same-input+4 source-normalized GDN+8 source-fed FFN pairs, with26 regenerated weight hashes and six byte-exact frozen anchors. Layer0→1 remains the largest adjacent normalized-L2 growth (+29.84%). Earliest local layer1 RMS output error2.38418579e-6 versus3.45225024; exact-input FFN projections retain2.15e-6–2.53e-6 discrepancies, while source gate/up-fed activation is2.38418579e-7 versus ordinary activation4.77e-6–6.44e-6. [Exact magnitudes/limits](docs/lighton4b-upstream-drift.md), [source-verified review](tests/results/qwen35-ocr/lightonocr3-4b-upstream-drift.json). No particular instruction/reduction cause or correction is established. Shared-synthetic fixture only; no full32-layer/original rerun, runtime/budget change or promotion of the retained290/291 negative gate.

[Q842001979476](tests/results/qwen35-ocr/lightonocr3-4b-q8-firstscore.json) and
[plain Q4_K42001983230](tests/results/qwen35-ocr/lightonocr3-4b-q4-firstscore.json)
compare actual first-position248,320 scores: max errors0.568259001/2.49422884,
row cosines0.998469710/0.976987541, reference norm1103.18604 and native
norms1078.98657/1238.58728. Both numerical gates fail at position0. Q8's two
IDs match original `[27,17251]` (`<figure`); Q4 emits `[20353,29]` (`<table>`).
Smokes cap2/noEOS; no full decoded qualification follows. Original internal
stages are absent, so earliest operator is unobserved. Preserve initial
42000741513/42000808436 missing-six and42001333434/42001338099 provider-version
failures as harness-only zero-position evidence. Exact `v1` spelling and explicit
six dependency repair change no score/reference/budget. Full native177-position
Q842001328483/Q442001333207 remain executing at exactfd150b98 source; full
comparer is prepared and registry remains empty pending their actual receipts.

Retained-score patterns42003109155/42003112983 preserve Q8top8 ranks, but Q4
flips the first two candidates: table-minus-figure gap-2.125→+0.760540;
positive-affine residualRMS0.428556 rules out a pure global scale/offset account.
Exact raw reports are linked in [the protocol](docs/lighton4b-bf16-quant.md).
Direct-quant firstscore42004610956/42004615158 is worse than legacy
(max0.647667/2.658515); BF16-vision42006393935/42006480602 also fails
(max1.092199/2.610071), with unchanged prefixes. No default promotion follows.
Use the separately predeclared independent mixed panel; never tune its heldout
cases from this observed form or from late-layer maxima.

The separately reviewed [one-position protocol](docs/lighton4b-bf16-quant-first-score.md)
loads the authentic BF16 original once, requires the frozen first-score anchor,
then independently streams immutable Q8/Q4 matrices into BF16 parameter storage.
Complete723 mapping,249 copied matrices,474 protected tensors and tied head are
checked/readback-hashed for both sequential arms. Explicit dequant→BF16 rounding
is distinct from the earlier F32-weight activation oracle. No F32 model, native
inference or full generation/reference is repeated. Six model-free structural/
negative/AST controls pass. A single bounded32GiB original CPU worker may run only
after source/resource review; no dispatch yet, and no quality/default promotion.

### Fixed mixed original BF16 mechanism check — declared, not quality selection

The Q4 first-token reversal prompted an explicitly exploratory check of the
existing attention/embeddingQ8 + FFNQ4 architecture on the same diagnostic.
[Exact immutable names, policy digests, provenance and capacity guards](docs/lighton4b-bf16-mixed-first-score.md)
are declared before dispatch:153 Q8 matrices,96 Q4,474 protected original tensors.
One baseline plus one mixed original BF16 prefill, no F32 model/native inference,
no conversion upload. The previous three-arm evidence is preserved independently
in PR157; this is not a new held-out calibration or decoded-quality gate.
Chunks decrease to65,536 elements, completed file cache is advised away, and
actual cgroup margin/effective RAM guards can reject rather than overrun capacity.

- **Bounded vision generalization diagnostic (6 November, pending):** task-owned
  source merges main `6c2d41d78` before code. The hosted-only
  `tools/ci-heavy/lighton4b_vision_generalization.py` loads the immutable original
  checkpoint's297 BF16 vision tensors (667,028,480 bytes), never its decoder.
  Actual pinned Transformers eager vision must first reproduce all34 retained
  form processor/vision stage hashes. Four frozen calibration/heldout RGB inputs
  then run through actual native frontend/vision and compare against independent
  original prepared inputs and new diagnostic source stages. First differing
  block operators are retained only after the observer reproduces every ordinary
  native coarse stage byte for byte. Geometry rotary controls cover each actual
  case; negative results remain report data. Memory/disk guards precede staging;
  artifacts stay remote90 days. This does not replace frozen decoded gold or
  qualify quality. Historical four-case CPU dispatch was not recorded; this
  diagnostic pins the already qualified AVX2 source profile. No full checkpoint
  or GGUF payload hash is independently rechecked by this vision-only lane.
  Initial source-only run[42166067458](https://github.com/CrispStrobe/CrispEmbed/actions/runs/42166067458)
  failed importing the transport SDK's undeclared`six` dependency, before any
  source download, build or inference. Preserved artifact13478943999 is1,239 bytes,
  SHA256`089649d1a4482935074e80ac8b86b81b03d642fa7ebf696f823da9266e9f5ed0`.
  The bounded retry fixes transport to the previously verifiedKaggle2.2.2 and
  explicitly pins`six==1.17.0`; mathematical/source controls are unchanged.

One source-only bounded cap34 replay will capture50 actual step33 arrays matching
nativeb988 trace names: actual input/positions,32layer outputs/finalnorm/head,
layer0norm/QKV/z/a/b/attention/residual/FFN. All34 score hashes andIDs must remain
exact against retained178 captureed4ef1b6. [Exact blueprint, scope and controls](docs/lighton4b-bf16-mixed-step33.md).
This is shared genuine-mixed prefix, not official-unquantized teacher context.
No native replay duplication; runtimeagent owns independent fullhead-roundAB.
BF16 source parameter rounding versus nativeF32 dequant remains explicit before
calling a stage difference an implementation bug. Productionruntime unchanged.

### Read-only shared-prefix step33 consumer — prepared, awaiting nativeAB

Originalsource8eeb completed50actualstages/34neutralrows, input68100/positions60,
receipt5aa5a802. Native42168142185/b988 fullheadAB remains pending.
[Closed paired consumer](docs/lighton4b-mixed-step33-comparison.md) authenticates
both, compares48rawstages with actualRef and separateBF16RNE controls, checks
head-only/nonhead invariance on identical prefixes and recordsmags/earliestfailure.
No modelinference/acquisition. One20min read-only job can retainall178source rows
andrawpairedstages90days in sameartifact, no modelpayload. Threeprovenance
negativecontrols pass; no dispatch before complete nativeidentityreview.

## Predeclared Q8 restoration sensitivity (6 November, pending)

The exact[calibration-only protocol](docs/lighton4b-restoration-sensitivity-v1.json)
freezes five arms before any new output: plainQ4,all mixersQ8,FFN-down-onlyQ8,
allFFNQ8 and fullQ8. Explicit selected-name counts are0/152/32/96/248. Immutable
Q4/Q8 source files are independently fully hashed; all475 protected tensors,
including tied head/embedding and vision, must match. Per-tensor donor/base
payload digests are frozen before forward and verified again on actual loaded
native bytes. The test-only overlay changes borrowed decoder pointers, never
production model/profile admission or frozen recipes. Current owner supports
Q4_K/Q8_0, notQ6_K. Actual native frontend/vision feed fresh independent decoder
caches for each arm on predeclared table/Arabic calibration images only; heldout
receipt/letter remain untouched. Compare one full first-score row against
originalBF16 and plainQ4, all32 block differences versusQ4, and two-token greedy
IDs/decoded prefix. No full generation/EOS or per-arm same-weight source oracle
claim. Model-free selector/uniqueness/guard controls precede model acquisition;
12GiB available RAM,20GiB scratch,2GiB output guards and35-minute process bound.
Single targeted portable hosted job; arrays retained remotely90 days. Gates and
precision stay identical across arms, with verified vision and final-headBF16
corrections enabled and rejected decoder/rotary alternatives disabled.

## Predeclared architecture partition of152 mixers (6 November, pending)

The [second calibration protocol](docs/lighton4b-mixer-partition-sensitivity-v1.json)
freezes six arms: Q4baseline0,Q8linear/GDN120,Q8full-attention32,allmixers152,
mixers+FFNdown184,andfullQ8248. The linear/full-attention groups are disjoint
and exactly exhaust the previous152 donor names; down is the separate32-matrix
FFN group. All248 Q4/Q8 donor digests and475 protected digests are already frozen
by first-panel policySHA`bc52de8180ef3b71d1d572add1b6e0998c8013697657388e44d16e599ad7aceb`
and must revalidate before forward. Model-free counts/disjointness/union controls
precede acquisition. The full-attention-only arm must preserve nativeQ4 block0–2
hashes, because its first changed layer is3. Same table/Arabic inputs,firstscore
and two-token diagnostic only; heldout remains untouched. Precision/gates remain
identical; current Q4/Q8 types only. Fresh independent caches,12GiB/20GiB/2GiB
memory/scratch/output guards,40-minute native and55-minute single hosted caps.
No production recipe/runtime/default/release changes; prior panel retained.

## Predeclared disjoint GDN projection screen (6 November, pending)

After preserving architecture-partition evidence, the
[projection protocol](docs/lighton4b-gdn-projection-sensitivity-v1.json) freezes
8arms with Q8counts0/24/24/48/24/120/184/248: Q4,QKV,Z,a+b,out,GDN,
mixers+down andfullQ8. The four projection classes are disjoint and exactly
exhaust GDN120; packedQKV stays whole. All248 donor/475protected hashes remain
pinned to the first-panel freeze and revalidated on actual loaded bytes before
forward. Model-free count/disjoint/union controls precede acquisition. Same
predeclared table/Arabic calibration inputs only,one full first-score row and
two decoded tokens; no heldout or full-generation/EOS qualification. Fixed
precision/vision/head gates,fresh caches,12GiB/20GiB/2GiB guards,45-minute native
and60-minute single hosted caps. Prior protocols/panels remain intact. No new
production profile,recipe,default,release or PR; noQ6_K admission.

### Bounded unchanged-file Q4 BF16 source mechanism baseline

The one-position genuine BF16 Q4 oracle already reverses the first token to20353;
corrected native full generation is independently running in42183620520. The
next source-only worker uses the unchanged immutable Q4 file, all249 effective
BF16 parameter hashes from the retained first-score receipt,474 protected
original tensors, tied head and exact official/Q4 first-score anchors. It records
independent greedy generation through actual EOS or256 tokens and every score
hash. There are no Q8 overrides, F32 model, new gold or held-out qualification.
The [fixed protocol](docs/lighton4b-bf16-plain-q4-freegen-v1.json) and model-free
admission/corruption checks precede one bounded CPU worker; decoded agreement
against corrected native requires both completed receipts. Precision sensitivity
selection belongs to a separate predeclared calibration-only experiment.

The first unchanged-Q4 source worker at83d91bf83 stopped before quantized weight
streaming: the genuine original anchor was02ca259b… instead ofa4bece23….
All723 original BF16 parameter hashes, five prepared inputs and four framework
wheel hashes match the admitted source. ID27 remains first, but234,579 logits
change (max0.29296875, RMS0.05778517); this is a rejected source profile, not Q4
numerical evidence. The [complete initial failure](tests/results/qwen35-ocr/lightonocr3-4b-bf16-plain-q4-source-initial/oracle.json)
and audit are retained. One retry explicitly caps ATen, MKL and oneDNN dispatch
to the previously observed AVX2 profile, captures actual CPU/backend metadata
before forward and retains both exact official/Q4 anchors. The original worker
omitted CPU ISA metadata, so hardware drift remains an inference pending replay.

The explicitly AVX2-capped retry also rejects the same02ca259b… original row
before any quantized streaming. It records AMD EPYC7B12, AVX2, identical Torch
gitcf30153…, MKL2024.2/oneDNN3.12, two threads and one interop thread; ISA caps
alone do not restore the frozena4 row. Both raw failed receipts remain retained.
One [distinct AMD-profile diagnostic](docs/lighton4b-bf16-plain-q4-amd-diagnostic-v1.json)
uses the twice-repeated02ca row as its explicit original anchor, retains the
unchanged249 Q4 effective weights and474 protected tensors, and records whether
the actual Q4 first row matches olde59 without treating a backend mismatch as
frozen parity. This is a separate reference profile, never a substitution for
frozen official/mixed evidence. It captures the full independent output through
EOS/cap for the same-weight native comparison; all original strict gates remain.

The AMD-only diagnostic landed on Intel family6/model79 and produced the exact
frozena4 original row, correctly rejecting its AMD anchor before Q4 streaming.
This directly measures a CPU-platform-dependent source result: identical weights,
inputs, wheels, threads and AVX2 caps give02ca on AMD23/49 and a4 on Intel6/79.
A final [closed two-profile protocol](docs/lighton4b-bf16-plain-q4-dual-profile-v1.json)
selects solely measured CPU vendor/family/model before any forward. Intel must
match a4 and Q4e59; AMD must match repeated02ca and separately reports its Q4
comparison to e59. Unknown hardware is rejected. All three prior negatives remain
retained; neither profile substitutes for the other, and no quality default moves.

A single bounded read-only Q4 consumer uses the existing dedicated paired-capture
job with closed`--plain-q4-full` mode: authenticate sourceversion4/bootstrap and
full receipt1096…, native42183620520/archive13488399938, retain all256 source
score rows, and compare only172 shared-causal rows0..171 with the actual portable
Ref binary plus equal/changed controls. Different contexts after171 are excluded.
The job uploads payloads for90 days and runs no model inference; all numerical
failures remain retained. No hidden/operator stage exists at171 in these captures.

[Exact recipe](docs/lighton4b-gdn-out-q8-recipe.md) is
`lighton4b-q4k-gdn-out-q8-v1`,notQ4_K_M. Exactly24 whole recurrent out projections
use authenticatedQ8 bytes;699 other tensors stay Q4-source byte-identical.
Payload delta125829120;new default-off gate/exact typed source+manifest metadata
and Q4/Q8 tensor-policy guards preserve all old recipes. Original selection and
protocol are fixed before full output. One bounded hosted job will run model-free
controls,all723 postpack tensor audits and actual serialized-file smoke equality
against prior source765020066 (all32 blocks/firstscore/two tokens) before complete
independent greedycap256 on calibration table/Arabic for BOTHQ4baseline/candidate.
References are retained genuineBF16 originals; heldout untouched. Parallel-dequant
1 is fixed for both and must match prior serial smoke hashes; precision candidate
gates0,verified vision/headBF161. No redundant222-row teacher replay,newdefault,
release or qualification. Resource/cgroup/process-group bounds and90-day remote
candidate+arrays are explicit in the protocol; no new PR.

## Predeclared A/logo heldout diagnostic and independent byte audit

After preserving calibration evidence8790b0f34,the
[heldout protocol](docs/lighton4b-gdn-out-logo-heldout-v1.json) fixes the unchanged
candidateSHA40e54560ed349c077100c4e39276d29c02b98d6bec3611ac7b3a88d5a771c710
against plainQ4 on legacycasehandwritten_letter. The actual image is a red capital
A/logo,not handwritten/paragraph OCR; no representative-quality promotion follows.
Genuine original sourcecapture e87983eb3c289b5a8b8218e875b863a52d3aa0d1c5d10eeafe10418d83989d48
is65tokens/EOS/notcapped and must validate before native output. First independently
rehash the complete3858198504-byte prior artifact,4156787616-byte model,all723
payloads,every archivedF32 array/greedy score inventory and rawcalibration metrics
on hostedCI; no bulk local download. Then verify unchanged C++/worker source26e6
and ggmlpins,112recipe/48parallel controls and132calibration smoke hashes before
one heldout source-firstscore/full independentgreedycap256 Q4/candidate pair.
Receipt and other heldout inputs remain untouched. Fixed vision/headBF16/parallel1,
precisiondiagnostic0;8GiBavailable/20GiBscratch/3GiBout guards,45min/heldoutarm,
180minoverall cap. Candidate stays unchanged and remotely retained by original
artifact; new evidence90days. LatestQ6loader is a separate lane,not included here.

### Independent upstream LightOn4B baseline prepared, not executed

[Source review and bounded protocol](docs/lighton4b-independent-llama-baseline.md)
pins llama.cpp6c01da627 and publisher8406c78c Q4_K_M/Q6_K/Q8_0 plus F16mmproj.
One prospective hosted CPU worker runs same observed form/table/Arabic, cap256,
greedy, exact source prompt-ID hash/geometry guards, immutable whole-file hashes,
raw text/IDs/EOS/timing/RSS. No original BF16 rerun or untouched heldout. Upstream
permuted/two-file weights and imatrix differ from CrispEmbed recipes; reported
publisher text-only KLD/invoice results lack a full reproducible source receipt.
9GiB available RAM/25GiB scratch guards and180-minute total bound; no dispatch
before exact source/preflight review. No runtime/default/release/alias/new PR.

### Physical upstream Q4_K_M native import audit predeclared

[The bounded audit](docs/lighton4b-upstream-physical-import.md) freezes all426
physical→native name/shape/type mappings, pinned publisher/native quantized files,
full249 native/independent dequant hashes and177 scalar-transform comparisons.
128-wide GDN V-head inverse columns cross256-value quant blocks, so a lossless
candidate must retain out blocks and reorder activations; whole-row QKV/Z/a/b
copies remain possible. No image-specific fit, requantization or full F32 model.
One authorized Kaggle CPU metadata/operator job only, RAM/disk guards before
transfers, no inference; preserve all negatives before runtime import design.

### Physical same-input GDN localization (prepared, not measured)

The reference-only `tools/gdn-primitive-probe/` and closed Kaggle controller
freeze actual first-four/first-sixteen projection inputs and five complete
source tensor spans. Native helper/state and actual first-sixteen attention
byte controls precede interpretation; source graph/backend and identical-input
out-projection controls distinguish convolution, normalization, gating, recurrence
and post normalization. No model forward, decoded-quality claim or production
GDN change is included. Hosted compilation and measurement remain pending;
see the probe README for source pins, batching limits and resource guards.

The initial GDN operator worker completed with native helper/state and actual
first-sixteen attention byte closure. Its raw source post-RMS buffer was not
materialized by CPU RMS/multiply fusion, so that intermediate comparison is
invalid. A reference-only output-flag correction preserves the original result
and retains strict composed/observed byte neutrality before interpreting a retry.
No production arithmetic change follows from the initial tiny component errors.

## Bounded physical attention primitive preparation

The six-arm same-feature cap2 experiment is preserved at evidence source
`3709c7dca6e23d0bc28b975922e18a815167d938`: none improves first-score RMS,
so physical native operators remain experimental/default-off. The next tools-only
probe freezes actual form layer2/layer3/positions and eleven authenticated layer3
source tensors in `tools/attention-primitive-probe/protocol-v1.json`. Duplicate
native first16 layer3 hidden must match actual captured main bytes before
interpreting exported Q/K/V; paired pinned upstream F16/F32-cache primitives use
these identical inputs, not an invented upstream hidden-state trace. Controller,
tokenwise cache replay, hosted compilation and independent setup review remain
pending. No new model forward, production math change, release or quality claim.

The cap256 table comparison is preserved as incomplete and one character worse than retained upstream. `docs/lighton4b-physical-f16-table512-v1.json` separately fixes cap512 for both actual pinned upstream and the unchanged native production-runtime/features/weight configuration. The frozen driver hard-caps256, so only an explicit reference-driver `--extended-table-cap512` opt-in changes; a same-profile rebuild must reproduce every old256 raw native score and all38 prefill stages before accepting any extension. It requires observer-OFF/ON full-response neutrality, exact old upstream256 token/probability and first-two-score/feature anchors, plus exact old native256 token and first-score anchors. This tests completion and longer output; it does not replace the original result or qualify a release. Existing-capture localization and selected actual source buffer-dispatch observation precede any further runtime change.

### Same-input CPU_REPACK operator isolation

The completed extended-table metadata identifies CPU_REPACK/extra for selected Q4 projections and mapped Q6 for QKV/head. `docs/lighton4b-source-repack-operator-v1.json` freezes five whole authenticated source matrices (36,464,640 bytes) and actual corrected native first-block inputs. The bounded operator-only probe compares borrowed, mapped and the public CPU extra-buffer allocation across pinned native/upstream GGML profiles at N1/N4/N16, preserving Q6 as a mapped negative control and both source/native whole-row orders. Native borrowed N16 must reproduce actual captured projections before interpretation. It loads no full model, changes no global vendor trait, and cannot establish decoded quality or an actual upstream hidden-state trace. Out-projection input reconstruction remains separate rather than substituting a different semantic input.

### Corrected composed table/Arabic continuation

Tools-only `lighton4b_composed_vision_calibration.py` freezes the actual aec0 form
binary/backend bundle and corrected gate tuple (Pillow/F16vision/F16attention1,
Q4repack/HEADBF160). One sequential worker authenticates both observed inputs,
complete table282EOS andArabic6EOS references/rows before any model payload.
Each source-feature baseline must close all frozen greedy rows and38 text
stages before the pixels-only composed arm. Old BF16 processor-patch hashes are
not reused for the corrected preprocessor; both arms must instead share new
patch/grid bytes. Actual merged-source byte identity is required before text
parity interpretation; complete decode/firstscore/CER/WER/EOS/cap/resources and
per-case upstream floor failures are retained even when negative. No runtime
rebuild, new reference forward, held-out or shipping/default promotion.

### Provisional held-out executor source preparation (2026-11-07; unrun)

Prepared a separately gated reference-only1536 CLI extension with512-prompt/256-image/2048-context admission, preserving old256/512 modes and product src/GGML/CMake bytes. Frozen three prepared inputs/references/scorers remain unchanged. New executor authenticates all inputs, runs hosted model-free CLI/API/link controls, requires observed167 raw/stage replay, then seals exact source/native token IDs/modalities/grid/positions/template before any held-out forward. Source preflight uses public pinned mtmd tokenization APIs/vocabulary-only text model with warmup disabled; no encode/decode. Four arms remain sourceOFF/ON full neutrality then nativecomposed/sourcefeature, fixed6000s percase/1200s perarm; raw rows preserved in verifiedlosslessarchives, capped/parse-invalid cases fail, provisional references never called humanGT. Model path is blocked until hostedcontrols receipt is frozen. Fourteen contract/preparation/lifecycle tests and15 historical sourcepins/env470 pass; C++ and hosted executor remain uncompiled/unrun, no held-out outputs inspected and no job launched.

### Held-out controls receipt pinned before outputs (2026-11-07)

Hosted874728 controls7b090c04 pass632.16s, all28owned outputs independently rehashed;10actual CLI admissions/rejections, both adapters compiled, syntheticvision37/attention255297/18Python tests pass. Pin receipt before any heldout output; frozen original selection unchanged. Prepare one fixed first-case executor after peer/bootstrap review; actual prompt/modality/position closure and observed167 replay precede heldout forward. No heldout model run or quality claim yet.

### LightOn4B bounded upstream text localization — 7 November 2026

The corrected composed table has identical upstream vision features yet retains a one-character observed quality-floor miss. Prepare the [reference-only text trace](docs/lighton4b-upstream-text-trace-v1.md): same pinned upstream binary OFF/ON, all282 frozen score/ID/text/EOS/dispatch anchors, actual prefill and same-prefix position126 live tensors. No production or quantization change, no original/F32 model reference, no held-out inference. Four tiny controls pass, including applying the exact layered patch to pinned primary source. Hosted source/bootstrap review and one bounded Kaggle CPU execution remain pending; no numerical or quality result is claimed.

The second upstream text trace completed OFF/ON with all282 frozen score hashes, IDs/text/probability records/EOS/vision/dispatch exact. Its reader-only negative counted the pinned two-zero-token sequence-removal compatibility probe before actual prompt graphs[4,72,6,4]. Seven tiny controls now verify explicit probe exclusion without relaxing86-token/input/position alignment. Prepare one300s artifact-only reader on immutable8df160 capture; no inference rerun or production change. Preserve initial and reader negatives separately from callback neutrality.

Artifact-reader setup stopped15.738s before analysis because Kaggle silently omitted the failed-status producer from resolved mounts (confirmed service metadata). Prepare peer-reviewed private server-side transport of only the immutable915-file/633MB capture, followed by the same strict reader: no model/inference, URLs outside Git/log/output, four streams, exact per-file SHA/size,900s worker/1200s bootstrap. Eight tiny admission/transport controls pass; no new numerical result yet.

Relay transport rehashed all915files/633MB successfully (~40s); reader6.263s then rejected an incorrectly assumed reserved fourth probe axis. Actual authenticated positions are first3axes[0,1], reservedfourth[0,0], matching pinned `llm_graph_input_pos::set_input` normal-token `[p,p,p,0]` documentation. Correct only the exact guard/fixture and preserve this reader negative; actual authenticated probe admission plus8controls pass. No model/inference rerun.

### Observed-table source-fed GDN mechanism replay —7 November2026

Prepare `tools/gdn-trace-replay` after merging current main cc519. Reuse immutable0bbe GDN blueprint and actual source5a8 capture: native16 actual GDN/quantizedRAW-attention byte closure first; actual upstream4 convolution/SiLU/postnorm/preferred-attention closure before interpreting counterfactuals. Ten predeclared operator runs separate preferred Z/alpha/beta inputs from current/native-source graph math; no model/decode/heldout/recipe selection. Five original publisher spans6,030,080B only, no F32 weight matrix.4GiBRAM/6GiBscratch,1800sCPUworker/2100sbootstrap, builds+backend setup beforeparametertransfer. Four tiny protocol controls pass; hosted compile/source-backed replay remains pending independent review. No runtime fix inferred from algebra.

### Default-off physical GDN source-operator candidate

The actual-input replay `2f1261053` closes source convolution, SiLU, post-normalization, preferred output and nonzero next state. A separate unqualified candidate `CRISPEMBED_LIGHTON4B_PHYSICAL_GDN_SOURCE_OPS` retains the existing scalar log1p softplus (already exact upstream) and tests source-shaped convolution/QK RMS/K1 recurrence/post-RMS/SiLU operators. It preserves all quantized projections, output routes, old code when disabled, and distinct cache-mode rejection. The [bounded operator protocol](tools/gdn-hybrid-probe/protocol.json) predeclares 14 runs and an actual nonzero-state continuation; synthetic cache/gate controls execute before five parameter ranges are fetched. Hosted compilation and source-fed equivalence remain pending; no decoded or held-out qualification is claimed.

## Physical GDN full observed-case A/B preparation

Operator source `cd50e9e69` passed actual source four-token/nonzero-state closures (receipt `6b1f4f9c`). A separate tools-only [bounded table/form A/B](docs/lighton4b-gdn-full-ab-v1.md) rebuilds those exact runtime bytes, closes OFF all282/167 rows and38 text stages before independent ON greedy cap512. Only the default-off physical GDN gate changes. Preparation is not dispatch or quality qualification; table and historical-receipt floors remain unresolved. No release/default/app pin change.

### Bounded source-fed FFN SwiGLU attribution

The hybrid GDN full decode remains a binding negative and stays off. The next tools-only [predeclared operator protocol](tools/swiglu-source-probe/protocol.json) compares actual captured upstream4/nativeOFF16/nativeON16 gate/up inputs using scalar versus native/upstream fused SwiGLU. Whole actual activation and projection closures precede interpretation. Gate/up are Q4_K; down is Q6_K, all45,895,680 original published GGUF bytes independently range/hash checked against physical-pack920b, without changing a tensor recipe or global repack. Public Q8_K converter interventions are distinguished from live internal buffers; forced-input output equivalence is measured. No model inference, heldout tuning, runtime change or quality claim is authorized by component results alone.

### Actual FFN postnorm code attribution

The [SwiGLU proof](https://github.com/CrispStrobe/CrispEmbed/blob/998a08bec/docs/lighton4b-swiglu-source-probe-results.md) shows no integer-code amplification from scalar activation alone. The next [tools-only protocol](tools/ffn-postnorm-probe/protocol.json) authenticates its actual source4/nativeOFF16/ON16 postnorm and gate/up arrays, streams only unchanged Q4 gate/up26,542,080bytes, requires actual projections and RAW forced-Q8 closure, and separates fixed-route input drift from same-input route effects. Code-space source/native scale/integer corners retain coupled sums and record sign changes/reconstructed activation magnitudes; they are explicit interventions, not captured CPU_REPACK buffers or model states. No runtime/globalrepack/recipe change, model inference, heldout tuning or quality promotion.

## Combined GDN/repack diagnostic preparation

The individually negative global repack and physical GDN alternatives remain off/unqualified. A [frozen combined observed-case A/B](docs/lighton4b-combined-gdn-repack-ab-v1.md) tests their interaction only: table/form cap512, exact OFF all282/167 rows+38 text/vision stages before both flags ON, all other settings/weights fixed. Current source-fed controls, bounded216-entry quantized cache and no F32 weight cache are mandatory. Preparation is not a quality or release claim; no held-out rerun or recipe tuning.

- Active bounded LightOn4B lane: implement default-off physical Q6 tiled block reduction from pinned6c01 primary source; preserve native legacy for batches<8, all original quantized storage, no global vendor edits. Same-input full source140/native16 operator controls precede decoded table/form A/B; differing source/native graph boundaries remain explicit. No promotion.

**Physical Q6 tiled continuation:** the default-off helper closes all 68 retained operator cases (including the full actual 140-token QKV); this is not decoded qualification. A separate model-free gate/cache fixture and observed table/form full A/B keep combined GDN/repack ON in both arms and change only Q6 tiled. Strict previous combined OFF rows/stages, EOS, immutable model/input hashes and quantized-only cache bounds are prerequisites. Preserve failures; no default or release change.

**Corrected physical Arabic continuation:** reuse the exact hosted Q6 full-A/B binary and immutable model. Admit old six-token Arabic EOS and all score/stage/vision anchors before enabling GDN source math + Q4 repack + Q6 tiled together; this is an explicitly declared three-mechanism comparison. Frozen source/gold remain unchanged; full independent greedy/EOS, raw transcription floor and layer magnitudes are recorded. No runtime rebuild, heldout tuning or shipping claim.

- 8 November2026: prepare a separate frozen provisional scheduler replay, changing only PHYSICAL_SOURCE_PREFILL0→1 against the fully audited previous corrected panel. Same three cases, labels, scorer, weights, cap1536/context2048; no tuning or promotion. Union earlier diagnostic1536 CLI/shared96-byte metadata exporter with exact source-proved production87d; hosted same-source controls precede any case. Both observed167/168 and complete prior-case rows/stages/input seals must close. Rights-sensitive book outputs remain private. See docs/lighton4b-planner-heldout-execution.md; runtime owns observed-only393b audit independently.

- 8 November2026: prepare separately budgeted book timeout follow-up only after forensic preservation and inventory-first completion. Original plannerON timedout1200.27s with1054retainedrows/noEOS; old660baseline/335observedrows+sealpassed, no newcompletequalityclaim. Inventory post-run wrapper will retaintested a616 cap1536 exe/libs (separatehashedmanifest/no modelpayload). Proposedfollow-up reusesbundle, authenticatesoldbaseline withoutdecode, strict1054rawprefix+prefill/visionSHA reproduction, thencontinues freshindependentON-onlygreedy under2400arm/4200worker/cap1536unchanged. No runtime/source/scorer/gate changes or tuning; producerbindingsfailclosedpendingactualinventory/audit. See docs/lighton4b-planner-book-extended.md.

- Scoped Q6 tiled integration: preserve source00c5 arithmetic and hosted8fc structural/decoded harness bytes, current main, old gates and public no-ship fences. Source-fed68-case/full140 proof and38 structural checks pass; observed table/form floors pass with opposing form WER/score changes documented in [runtime scope](docs/lighton4b-q6-tiled-runtime.md). Arabic now preserves exact six-ID/text/EOS output, but the corrected frozen receipt still fails: 25/768 content character edits and 19/144 word edits versus source 24/768 and 18/144. The unchanged frozen panel is complete with two of three provisional case floors met: two-column 297/2981 character edits and 87/556 word edits versus source 526/146; authored inventory zero edits and 15 cells exact. Preserve the receipt failure and all three independent raw audits (1398 files, 7,439,126,325 bytes, 5168 rows); default off, no aggregate waiver or alias/release promotion. Reference tools remain excluded from production installation.

- Final scheduler-only frozen panel: receipt468EOS retains25/768 character and19/144 word edits versus source24/18; inventory248EOS remains exact. The separately budgeted two-column replay reproduces all1054 retained rows and82 stages, then hits cap1536 without EOS (capped3716/2981 characters,955/556 words versus complete source526/146). Artifact-only audit closes98 files/1,745,200,955 bytes/1536 rows; the scheduler panel meets only1/3 provisional completion/content floors, distinct from prior no-planner2/3. Preserve timeout and cap negatives, provisional labels and private book outputs. [Immutable evidence](https://github.com/CrispStrobe/CrispEmbed/blob/b80c4c7824e11cf4a8d3cc24d8f6a53e675e74c3/docs/lighton4b-planner-heldout-provisional-results.md); all experimental gates default-off, no ship, no tuning/aggregate waiver or code/default/release changes.

### OCR reported-failure and result-layout candidate — 12 November 2026

The [bounded API evidence](docs/ovisocr2-error-propagation.md) preserves the
unchanged native patch bound and distinguishes reported failure, proven blank
success and legacy unknown emptiness. Source `458458b2a` passed hosted CPU
27/27 commands (107 native controls) and T4/SM75 CUDA 29/29 commands, with the
same synthetic nine IDs/EOS and real-page rejection before vision. This repairs
false successful blank reporting; it does not establish large-page model quality.
Subsequent Python/Dart complete-result mirrors and model-free production
three-region/read/render controls await one combined-source hosted batch. Dart
32-bit and other native platforms remain unqualified. No release, version, app
immutable pin, size gate or model-quality policy changes; retained native bundles
remain remote, and private configuration remains outside Git.

### OCR HTTP reported-failure follow-up — 12 November 2026

Independent combined-source review at `5839a35ef` found that `/ocr/pipeline`
and `/ocr/document` still converted the new NULL-text failure sentinel into a
successful empty response. The bounded server correction returns HTTP 500 JSON
with the copied native diagnostic, preserves non-NULL blank success, and frees
request-owned rendering/image/temporary resources on document failure. Existing
context locks and response formats on success remain unchanged. The
[model-free production-server control](tests/ocr_server_failure_status.py)
checks repeated real lazy unified load failure, ordinary/review/document errors,
and legacy non-NULL blank success without models or inference. Python syntax and
changed-line clang-format 18 checks pass; compiled server execution remains a
hosted combined-source gate. Browser serialization and legacy engines without
explicit outcomes remain separately unqualified. No release/default/app pin change.
### Planner retained common-prefix attribution —12 November2026

Artifact-only [93-row audit](docs/lighton4b-planner-common-prefix-audit.md) finds first different decision row92 after identical prior tokens. Input/inputnorm exact; first retained difference is layer0 Q6 QKV RMS2.23094e-7/max3.81470e-6, with batch16 versus4. Drift grows to layer31 RMS0.0575813; row92 winner changes with ON margin0.0591183. Complete OFF660EOS versus ON1536/noEOS remains negative. No model forward, tuning or default/release change. Next, if authorized, use a separately frozen source-fed operator/state intervention before attributing unique causality or proposing arithmetic changes; keep later different-prefix logits out of same-input claims. Reusable consumer is an unexecuted CLI adapter of the exact executed worker, with original source/report SHA retained.

The subsequent artifact-only actual-source comparison places first source/OFF divergence92 and source/ON405. ON's92 decision follows source; firstscore numerical RMS nevertheless worsens0.128943635→0.143885652. At405 source/native RMS0.193178752/max1.027262449 and native winner margin0.011495590. No source hidden book stages exist in the retained capture. Next bounded neutral original/native same-prefix405 trace must reproduce admitted outputs before interpreting new stages; no heldout tuning or completion waiver follows.


### Physical fused SwiGLU observed continuation — 12 November 2026

The [complete observed A/B](docs/lighton4b-swiglu-observed-results.md) preserves initial postprocessor negative and authenticates the same candidate519c3d/tested bundle, all996 retained files and unchanged physical model. Three completed arms are reused; only formON/ArabicOFF/ArabicON execute. All historical OFF rows/stages close; all three upstream floors pass. Table character/word edits321/92→20/6 improve, form165/43→175/45 regress, Arabic0/0 unchanged; allEOS. Actual form first4 ON fused activation/down are source-bit-exact, while table score max and Arabic score RMS worsen. Independent small review recomputes decoded metrics and eight source-bound arrays; no independent full-raw audit or qualification claim. Keep gateOFF, old alternatives and receipt hashes. Next separately prepare fixed receipt/book/inventory regression replay with unchanged labels, weights, caps and floors; source controls and frozen historical baseline admission precede any dispatch. No tuning, default/release/alias/app change.


### Fixed SwiGLU panel — audited bounded result, 12 November 2026

[Final inventory continuation and complete ledger](docs/lighton4b-swiglu-fixed-inventory.md) close all six planned fixed forwards across the preserved original producer and only the two previously unrun inventory arms. Candidate519c/controllera616/model843e66, original provisional labels/scorer, cap1536/context2048/threads4 and1200-second inventory arms remain unchanged; tested bundle reused, no C++ rebuild or completed-arm/source-feature/source-model repeats. All historical OFF rows/stages/stops close. Receipt improves25/19→24/18 edits and meets source floor; inventory remains248EOS/zero edits/all15 cells exact; book remains1536/noEOS with3716/955→3604/973 capped content edits versus complete source526/146. Combined ON passes2/3 provisional floors, remains unqualified/default-off.

Original sourcec723 stops before inventory at an unclassified joint resource/seal guard with individual readings unavailable. Successful private relay preserves616files/5,444,674,895bytes once; independent partial audit199e7791 closes590declaredfiles/5,443,427,617bytes/all4340rows. Fresh unchanged inventory guards record RAM17.97/22.73GB, output20.93/20.51GB and exact seal, without explaining the earlier cause. New modela88b5341 and corrected inventory audit80c59b63 close207files/849,114,811bytes/496newrows, linking4836rows total. Initial reader KeyError is retained; scoped-field correction repeats only artifacts, no inference/data/scorer/gate/budget changes. Original candidate git-rev log bytes are unavailable/never independently rehashed; pinned source files, tested bundle and20other logs verify. First-score RMS improves while max error worsens; timing remains diagnostic. Preserve book failure, observed-form regression, source-trace limits and every initial negative. No qualification, aggregate waiver, tuning, default/release/alias/app change; no CI, push or PR from this lane.
### Physical LightOn4B source RoPE candidate (prepared; unqualified)

A separate `CRISPEMBED_LIGHTON4B_PHYSICAL_ROPE` default-off path preserves the
legacy scalar rotations and all existing experimental gates. The source-fed
operator proof at `ca50e78dc` establishes native/upstream GGML IMROPE byte equality
on actual normalized Q/K and positions; it does not establish decoded quality.
The candidate uses the pinned source partial64/256 IMROPE with sections11/11/10,
three explicit integer position axes and a reserved zero fourth axis. Exact
physical CPU/profile admission and attention/outer decoder cache identities
reject mixed-mode continuation. No model weights or F32 weight cache are added.

Pending acceptance: authorized Kaggle builds and model-free source-node/chunk/
position/cache controls, then separately frozen observed table/form/Arabic A/B
with legacy score/stage closure before independent full greedy ON decoding.
Preserve all source negatives, floor failures, EOS/caps and component magnitude
errors. No held-out tuning, release/default change, qualification or promotion.
## Physical RoPE observed audit limits — 12 November 2026

The [independent small-artifact audit](docs/lighton4b-physical-rope-observed-audit.md) binds runtime `a8a22749ab0b757ae1f317b6fa5b84ffd148b939`, controls `855471a734c3188fcf6e83b93eeaac7ba6f101a51728ff838b5b04e6babf8d2e` and observed producer `aaf5298b944cea3d53d7e6e4ce88da78c58c3cec6a651733c5aff993fa4c6ffc`. Exact ON quantized-source outputs do not resolve table/form regressions against original BF16 outputs. Any adoption remains dependent on separately authorized actual decoded-quality/platform/cache gates; no held-out or default promotion is justified. Complete raw-inventory rehash is outside this17-vector audit. Preserve the immutable producer, prior controls/build-only decoder-compose limit and all historical negatives; do not repeat model forwards for report-only verification.
## Physical RoPE receipt attribution after fixed raw closure — 12 November 2026

The [completed independent fixed audit](docs/lighton4b-physical-rope-fixed-audit.md) binds candidate `a8a22749ab0b757ae1f317b6fa5b84ffd148b939`, producer `8001a29fab5abc3481e601168e10ca4383d10060ad7e4356a9110eb345c0b56a` and raw proof `d0bf3b45fa69e8197452a9846bd7f77dfddda28d93549a0c8a063e12aed68a28`. Pending: attribute the remaining receipt ON stage/decoded regression with exact source/native inputs, absolute errors and magnitudes before proposing any new arithmetic candidate. Book and inventory source-floor improvements do not waive receipt failure or earlier observed BF16 regressions. Preserve original failed artifact audit and three provenance limitations; no model rerun for already-closed raw inventories, held-out tuning, qualification/default/release/app promotion.

### Whole-decoder physical Q6 observed result — 13 November 2026

The default-off physical full-Q6 profile completes all three observed cases at
source `0b576d0e3`: table 222/form 182/Arabic 6 tokens, all EOS and exact pinned
upstream Q6 IDs/text. Against the same BF16 outputs, character/word edits improve
from historical Q4 table 348/97 to 0/0 and form 189/46 to 154/31; Arabic remains 0/0.
Ten native controls and 13 Python tests pass. The lossless 249 Q6/474 F32 import
preserves 177 source small parameters and 297 vision tensors; Q4 repacking and F32
text-weight caches are absent. [Result and scope](docs/lighton4b-full-q6-observed.md).
Only the three native Q6 cases were forwarded; historical Q4 and source/BF16
outputs were reused. A unit-fixture convolution-rank error was corrected before
model transfer and the normal retry passed. Representative input quality and
broader platforms remain follow-ups; form still differs from BF16. No default,
model publication, release or application-pin change.

### Physical Q6 importer destination alias repair — 13 November 2026

Bounded source: merged full-Q6 importer at `40544f7d3`. A model-free sentinel
reproduced an actual destructive error: `--report` aliasing an input replaces it
with failure JSON even when source identity fails; aliasing the candidate also
allows the final report to replace the converted model. The importer now rejects
source/destination and destination/destination aliases before any report write,
including resolved symlinks and existing hardlinks. Ordinary distinct-path
failure reports remain available. Four targeted model-free tests pass, covering
source preservation and absent output/partial aliases as well as prior descriptor,
small-parameter and row-transport controls. No model forward or native build is
needed for this Python-only repair; runtime bytes, quantization and default gates
are unchanged. Representative Q6 quality and platform follow-ups above remain.

The sibling Q4M importer has the same verified failure: a tiny source sentinel
was overwritten by its failure JSON when `--report` named that source. It now
uses the same pre-write resolved-path/hardlink rejection. Five Q4M controls and
four full-Q6 controls pass, including independent report-alias preservation
cases for both importers. The Q4M header/type/transport controls remain unchanged;
no model rerun, native build or production-runtime change is needed.

## Georges personal pronouns and evaluation parity

- Preserve the original clause boundaries in authored tests and send the same normalized contexts to Latin BERT as the live helper.
- Check whether a personal pronoun unseen for the proposed sense is weak evidence when several competing readings also take personal pronouns. Retain the veto for ambiguous short phrases unless independent evidence supports a reading.
- Recheck frozen dictionary citations, authored examples, passage suites and live helper predictions. Record both accuracy and abstentions.
