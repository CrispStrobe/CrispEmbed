# Unlimited-OCR-2 Q4_K recipes

Goal: the smallest Q4_K-class GGUF whose final-output cosine clears the owner's Q4_K
bar ([precision-acceptance.md](precision-acceptance.md), > 0.94), and Q8_0 > 0.97.

## Method

- **Cases**: the four frozen original captures in `tests/results/unlimited-ocr2/trial.json`
  (paragraphs, table, receipt, german; 146/138/306/164 original-Python IDs). The pages are
  re-rendered with the frozen renderer and must reproduce the recorded PNG SHA-256s
  (`unlimited_ocr2_q4k.py render` pins matplotlib's DejaVu fonts, as on the original Kaggle
  capture; all four match on hosted Linux).
- **Reference**: native F16 (the published `unlimited-ocr-2-f16.gguf`, revision
  `e3af0c0c`) on the CPU, tiled + fast decoder. In every sweep it reproduces the original
  IDs exactly on all four cases free-running, so it stands for the original model.
- **Metric**: teacher forcing on the original IDs (`CRISPEMBED_UNLIMITED_OCR2_FORCE_IDS`,
  default off) and the raw lm_head logits of every step (`CRISPEMBED_UNLIMITED_OCR2_LOGITS_OUT`):
  per-position cosine over the full 129,280-entry vocabulary, at every forced position plus
  the EOS position. "Final cos min" is the minimum over every position of every case.
  Free-running decoded IDs and the text with box coordinates stripped are compared too.
- **Build**: portable (`-DGGML_NATIVE=OFF -DCRISPEMBED_NATIVE=OFF`, and the heavy-cpu
  `build_mode=portable` once merged), recorded in each run's `build-mode.txt`; hosted CPU
  AMD EPYC 9V45, 4 threads.

Tools: `tools/unlimited_ocr2_quant_recipes.json`, `tools/ci-heavy/unlimited_ocr2_q4k_sweep.sh`,
`tools/unlimited_ocr2_q4k.py`. Receipts: `tests/results/unlimited-ocr2/q4k-sweep/<run>/`.

## The `v.pos_embed` stop (v3) and its fix

The retained v3 Kaggle panel stopped before any Q4 forward with "Protected source
type/shape/payload differs: v.pos_embed". The quantizer did keep the tensor: F16, payload
byte-identical (SHA-256 `4ad5e4c3...`). The published F16 stores it as `[3145728, 1]`, and
ggml's GGUF writer drops trailing unit axes, so the output stores `[3145728]`; the v3
audit compared raw stored shapes. The protection is not dropped: the v3 contract
(`tools/unlimited-ocr2-q4k/contract.py`) and this sweep's census
(`unlimited_ocr2_q4k.py census`) compare type, payload SHA-256 and the semantic shape
(trailing unit axes canonicalized) of `v.pos_embed`, both patch embeddings, the
newline/separator/CLS vectors and the output norm. Every recipe below passes
(`protected_ok`). The 1-D `v.pos_embed` is never quantized (the quantizer only quantizes
tensors of rank >= 2); every q8_0-based recipe and the policy also keep the CLIP table
`c.pos_embed` at F16 (production q8_0/q4_k store it Q8_0).

## Results (hosted CPU, portable)

Size in MiB of the whole GGUF; Q8_0 = 3,397 MiB (`q8`), F16 = 6,383 MiB.

### Baselines and sensitivity (base Q8_0, one group lowered)

| Recipe | Contents | MiB | Final cos min (case) | Free-run IDs exact | Text = F16 (boxes stripped) |
|---|---|---|---|---|---|
| q8 | all Q8_0, c.pos_embed F16 | 3397 | 0.9739 (receipt) | 1/4 | 4/4 |
| emb | + embedding Q4_K | 3319 | 0.9741 (german) | - | - |
| egu | + expert gate/up Q4_K | 2627 | 0.9745 (receipt) | - | - |
| head | + lm_head Q4_K | 3319 | 0.9706 (receipt) | - | - |
| edn | + expert down IQ4_NL | 3012 | 0.9587 (german) | - | - |
| edq40 | + expert down Q4_0 | 3012 | 0.9565 (paragraphs) | - | - |
| clip | + CLIP blocks Q4_K | 3253 | 0.9468 (paragraphs) | - | - |
| att | + decoder attn q/k/v/o Q4_K | 3360 | 0.9426 (table) | - | - |
| shx | + shared experts Q4_K | 3361 | 0.9192 (paragraphs) | - | - |
| sam | + SAM blocks Q4_K | 3357 | **0.7989** (german) | - | - |
| exp4 | all routed experts 4-bit (gate/up Q4_K, down IQ4_NL) | 2242 | 0.9630 (table) | 0/4 | 4/4 |
| q4k | production `q4_k` (12 Q4_0 fallbacks) | 2152 | 0.9567 (german) | 0/4 | 4/4 |

Runs 41589463950 (q8/q4k/exp4 + free), 41589467110 (egu/edn/edq40/shx),
41589470353 (att/head/emb/clip/sam). Mean per-position cosine stays >= 0.994 for every
recipe except `sam` (0.989); the minimum sits on a few box-coordinate digits (positions
4-13 of table/german), where adjacent numbers are near-ties. Every free-running
divergence, Q8_0 included, is a box coordinate (max delta 3 px); the text with boxes
stripped equals F16 on all four cases. The MoE router makes single groups non-monotone
(e.g. `shx` below `exp4`): a perturbation that flips one expert choice at a coordinate
token costs more than the bytes suggest. The SAM encoder is the one hard no for 4-bit
(the production quantizer already keeps `v.*`/`c.*` at Q8_0).

### Round 2 (base production q4_k, Q4_0 fallbacks replaced)

Run 41616154269. `q4kn` = production `q4_k` with the 12 Q4_0 fallbacks (expert
`ffn_down`, 896 wide, and the 6848-wide dense layer-0 `ffn_down`) stored IQ4_NL and
`c.pos_embed` F16, so the file holds no legacy Q4_0. The repeated `q4k` arm reproduced run
41589463950 to every printed digit (portable build, different runner).

| Recipe | Contents | MiB | Final cos min (case) | Free-run IDs exact | Text = F16 (boxes stripped) |
|---|---|---|---|---|---|
| q4kne | q4kn + embedding Q4_K | 2074 | 0.9512 (german) | 0/4 | 3/4 |
| q4kn | q4_k, no Q4_0 | 2153 | 0.9523 (german) | 0/4 | 3/4 |
| q4kns | q4kn + shared experts Q8_0 | 2189 | 0.9634 (receipt) | 0/4 | 4/4 |
| q4kna | q4kn + decoder attention Q8_0 | 2190 | **0.9237** (paragraphs) | 0/4 | 4/4 |

The one text change in `q4kn`/`q4kne` is the receipt's first layout label
(`title<LEVEL1>` read as `text`). Raising attention to Q8_0 lowered the minimum
(`q4kna`): with the shared experts at 4 bits it moves a different router decision. The
shared experts are the sensitive part of the decoder (cf. `shx` alone).

## Winners

| Policy (`CRISPEMBED_QUANTIZE_UNLIMITED_OCR2_POLICY`) | Recipe | MiB | vs Q8_0 | CPU final cos min | CUDA T4 final cos min | Text = F16 (boxes stripped) |
|---|---|---|---|---|---|---|
| `unlimited_ocr2_q4k_v1` (smallest above the bar) | q4kne | 2,074 | 3,397 (-39%) | 0.9512 (german) | 0.9443 (receipt) | 3/4 |
| `unlimited_ocr2_q4k_shared8_v1` (recommended) | q4kns | 2,189 | 3,397 (-36%) | 0.9634 (receipt) | 0.9540 (paragraphs) | 4/4 |
| `unlimited_ocr2_q8_shared16_vision16_v1` (current-runtime candidate, 19 Dec) | q8sh16_vall16 | 3,817 | 3,397 (+12%) | 0.9853 (table) | 0.9766 (receipt) | 4/4 |

The Q8 row is measured on the current runtime (source `6759193f3`; Round 5 below) and remains
unpublished. The Q4 rows above retain their 3 November measurements; current-runtime Q4 re-scores
are in Round 4.

Both: base `q4_k` from the published F16; routed expert gate/up, decoder attention and
the small DASH/index projections Q4_K; expert `ffn_down` and the dense layer-0 `ffn_down`
IQ4_NL (no Q4_0); the production guards keep SAM/CLIP vision, projector, embedding and
lm_head at Q8_0; norms, `v.pos_embed` and
`c.pos_embed` F16. `v1` adds `l.embed_tokens.weight=q4_k`; `shared8_v1` keeps the
shared experts Q8_0. The quantizer refuses either policy for another model or base type
and stamps `unlimited_ocr.quantization.policy`; `tests/test_unlimited_ocr2_quant_policy.py`
keeps the C++ tables equal to the measured recipes.

`v1` is the smallest recipe that clears 0.94 on both devices, by 0.004 on CUDA, and changes
one layout label (receipt `title` -> `text`). `shared8_v1` costs 115 MiB more, clears with
0.014 margin on CUDA and keeps the text; it is the `Q4_K_MIX` publication recipe
(`docs/unlimited-ocr2-publication-v1.json`, `precision_gate` cosine, receipt
`tests/results/unlimited-ocr2/q4k-precision-q4kns.json`). Not published. The publisher now
quantizes a recipe from its declared source (F16 here) and passes `quantize_env` as
environment; the publication run converts F16 afresh and must match the published F16
SHA-256 (`487b887e...`) the receipts were measured on, or be re-scored.

No recipe is token-exact against the original: every free-running divergence, Q8_0
included, is a box coordinate (max 2-3 px) or, for `q4kn`/`v1`, that one label; every case
reaches EOS before the 1,024-token cap.

## Device confirmation (Kaggle Tesla T4, portable host build, CUDA arch 75)

Reference: the same CPU F16 teacher-forced run on the Kaggle CPU (Intel Xeon 2.0 GHz; it
reproduces the original IDs on 4/4 there too). Kernel `crispembed-unlimited-ocr2-q4k-cuda`
v1 (commit `a65b3b3c`) and v2 (`a44590b7`); receipts `q4k-sweep/kaggle-cuda-v1`, `-v2`.

| Arm | MiB | CUDA final cos min (case) | Free-run IDs exact | Text = F16 (boxes stripped) |
|---|---|---|---|---|
| F16 on CUDA | 6383 | 0.9789 (german) | 4/4 | 4/4 |
| q8 (Q8_0) | 3397 | **0.9555** (paragraphs) | 1/4 | 4/4 |
| exp4 | 2242 | 0.9658 (receipt) | 0/4 | 4/4 |
| q4kns = `shared8_v1` | 2189 | 0.9540 (paragraphs) | 0/4 | 4/4 |
| q4kn | 2153 | 0.9497 (german) | 0/4 | 3/4 |
| q4kne = `v1` | 2074 | 0.9443 (receipt) | 0/4 | 3/4 |

The CUDA backend alone costs about 0.02 (F16 on CUDA 0.9789 against CPU F16). Q8_0 on CUDA
is **below the 0.97 Q8_0 bar** in this early sweep (0.9555; CPU 0.9739); Round 3 and Round 5
later add recipes that clear 0.97 on both devices, while the published Q8_0 was not re-scored.
(`q8` is quantized from the published F16 with `c.pos_embed` F16, so it is not
byte-identical to the published F32-sourced Q8_0; the published file was not re-scored.)

## Round 3: CUDA Q8_0 lane (Kaggle T4, 8 November 2026, source 15d8fefe)

[Summary](../tests/results/unlimited-ocr2/q4k-sweep/kaggle-cuda-v3/summary.md). Same kernel and T4 as v1/v2.
The current runtime has moved: the F16 CUDA control's paragraphs case is now 0.9989 (v2 0.9879) and plain
`q8` is **0.97000** (v2 0.9555), exactly on the bar. Keeping decoder groups at F16 adds margin:

| recipe | MiB | CUDA final cos min (case) |
|---|---|---|
| q8 | 3397 | 0.9700 (paragraphs) |
| q8at16 (attention F16) | 3468 | 0.9726 (receipt) |
| q8hd16 (head + embedding F16) | 3693 | 0.9737 (receipt) |
| q8sh16 (shared experts F16) | 3465 | 0.9762 (receipt) |
| q8sa16 (shared + attention F16) | 3535 | 0.9791 (german) — equal to the F16 CUDA control (0.9789) |

All recipes keep box-stripped text equal to F16 on 4/4. The CPU leg of the "≥ 0.97 on CPU and CUDA" bar has
not been re-measured for the new recipes or the current runtime.

CPU leg (Kaggle CPU kernel `crispembed-uocr2-q8-cpu`, same source; [summary](../tests/results/unlimited-ocr2/q4k-sweep/kaggle-cpu-v3/summary.md)):

| recipe | MiB | CPU min | CUDA min | min of both |
|---|---|---|---|---|
| q8 | 3397 | 0.9743 | 0.9700 | 0.9700 (on the bar) |
| q8sh16 | 3465 | 0.9728 | 0.9762 | **0.9728** |
| q8sa16 | 3535 | 0.9729 | 0.9791 | 0.9729 |

All three pass "≥ 0.97 on CPU and CUDA"; box-stripped text equals F16 4/4 on both. Recommended:
`q8sh16` (+68 MiB over q8, same CPU/CUDA margin as q8sa16 at half the extra size). Publication needs an
owner decision.

## Round 4: Q4_K_MIX re-score on the current runtime (Kaggle T4 + CPU, 8 November 2026)

[CUDA](../tests/results/unlimited-ocr2/q4k-sweep/kaggle-cuda-v4/summary.md),
[CPU](../tests/results/unlimited-ocr2/q4k-sweep/kaggle-cpu-v4/summary.md); source `3bb0e47f`.

| recipe | MiB | CPU min (3 Nov) | CPU min (now) | CUDA min (3 Nov) | CUDA min (now) |
|---|---|---|---|---|---|
| q4kns (= published Q4_K_MIX) | 2189 | 0.9634 | 0.9320 (german) | 0.9540 | 0.9291 (german) |
| q4kns16 (shared experts F16) | 2256 | - | 0.9283 (german) | - | 0.9326 (german) |

The same recipe and F16 reference now score ~0.03 lower on both backends, worst on the German case, while
Q8_0 moved the other way (round 3). Box-stripped text still equals F16 4/4. Keeping the shared experts F16
does not help, so the loss sits in the 4-bit routed experts/attention. **Open:** attribute the runtime change
between the 3 November sweep and now (candidates: the F32-vision default flip and any decoder/MoE kernel
changes); bisect with the round-1 commit vs current on the German case before any new Q4 search.

## Round 4b: bisect of the Q4_K_MIX drop (Kaggle CPU, 9 November 2026)

Same kernel, recipe `q4kns` (= published Q4_K_MIX), four frozen cases, each arm teacher-forced against its own
native F16 run. Receipts: [old](../tests/results/unlimited-ocr2/q4k-sweep/bisect-old/summary.md),
[now](../tests/results/unlimited-ocr2/q4k-sweep/bisect-now/summary.md),
[now, VISION_F32=0](../tests/results/unlimited-ocr2/q4k-sweep/bisect-nowvf16/summary.md).

| arm | source | final cos min (case) | per case |
|---|---|---|---|
| old | `1148513b` (3 Nov sweep) | 0.9634 (receipt) | paragraphs 0.9693, table 0.9674, receipt 0.9634, german 0.9679 |
| now | current main | 0.9320 (german) | paragraphs 0.9482, table 0.9734, receipt 0.9648, german 0.9320 |
| now, `CRISPEMBED_UNLIMITED_OCR2_VISION_F32=0` | current main | **0.9634 (receipt)** | identical to old, all four cases |

Attributed: the drop is entirely the 3 November F32-vision default flip. Nothing else in the runtime changed the
Q4_K_MIX numbers. With F32 vision the F16 reference itself runs F32 x F32 vision products (the variant that is
more often exact against the original), while the Q4_K vision weights stay Q4-limited, so the Q4-vs-reference
gap widens, mostly on the German page. This is a reference change, not a Q4 regression: the published file is
byte-identical and decodes the same box-stripped text (4/4). The card and alias numbers are now stated for the
default runtime (0.9320 CPU / 0.9291 CUDA), with the F16-vision path's 0.9634 / 0.9540 as the historical figure.
A better 4-bit candidate would keep the SAM/CLIP block matrices above Q4 (the `sam`/`clip` round-1 arms showed
SAM is the most Q4-sensitive group).

## Round 5: current-runtime vision/high-precision candidates (19 December 2026)

Source `6759193f3`; portable CPU build (`GGML_NATIVE=OFF`, `CRISPEMBED_NATIVE=OFF`, 4 threads);
CPU kernel `crispembed-uocr2-q4k-v5-cpu` and CUDA T4 kernel
`crispembed-uocr2-q4k-v5-cuda` (CUDA arch 75). The CPU F16 reference reproduced the
original IDs 4/4 and the CUDA F16 control decoded 4/4; receipts are
[CUDA summary](../tests/results/unlimited-ocr2/q4k-sweep/kaggle-cuda-v5/summary.md) and
[CPU summary](../tests/results/unlimited-ocr2/q4k-sweep/kaggle-cpu-v5/summary.md). GGUF bytes were
not retained (`KEEP` empty); file sizes and per-tensor type censuses are in the receipts.

### Q4_K family (CUDA screen; CPU leg only for the CUDA-passing candidate)

| recipe | MiB | CUDA final cos min (case) | CPU final cos min (case) | Free IDs exact / text = F16 / max box delta | Result |
|---|---:|---|---|---|---|
| q4kns | 2,188.6 | 0.9291 (german) | - | - | below CUDA 0.94 |
| q4kns_sam16 | 2,264.6 | 0.9265 (german) | - | - | below CUDA 0.94 |
| q4kns_clip16 | 2,458.6 | 0.9282 (german) | - | - | below CUDA 0.94 |
| q4kns_vboth16 | 2,534.6 | 0.9254 (german) | - | 0/4 / 4/4 / 3 px | below CUDA 0.94 |
| q4kns_vall16 | 2,540.6 | 0.9467 (table) | **0.9223 (german)** | 0/4 / 4/4 / 2 px | CUDA passes, CPU fails 0.94 |
| q4kns_vallproj16 | 2,543.0 | 0.9266 (german) | - | - | below CUDA 0.94 |

No v5 Q4_K candidate clears 0.94 on both devices. `q4kns_vall16` (Q4_K shared8 plus all vision
`v.*=f16`, `c.*=f16`, 2,667,322,560 quantizer bytes) clears CUDA at 0.9467 but is 0.9223 on
portable CPU (wall 119 s CUDA / 1,426 s CPU; free text equal with boxes stripped 4/4, box deltas
≤2 px, no exact IDs). It is recorded as a negative candidate, not a policy.

### Q8_0 family

| recipe | MiB | CUDA final cos min (case) | CPU final cos min (case) | Free IDs exact / text = F16 / max box delta | Result |
|---|---:|---|---|---|---|
| q8_vboth16 | 3,743.4 | 0.9723 (receipt) | 0.9708 (paragraphs) | not measured (forced only) | clears both bars narrowly; no free-run transcript |
| q8sh16_vboth16 | 3,811.0 | 0.9723 (receipt) | - | 0/4 / 4/4 / 3 px | CUDA clears; CPU not run |
| **q8sh16_vall16** | **3,817.1** | **0.9766 (receipt)** | **0.9853 (table)** | **1/4 / 4/4 / 3 px** | **selected** |

`q8sh16_vall16` (base `q8_0`, shared experts F16, all vision/projector `v.*=f16`, `c.*=f16`;
4,002,527,360 bytes, census Q8_0 146 / F16 593) clears the 0.97 bar on both devices with the
widest CPU margin. Free-running decoding is exact on `paragraphs`; `table` first differs at
token 7, `receipt` at 131 and `german` at 4, all resulting in box-coordinate differences only
(body text equals F16 on 4/4, boxes ≤3 px, every case reaches EOS). Wall: 125 s CUDA / 1,449 s
CPU forced+free. It is added as the opt-in named policy
`CRISPEMBED_QUANTIZE_UNLIMITED_OCR2_POLICY=unlimited_ocr2_q8_shared16_vision16_v1` (base `q8_0`,
rules equal the measured recipe; test `tests/test_unlimited_ocr2_quant_policy.py`); the quantizer
refuses other models/base types and stamps `unlimited_ocr.quantization.policy`. `q8_vboth16`
also clears both numerical bars but is smaller only by 74 MiB and lacks free-run evidence or a
CPU margin (0.9708 vs 0.97), so it remains a candidate rather than a named policy. No published
artifact, alias, default, recipe or app pin changes; the published Q8_0 was not re-scored.

## Q8 policy real/held-out validation — 19 December 2026

Source `69c2014f3`; portable hosted CPU kernel and a hosted physical Tesla T4 Vulkan run
(driver 580.82.07, NVIDIA EGL ICD) rebuilt the named policy
`unlimited_ocr2_q8_shared16_vision16_v1` from the published F16 GGUF (SHA-256 verified)
and quantized it with `CRISPEMBED_QUANTIZE_UNLIMITED_OCR2_POLICY`. Output: 4,002,527,456 B,
SHA-256 `2394cdbc3b833e5b848931d21e388275ca49a7e74c9f53e51e2b276ce2021f32`, 146 Q8_0 / 593
F16 tensors, no Q4_0, protected tensors byte-exact. It is 96 B larger than the v5
explicit-rule recipe (4,002,527,360 B) because the policy adds the GGUF metadata key/value
(`unlimited_ocr.quantization.policy`, two 48-byte aligned strings); the tensor type census
matches v5. The raw reports retain `bytes_match_v5:false`, `type_counts_match_v5:true`.
Full receipts and per-run logs: [summary](../tests/results/unlimited-ocr2/q8-policy-real-heldout-20261219/summary.md),
[CPU report](../tests/results/unlimited-ocr2/q8-policy-real-heldout-20261219/cpu-report.json),
[Vulkan report](../tests/results/unlimited-ocr2/q8-policy-real-heldout-20261219/vulkan-report.json).

Pages: five pinned real scans from `docs/ocr-real-scans-v2.json` (prose, Fraktur, table,
degraded Fraktur, CORD receipt; all SHA-256 verified, original F32 reference from
`tests/results/ocr-real-scans/ref-uocr2.json`) plus three held-out frozen trial renders
(`two-column`, `a4-dense`, `scan-sim`, not in the four tuning cases; scored against F16
and ground truth). Current default runtime (F32 vision, fast decoder, tiled pages), both
models on the same host/device per arm; all runs reached EOS before cap.

| Device | Q8 vs F16 IDs exact | Normalized / box-stripped text = F16 | Max box Δ | Real / held-out mean CER, WER | Q8 vs F16 real-wall sum | Peak RSS Q8 / F16 |
|---|---:|---|---:|---|---|---|
| Hosted CPU (Xeon 2.20 GHz x4, 31.4 GiB) | 3/8 | 8/8 / 8/8 | 1 px | 0.0353, 0.0591 / 0.0083, 0.0119 | 1,000.6 / 1,120.7 s | 7,691.5 / 12,822.2 MiB |
| Hosted Vulkan (Tesla T4, driver 580.82.07, EGL) | 7/8 | 8/8 / 8/8 | 1 px | 0.0353, 0.0591 / 0.0083, 0.0119 | 196.1 / 273.2 s | 4,131.4 / 4,427.0 MiB |

On CPU, Q8 differs from F16 at box-coordinate tokens on five of eight pages
(`en-prose@10`, `en-table@120`, `de-degraded@102`, `receipt@163`, `a4-dense@4`), all 1 px;
on Vulkan only `en-table@120` differs (1 px). Against the original Python real-page
reference, CPU F16 was ID-exact/raw-text-exact 5/5 while Q8 was 1/5 (`de-fraktur-grimm-319`)
with normalized text equal 5/5; Vulkan F16 and Q8 were both ID-exact 3/5 with normalized text
5/5. Every difference is box markup, not body text, and CER/WER/F16 equality holds. This
validates free-decoding behavior on the added real/held-out set and puts the Q8 policy on an
additional physical Vulkan device path; it does not establish token-exactness, Metal parity,
or a publication decision. The Q4_K negative is unchanged: no v5 recipe cleared 0.94 on both
CPU and CUDA, the published Q4_K_MIX is 0.9320 CPU / 0.9291 CUDA on the current default
runtime (below the bar), and no Q4 policy or published file changed.



## Publication status (19 December 2026)

Decision: keep `unlimited_ocr2_q8_shared16_vision16_v1` as an unpublished,
opt-in policy; no Hub upload, alias, default, recipe or app-pin change. The
published `unlimited-ocr2-q4_k-mix-experimental` file remains unchanged and
keeps its documented current-runtime caveat (0.9320 CPU / 0.9291 CUDA under
default F32 vision, below the 0.94 bar). Do not republish it or publish a Q8
policy without owner authorization and a fresh qualification that clears the
applicable bar.
