# OCR CPU audit, 22 December 2026

Heron file and RGB inputs now return coordinates in original page pixels.
Earlier builds scaled them twice on non-640 images, which could misplace
table and formula crops. The [47-page study](../tests/results/ocr-portfolio/dbnet/20261222/layout/README.md)
separates the original measurements from the post hoc correction.
The [upstream comparison](../tests/results/ocr-portfolio/dbnet/20261222/heron-reference/README.md)
found 376 matching regions on 18 pages after the correction, up from one.
Two further runtime fixes preserve unmasked decoder features and match
the upstream inverse sigmoid for saturated boxes. On identical pixels
with the same best-class rule, the [decoder replay](../tests/results/ocr-portfolio/dbnet/20261222/heron-reference/README.md#decoder-repair-on-all-18-pages)
improved from 367 to 435 matches out of 435, with median IoU 0.999981.
The original processor can emit multiple labels per query. Its standard
PIL path matched 409 of 541 regions. Downstream OCR still needs evaluation.

The [29-page DBNet CLI comparison](../tests/results/ocr-portfolio/dbnet/20261222/FOLLOWUP.md)
found fewer edits on 17 pages, ties on ten and more edits on two with
`CRISPEMBED_OCR_DET_SCORE_UNDILATED=1`. Leave it unset for normal use. It can add fragments and
cost recognition time. The [Qwen3-VL 2B comparison](../tests/results/ocr-portfolio/qwen3vl/20261222/HANDOFF.md)
favors Q8_0 in simulation and on the [native CPU replay](#qwen3-vl-2b).
Both files missed their precision thresholds. The `qwen3vl-2b` CLI alias still selects Q4_K.

For full pages, start with PaddleOCR-VL 1.8 F16, MiniCPM-OCR Q8 or F16,
MinerU2.5-Pro F16 and GLM-OCR Q8. They averaged 0.82%, 1.29%, 1.32%,
1.72% and 1.85% character error respectively on the [first six-page
panel](../tests/results/vlm-runtime-panel-20261220.json). Only Paddle 1.8
kept all six pages below 3%. These small development sets cannot estimate
production error rates. They do show why the input type and precision matter.

Use the [coverage table](../tests/results/ocr-portfolio/coverage.csv) to
look up an alias, file, transcript test, stage run and page score. Blank
cells mean no matched measurement for that file in the indexed series.
Several aliases select the same weights. The table stores CER as a
fraction. The tables below show percentages. The [opt-in results](../tests/results/ocr-portfolio/profiles.json)
include non-alias weights and per-page scores. Only complete panels
receive a mean. See the [runtime switches](#internvl25-2b-q8) before
comparing the two InternVL files.

### Experimental Arabic transcription

[Nuqta 0.8B and 4B](../tests/results/ocr-portfolio/nuqta/experimental-downloads.md)
have four pinned CPU downloads for explicit, bounded OCR. All four read
the printed Arabic reference correctly. The [two-column form](../tests/results/ocr-portfolio/nuqta/4b/delivery-page/README.md)
shows why exact token agreement alone cannot establish page quality.
The original model flattened the eight lines, and the F16 native replay
matched those decisions. Check layout and numbers against the input.

### Current defaults and historical results

The 96-alias inventory and default scores below record the audit baseline.
The current CLI selects Q8 for `internvl2-2b`. Use `internvl2-2b-q4k-legacy`
for the original file. [`internvl2-2b-q4k`](https://huggingface.co/cstr/internvl2.5-2b-crispembed-GGUF/blob/cb71d28e4f57b22468506ff99e11b5193b17891e/precision-variants.json)
restores 98 vision matrices from F16 and retains the Q4_K decoder.
The 2B model now uses its own chat template, Pillow
resize and greedy decoding, with exact GELU on CPU F16. Granite defaults to
the image grid on compatible files. Paddle interpolates positions and
Unlimited OCR 2 Q8-sh16 on CPU uses fast decoding. The engine gate and
coordinate output remain unchanged. See [runtime controls](environment-variables.md)
for individual rollback settings. The following tables retain the original
measurements to make regressions reproducible.

### Registry check on 22 December

The [Hub metadata audit](../tests/results/ocr-portfolio/registry-pins.json)
at `1cc35a57a` matched all 99 hosted aliases in the OCR inventory to
their pinned SHA-256 values across 97 distinct files. The local entries
are `easyocr-english-g2`, `easyocr-latin-g2` and `mixtex-zhen`.
OvisOCR3 uses a reconstructed checkpoint outside this registry.
See the [CLI receipts](../tests/results/ocr-portfolio/registry-defaults.json)
for a smaller set tested with real downloads and offline inference.

### Published precision variants

| CLI alias | Size (MiB) | CPU evidence |
|---|---:|---|
| `granite-vision` | 3474 | Q8 decoder, F16 vision and projector. 72/72 and exact short output. [8.05% mean page CER](#published-granite-q8-page-replay) |
| `granite-vision-q4k` | 2699 | Mixed decoder, F16 vision and projector. 71/72 and exact short output. Experimental |
| `internvl2-2b-q4k` | 1713 | F16 vision with the original Q4_K decoder. Experimental, 11.36% mean CER |

The [Granite](../tests/results/ocr-portfolio/granite-published.json) and
[InternVL](../tests/results/ocr-portfolio/internvl-published.json) receipts
record the source, conversion commit, SHA-256, tensor inventory and public
readback. Use `granite-vision-f16` for the source or `granite-vision-q8-legacy`
and `granite-vision-q4k-legacy` for the earlier files. Each uses a distinct
cache filename. The short Granite test does not measure page accuracy.

The [hosted CPU CLI test](../tests/results/ocr-portfolio/registry-defaults.json)
downloaded InternVL2.5 2B Q8 and F16, PaddleOCR-VL 0.9B Q8 and Unlimited
OCR 2 Q8-sh16 into separate empty caches. All four hashes matched. The
offline repeats returned identical stdout, including all fox text and
digits. Unlimited retained the expected coordinate markup. The Paddle
URLs now use fixed revisions with the same hashes.

The follow-up [Granite](../tests/results/ocr-portfolio/registry-granite.json)
and [InternVL](../tests/results/ocr-portfolio/registry-internvl.json) runs
verified all three new downloads and reproduced each output offline.
Both Granite files used the grid and returned the same document markup.
Their visible text matched after removing the wrapper and collapsing
whitespace. InternVL Q4_K used the 2.5 chat template and matched the raw
sentence. All five digits and punctuation matched in every case.

## Additional six-page CPU results

The [supplement](../tests/results/ocr-portfolio/pages.json) uses the same
six images as the first panel. Each run used the default CLI prompt, four
CPU threads, a requested 1,024-token limit and 1,000 seconds per page.
Scores are character error rates after stripping HTML tags, decoding
entities, normalizing Unicode to NFC and folding whitespace. Case,
punctuation and coordinate strings count. Forms and tables therefore
measure transcription and reading order together. They need additional
layout-aware scoring. The mean gives each page equal weight.

| Model | German | English | Antiqua | Degraded | Form | Table | Mean CER % |
|---|---:|---:|---:|---:|---:|---:|---:|
| olmOCR-2 7B Q4_K | 0.49 | 0.00 | 2.02 | 2.89 | 20.16 | 42.67 | 11.37 |
| DeepSeek-OCR2 Q4_K stacked | 0.25 | 0.25 | 0.53 | 10.10 | 43.89 | 30.63 | 14.28 |
| Unlimited OCR v1 Q4_K stacked | 9.12 | 5.82 | 4.82 | 57.32 | 9.83 | 24.51 | 18.57 |
| SmolDocling Q8_0 | 1.11 | 0.00 | 2.19 | 84.12 | 46.05 | 24.29 | 26.29 |
| H2OVL 800M Q8_0 | 16.03 | 3.71 | 14.65 | 14.43 | 95.55 | 46.83 | 31.87 |
| PaddleOCR-VL 1.6 F16 | 12.45 | 4.33 | 35.44 | 80.00 | 63.50 | 63.46 | 43.20 |
| InternVL2.5 2B Q8_0 | 7.64 | 44.31 | 96.23 | 25.98 | 96.65 | 80.74 | 58.59 |
| Granite Vision 3.3 2B Q8_0 | 73.24 | 592.08 | 90.70 | 93.20 | 97.06 | 66.52 | 168.80 |

Unlimited OCR 2 Q8_0-sh16 timed out on all six pages with the original
decoder. The fast decoder is scored separately below.
The [worker index](../tests/results/ocr-portfolio/page-status.json) alone
cannot establish completion of individual pages. Granite generated 5,437
normalized characters against 808 on English prose. Insertions can push
CER above 100%. The original panel retained lengths and scores only.

### Unlimited OCR 2 fast decoder

For plain text from Q8_0-sh16, set `CRISPEMBED_UNLIMITED_OCR2=1`,
`CRISPEMBED_UNLIMITED_OCR2_FAST=1` and
`CRISPEMBED_UNLIMITED_OCR2_OUTPUT=clean`. Preserve raw output when
coordinates matter.

On [English prose](../tests/results/ocr-portfolio/dash.json), cold CLI
time for the first 16 tokens fell from 731.41 to 84.86 seconds. The
reference decoder took 645.26 seconds. The fast path reported 12.64
seconds for prefill and 14.60 for generation. All 16 IDs agreed.
Full fast runs emitted identical 185-ID sequences in raw and clean
mode. Removing coordinates reduced measured text CER from 5.57% to 0%.
Only the prefix was compared against the reference decoder.

The [German pages](../tests/results/ocr-portfolio/dashprint.json)
scored 0% on prose, 0.61% on Antiqua and 5.15% on degraded print.
The [form and table](../tests/results/ocr-portfolio/dashlayout.json)
scored 4.87% and 8.97%. All six clean runs finished in 127–285 seconds
per page, averaging 3.27% CER. This measures text only. Evaluate box
coordinates and cell assignments independently.

### PaddleOCR-VL position interpolation

The [50-character test](../tests/results/ocr-portfolio/paddle.json)
isolates the effect of `CRISPEMBED_PADDLEOCR_VL_INTERP_POS=1`.
It interpolates the learned 2D grid instead of indexing the packing table.
With that switch alone, errors fell from 6 and 25 to zero for 0.9 Q8 and
Q4_K, and from 12 and 11 to zero for 1.6 Q8 and Q4_K. Version 1.8 F16
already read this input exactly. This is a runtime difference on identical
weights. The combined four-switch control also read the line exactly.

On the same six pages, the switch reduced CER in **29 of 30** paired
comparisons. The only regression was the 1.6 Q4_K table, from 23.85% to
24.29%. English prose was exact in all five interpolated runs. Forms
and tables still accounted for the largest errors.

| Published file | Default mean CER | Interpolated mean CER |
|---|---:|---:|
| 0.9B Q8_0 | 112.36% | 6.50% |
| 0.9B Q4_K | 153.44% | 8.61% |
| 1.6 F16 | 43.20% | 9.60% |
| 1.6 Q8_0 | 38.05% | 9.24% |
| 1.6 Q4_K | 41.09% | 11.74% |

Compare [default quants](../tests/results/ocr-portfolio/legacy.json),
[default F16](../tests/results/ocr-portfolio/pages.json) and
[interpolated positions](../tests/results/ocr-portfolio/upstream.json).
The latter is a native CPU run with one switch, not a Python baseline.
The [port notes](paddleocr-vl.md) describe separate changes to processor,
template and arithmetic in newer files.

The [additional text controls](../tests/results/ocr-portfolio/holdout.json)
used separate Japanese and German lines, a receipt and a small form.
All 16 paired CERs improved, bringing the two panels to 45 improvements
in 46 pairs. Each interpolated run read both lines exactly. The receipt
has 83 digits and the form has three. Digit edits compare only the ordered
decimal digits, including insertions.

| File | Receipt CER, default → interpolated | Receipt digit edits | Form CER, default → interpolated | Form digit edits |
|---|---:|---:|---:|---:|
| 0.9B Q8 | 57.99% → 5.65% | 49 → 7 | 89.07% → 81.38% | 3 → 5 |
| 0.9B Q4_K | 86.98% → 3.69% | 75 → 6 | 89.07% → 59.92% | 3 → 2 |
| 1.6 Q8 | 42.26% → 10.57% | 37 → 12 | 99.60% → 60.73% | 3 → 4 |
| 1.6 Q4_K | 90.17% → 11.55% | 116 → 16 | 99.60% → 42.91% | 2 → 13 |

Do not treat the reduction in aggregate CER as evidence for field
extraction. Three of the four form runs introduced more digit errors.

## Reading the evidence

- **Transcript** measures output on a particular image. The regression
  driver folds case, punctuation and whitespace. The page panel preserves
  case and punctuation. A process exit of zero can mean only that text was
  produced. For formulae even one changed character can change the answer.
- **Stage** means one named comparison emitted by a native harness.
  The [scorecards](../tests/results/ocr-portfolio/) keep the worst observed
  cosine per label, the reported verdict and available absolute errors.
  A harness can return zero after printing failures. Empty stage lists
  establish no parity. Labels vary in coverage, shape and reduction.
  The [precision policy](precision-acceptance.md) uses final per-position
  logits on matched inputs. An intermediate cosine or one next-token
  vector cannot qualify a quantization.
- **Source** distinguishes fresh upstream execution from mirrors and
  archived dumps. Different processors, prompt IDs, input pixels, network
  sizes or decoder positions invalidate attribution to weight precision.
  The hosted tests used CPU workers, including software Vulkan for a
  fallback check. Physical GPU correctness and speed remain separate checks.

The [alias inventory](../tests/results/ocr-portfolio/registry.json) records
96 CLI aliases. 93 primary files were listed at their pinned revisions.
EasyOCR English and Latin G2 and MixTex have local conversion entries.
MixTex also has a separately distributed regression weight. These counts
include duplicate files and precision choices. They are not success rates.

The [fixture repository at the audited revision](https://huggingface.co/datasets/cstr/crispembed-regression-fixtures/tree/3528982465132c835ea0fc7c0b8b4b90ea99ecae)
has two H2OVL references, two LFM2-VL page references, three OvisOCR2
archives and the prepared quality set. OvisOCR3 has separate CI evidence.
For TrOCR, Qari, Granite, GOT, GLM, PP-OCRv6, FireRed, Qwen3-VL and
H2OVL-2B the [precision probes](../tools/kaggle/ocr-portfolio-cpu/portfolio.py)
pin files in model repositories. A matching filename does not establish
provenance. DeepSeek-OCR2 and Unlimited also list candidate references.
A capture script alone does not count as a saved dump.

The [reference index](../tests/results/ocr-portfolio/reference-index.json)
records SHA-256, byte length, GGUF tensor count and CI run for 15 saved
references across nine runs. It includes both SmolDocling processor
versions, all six PP-OCRv6 files, Flova, SMT, GLM, Qwen3-VL, FireRed,
Granite and TrOCR. It distinguishes archived job artifacts from releases
in the fixture dataset. A dump can include inputs and bookkeeping
tensors, so its tensor count can exceed the number of stage comparisons.

### Replay sequence

1. [35 original cases](../tests/results/ocr-portfolio/portfolio.json) and
   [37 storage and stage probes](../tests/results/ocr-portfolio/precision.json)
   established the baseline. Three manifest references were unavailable
   at preflight, for InternVL2-1B, Qwen2.5-VL-3B and PaddleOCR-VL 0.9.
   Earlier independent replays are linked in [PLAN](../PLAN.md).
2. The [first retry](../tests/results/ocr-portfolio/recheck.json) exposed
   a CLI region header in the transcript. Its private license mapping also
   failed to render. Those loader rejections are setup results. The
   [scoped retry](../tests/results/ocr-portfolio/consent.json) ran all nine
   requested cases. The driver now reads JSON for detected regions and
   extracts visible text only for declared document formats.
3. Tests below distinguish old measurements from new references.
   See the [replay guide](../tools/kaggle/ocr-portfolio-cpu/README.md).
   The initial sweep left the public defaults intact. See the current defaults above.

## Which results changed with fresh references?

### PP-OCRv6

The [fresh replay](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50773536837)
uses the pinned PaddleX detector and a PyTorch recognizer mirror with
official safetensors. [Stage data](../tests/results/ocr-portfolio/ppocrv6.json)
cover the detector in F16 and recognizer in F32, F16 and Q8-head.
The diagnostic whole-image recognizer input deliberately compresses two
lines. Use the detected crops to judge actual reading.

| Size | Old detector probability cosine | Fresh detector cosine and checks | Fresh recognizer logits F32 / F16 / Q8-head | Checks per variant |
|---|---:|---|---|---:|
| Tiny | 0.236 | 0.999946 · 20/20 | 0.999998 / 0.999988 / 0.999998 | 15/15 |
| Small | 0.242 | 0.999883 · 20/20 | 0.999932 / 0.999893 / 0.999945 | 3/3 |
| Medium | 0.250 | 0.999980 · 44/44 | 0.999971 / 0.999950 / 0.999822 | 3/3 |

Old recognizer F32 logits were also poor (0.669, 0.156 and 0.070).
Rebake with image hashes, crop metadata, source revisions and expected
tap lists before replacing those archives. Keep the receipt and detector
scoring controls in PLAN. Two correct boxes on the fox image cannot
establish small-print recall on receipts.

### Qwen3-VL 2B

The old archive placed DeepStack additions one block early and could
label a two-block projection as final logits. The new [original Transformers
4.57.6 replay](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50772877055)
captures the full prefill with a 12 by 50 patch grid and 164 input IDs.
The native harness consumes the reference inputs. This isolates the graph
from the CLI prompt. [58 distinct taps and completions](../tests/results/ocr-portfolio/qwen3vl.json)
show a real precision problem even after correcting the reference.

| Weights | Strict checks passed | First miss | Vision 22 | Merger | Final token logits | Generated IDs including EOS |
|---|---:|---|---:|---:|---:|---|
| F16 | 52/58 | Vision 17 | 0.988813 | 0.999888 | 1.000000 | 17/17 exact |
| Q8 | 3/58 | Vision 3 | 0.398091 | 0.940831 | 0.998640 | 17/17 exact |
| Q4_K | 3/58 | Vision 3 | 0.398091 | 0.940831 | 0.818595 | 10 extra preamble tokens before the 17 |

Both quantized files store vision position and block matrices in Q8.
The [15-arm replay](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50777316035)
restored the original F16 matrices by group. Restoring only the position
table added 6.93 MB to Q4 and recovered the exact 17 tokens. Its last
logits cosine was still only 0.832618. Restoring the entire vision tower
recovered merger cosine 0.999888 but the preamble returned. This
non-monotonic behavior makes a one-image fix unsafe to generalize.
[Both controls and their tensor lists](../tests/results/ocr-portfolio/qwen3vl-mixed.json)
are available for testing on harder pages.

The [eight-page native CPU replay](../tests/results/ocr-portfolio/qwen3vl/20261222/native.json)
used the matched prompt and pixel budget with repetition guards disabled.
Each file had 1,977 reference positions. Exact means the entire generated
ID sequence matched the Python reference.

| Published file | Exact pages | Reached EOS | Changed top tokens | Lowest logit cosine | Pages above threshold |
|---|---:|---:|---:|---:|---:|
| Q8_0 | 4/8 | 8/8 | 5 | 0.938034 | 7/8 |
| Q4_K | 0/8 | 7/8 | 38 | 0.584182 | 0/8 |

Both minima came from `simple_form.png`, where Q4_K repeated text until
the token limit. [Default decoding on the same pixels](../tests/results/ocr-portfolio/qwen3vl/20261222/NATIVE.md#decoding-defaults)
raised Q8_0 character error on all three pages tested. A receipt amount
changed from `48.04` to `36.04`. Each first divergence coincided with the
trigram ban. The token cap and repetition guard also changed.

The [42 follow-up controls](../tests/results/ocr-portfolio/qwen3vl/20261222/defaults/HANDOFF.md)
recovered all nine skipped cases. Changing only the trigram ban restored
all ten receipt amounts and all 203 upstream Q8_0 IDs. Only the small
form was tested with the pixel limit unset.

**Keep the default trigram ban of 3.** A [paired Q8_0 trial](../tests/results/ocr-portfolio/qwen3vl/20261222/trigram/HANDOFF.md)
completed 15 of 16 planned pages with equal KV capacity and pixel grids.
Disabling the ban reduced mean character error after removing leader dots
from 25.17% to 20.23% on 12 fully labelled pages. Five of seven valid
holdouts improved, but three inputs lost numbers or amounts and a French
table hit the loop guard instead of EOS. The last scan exceeded the time
budget. For repetitive Q8_0 receipts, compare
`CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM=0` with the default and verify every
amount. Leave repetition protection enabled on Q4_K.

Nine comparisons with equal KV capacity reproduced identical logits.
Changing capacity altered decode logits in six of six comparisons.
On the form, matching the original pixels raised the Q8_0 minimum to
0.9661, still below 0.97. Q4_K reached only 0.5947 with those pixels.

### Software Vulkan fallback

On a CPU worker, [unguarded Qwen3-VL 2B Q4_K](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50834198779)
returned a single character on the table through Mesa llvmpipe.
With `CRISPEMBED_QWEN2VL_SKIP_SOFTWARE_VULKAN=1`, the
[fallback rerun](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50844897418)
selected CPU and matched all 136 output bytes from forced CPU
with F16 KV and a 64-token cap. This tests device selection only.
Physical Vulkan and CUDA need separate replays.

The same job passed the Granite grid and OCR pool tests and 133
orchestrator checks. Model-directory checks were skipped. Missing model
paths and a refused TrOCR Q4_K filename each produced a distinct error,
nonzero exit and empty stdout.

### FireRed-OCR

**22 December.** Fresh conversions with BPE data and the FireRed-specific
greedy default reproduced the upstream IDs on five synthetic cases for
F16 and Q8_0. Q4_K matched four and added a line break to the sentence.
The [33 CLI controls](../tests/results/ocr-portfolio/firered/20261222/README.md)
include a 580-token page, explicit rollback and a sibling Qwen3-VL model.
The [secondary stop check](../tests/results/ocr-portfolio/firered/20261222/smoke/eos.json) also passed.

The [per-position CPU replay](../tests/results/ocr-portfolio/firered/20261222/position/report.json)
used base `cb5f1d3b7` with the worker files from `39b3a5489`. Each file
had 752 positions on the same five synthetic cases. The converter restored
BPE data. All 625 tensor shapes matched the pinned upstream inventory.

| File | Lowest merger cosine | Lowest logits cosine | Changed choices |
|---|---:|---:|---:|
| F16 | 0.999718 | 0.999852 | 0 |
| Q8_0 | 0.994444 | 0.995014 | 0 |
| Q4_K | 0.994444 | 0.776086 | 1 |

The worst logit errors were 0.5046, 1.5025 and 12.6989 respectively.
None clears the strict 0.002 absolute diagnostic. All three lowest
cosines came from the long holdout. Q4_K missed 0.94 on every case.
Only 196 tensor types differ between Q8_0 and Q4_K, the four attention
and three feed-forward projections in each of 28 decoder blocks.
A [second CPU run](../tests/results/ocr-portfolio/firered/20261222/README.md#decoder-projection-trial)
matched the decode capacity for every file. Protecting all 84 feed-forward
projections in Q8 recovered the exact IDs on all five inputs. Its minimum
of 0.933788 still missed the 0.94 gate. Protecting only attention reached
0.814136 and changed a sentence token. Neither trial file was released.
Real page accuracy remains open.

The `firered-ocr` alias now selects the [verified Q8_0 conversion](https://huggingface.co/cstr/firered-ocr-crispembed-GGUF/tree/fa262802ee549d598838a76f3f029906977b0404).
Use `firered-ocr-f16` for the [verified F16 conversion](https://huggingface.co/cstr/firered-ocr-crispembed-GGUF/tree/21921fd09819a1c0d1f71b2d9e185d4efeed4799).
Both use new cache filenames to avoid reusing the old tokenizerless weights.
The legacy `firered-ocr-q4k` still prints token IDs. Avoid it for OCR.
Both corrected aliases passed [91 clean-cache CLI checks](../tests/results/ocr-portfolio/firered/20261222/registry/README.md)
on Linux CPU. The CLI rejected corrupted transfers and reproduced the upstream
digits, table and sentence offline without invoking a downloader.

The published fixture used to exit successfully with no comparisons.
The [first full replay](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50776775831)
used [the authors' Markdown prompt](https://github.com/FireRedTeam/FireRed-OCR/blob/9a368c297c8e54ab3c4c66f403a5d3b4e792552c/conv_for_infer.py).
Python emitted 17 IDs through EOS. All native variants aborted at a
matrix multiplication. The loader swapped both names of the same FFN
tensor, undoing its shape correction. It also read a 32 by 32 position
grid instead of 48 by 48. The [fixed run](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50779291675)
used the same 455 input IDs and 600 patches.

| Published file | Strict checks passed | Merger | Last logits | Generated IDs |
|---|---:|---:|---:|---|
| F16 | 38/58 | 0.999784 | 1.000000 | 17 exact |
| Q8 | 4/58 | 0.932708 | 0.999058 | 17 exact |
| Q4_K | 3/58 | 0.932708 | 0.915585 | 18 including EOS, sequence differs |

Compare [before](../tests/results/ocr-portfolio/firered.json) and
[after](../tests/results/ocr-portfolio/firered-fixed.json). The harness
receives processor patches and token IDs directly. The three published
GGUFs at `6b24bd0a` omit BPE data and the normal CLI can fall back to
comma-separated IDs. The converter now uses the canonical Qwen3-VL
layout and requires vocabulary and merges.

The [actual CLI control](../tests/results/ocr-portfolio/ovis.json)
confirmed that both published quantized aliases returned comma-separated
IDs. The [fresh conversion](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50780365718)
loaded 151,669 tokens and 151,387 merges. With the upstream instruction
passed via `--ocr-prompt`, the CLI read the complete sentence and digits.
The [fresh F16 diff](../tests/results/ocr-portfolio/firered-fresh.json)
matched all 17 completion IDs. It passed 39/58 intermediate checks.
Use the versioned conversion for text. The original filenames still resolve to the older files.

### GLM-OCR

The [upstream Transformers 5.4.0 replay](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50776972841)
separates a synthetic gradient vision input and a five-token text input.
After restoring merge-block order in Python and comparing raster-order
taps, F16 passed [45/45 checks](../tests/results/ocr-portfolio/glm.json).
Decoder layer 1 went from 0.913781 on the old dump to 1.000000.
Q8 passed 32/45 and Q4 passed 16/45, both first missing vision layer 14.
Five-position minimum logits cosine was 1.000000, 0.998994 and 0.928808
respectively. Keep Q4 under review. Still needed is a matched multimodal
page prefill.

### SmolDocling

[Baseline](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50768078261),
[pixel injection](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50770538241)
and [position control](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50772226826)
used the same fox image and [model prompt](https://huggingface.co/docling-project/SmolDocling-256M-preview).
All 347 prompt IDs matched. With five tiles, F16 had minimum vision
cosine 0.508617, connector 0.896494 and logits 0.981005. Matching the
Pillow resize exactly reduced maximum pixel error from 0.199083 to zero.
F32 still had 0.509775 vision cosine.

The [4.55.4 implementation](https://github.com/huggingface/transformers/blob/v4.55.4/src/transformers/models/idefics3/modeling_idefics3.py)
moves positive patch coordinates below their bucket boundaries. Reproducing
that convention on the 32 by 32 grid with both
`CRISPEMBED_SMOLDOCLING_PILLOW=1` and `CRISPEMBED_SMOLDOCLING_HF455_POS=1`
matched F16 and F32 generated IDs and all three minima rounded to 1.000000.
[Q8 and Q4](../tests/results/ocr-portfolio/smoldocling.json) still differed
at zero-based token 6 and 7 respectively. A visible-text match can conceal
incorrect boxes. Both settings remain opt-in.

The [4.51.3 control](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50774799960)
reverses the finding. Default F16 already generated the exact sequence.
With Pillow alone all three minima reached 1.000000. Adding the 4.55.4
indexing switch reduced vision cosine to 0.509773 and changed token 7.
[Version-specific results](../tests/results/ocr-portfolio/smoldocling-451.json)
support keeping the current indexing default.

## Line recognition and forms

The [additional language checks](../tests/results/ocr-portfolio/tesseract/languages/README.md)
cover four synthetic lines each in Polish, Hebrew and Persian. The Polish F16
and F32 packages are available by name. Opt-in ordering recovered 2/4 Hebrew and
4/4 Persian lines at each precision. Neither reader got any of its
seven [new synthetic lines](../tests/results/ocr-portfolio/tesseract/languages/README.md#native-confidence-and-unseen-lines)
exactly right. Character scores stayed aligned. Both models remain
unpublished. These lines are separate from the panel below.

On [14 different strings at three sizes](../tests/results/ocr-portfolio/tesseract/languages/README.md#independent-text-size-check),
reducing the side margins from 16 to 4 pixels improved exact readings
from 6/42 to 24/42 at both precisions. All 18 renderings with punctuation
or Latin letters still failed. Official Tesseract read 34/42 exactly.
The subsequent [numeric separator replay](../tests/results/ocr-portfolio/tesseract/languages/README.md#numeric-separator-replay)
raised 24/42 to 29/42 on those same narrow crops. The opt-in decoder
preserves a single dot, colon or slash inside one number. One price
still read `172.50` instead of `12.50`. Production cropping and
automatic routing are unchanged.

The opt-in decoder now reorders [digit-free Hebrew prose](../tests/results/ocr-portfolio/tesseract/languages/README.md#historical-hebrew-scans)
with sentence punctuation and repeated internal spaces. On 49 lines
from a second book, the first rule recovered 29 lines exactly. Extending
the punctuation list after review recovered 30, compared with 38 for
official Tesseract. Two lines left in visual order accounted for 102 of
120 character errors. F16 and F32 agreed on all 65 real scans.

The [12-language comparison](../tests/results/ocr-portfolio/lines.json)
used one rendered line per language and a fresh conversion from
[tessdata_best](https://github.com/tesseract-ocr/tessdata_best/tree/e12c65a915945e4c28e237a9b52bc4a8f39a0cec).
Tesseract CLI is the independent transcript control. The intermediate
reference is the project's NumPy reimplementation. Across fresh conversions
all 108 reported stages passed. Character errors remained.

| Language | Edits on fresh / published F32 / F16 / Q8 / Q4 | Interpretation |
|---|---|---|
| English, French, Italian, Dutch, Portuguese, simplified Chinese | 0 / 0 / 0 / 0 / 0 | This short line was exact in all five arms |
| German | 1 / 0 / 0 / 0 / 1 | Extra punctuation on fresh conversion |
| Russian, Spanish, Korean | 1 / 0 / 0 / 1 / 1 | Inspect start-of-line punctuation and beam decoding |
| Arabic | 10 / 10 / 10 / 10 / 10 | Native emitted visual order. Tesseract CLI emitted logical order |
| Japanese | 0 / 21 / 21 / 0 / 0 | Three literal `<class>` markers replaced one character on F32 and F16 |

Only Chinese had the same F32 network description as the fresh source.
For German even the Q8 model uses a different final layer and input height.
Comparing those dumps across architectures cannot diagnose quantization.

Using [tessdata_fast](https://github.com/tesseract-ocr/tessdata_fast/tree/87416418657359cb625c412a48b6e1d6d41c29bd)
instead reproduced **all 108 stages for both published F32 and F16**
on these lines. [Fast source controls](../tests/results/ocr-portfolio/fast.json)
also reproduced the Japanese error. The initial NumPy text decoder
only mapped single output classes, so its CJK transcript mismatches are
separate from its numerical checks. The corrected dumper composes
complete unichar codes and keeps unknown classes visible.
On the [six new bakes](../tests/results/ocr-portfolio/recoded.json)
all 54 fresh stages and six native versus NumPy decodes agreed, including
the failed fast Japanese recognition. The system Tesseract executable
read the same Japanese line correctly.

The [controlled retry](../tests/results/ocr-portfolio/recoder.json)
recovered exact Arabic on all five variants with
`CRISPEMBED_TESSERACT_ARABIC_ORDER=1`. This handles plain Arabic
letters and spaces only. Mixed-direction text, digits and combining marks
need separate coverage. A recoder beam width of eight fixed both Japanese
failures, but introduced an Italian error on four variants. Keep it opt-in.

- **DBNet and PARSeq.** A direct two-line input to PARSeq produced
  `Gooducalicanos.com`. Detecting ten words first gave exact text for
  both full and tiny Q8. On the CC0 OCR document, full PARSeq still made
  2,370 edits. The form returned zero regions for both PARSeq variants
  and TrOCR. Inspect detector recall and reading order before recognition.
- **TrOCR small printed.** F32 and F16 passed 14/14 archived encoder
  stages. Q8 and Q4 each missed 13 starting in layer 0. Encoder output
  cosine was 0.634605 and −0.150944 respectively. The Q8 word pipeline
  also emitted uppercase text and read “lazy” as “IAZY”.
- **EasyOCR.** [Original Python replay](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50770829502)
  matched the same crops. Default F16 and F32 each agreed with Python
  on 2/2 fox lines, 11/11 strip lines and 36/37 page lines. Maximum
  page confidence difference was 0.15167. This leaves one line and
  confidence calibration open. The [English scorecard](../tests/results/ocr-portfolio/easyocr.json)
  also shows the full pipeline found no regions on the simple form.
- **EasyOCR Latin G2.** [Original Reader with English and German](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50784172101)
  matched F16 and F32 on 2/2, 9/11 and 29/37 identical crops.
  [Restricting native CTC classes](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50787580860)
  to the reader's alphabet raised agreement from 40/50 to 48/50
  for each precision. Set `CRISPEMBED_EASYOCR_ALLOWLIST` to the actual
  UTF-8 character set including required punctuation and spaces. Unset
  keeps the full alphabet. On the German page CER fell from 41.33%
  to 40.34%. Compare [default](../tests/results/ocr-portfolio/latin.json)
  and [filtered](../tests/results/ocr-portfolio/latin-filter.json)
  scores before applying language restrictions.
- **Surya, PP-LCNet and D-FINE.** Surya found both lines at confidence
  0.996 and 1.000. PP-LCNet selected 0 degrees and matched scalar and
  graph logits to six decimals. OXR D-FINE completed two calls. There
  was no external layout reference in this smoke test.
- **Pix2Struct.** The [negative controls](../tests/results/ocr-portfolio/corrected.json)
  reproduced a GGML assertion on both models in RGB, RGBA and grayscale
  with both decoders. The computed patch and position sum had been marked
  as a graph input. Removing that declaration and loading RGB consistently
  [restored all twelve calls](../tests/results/ocr-portfolio/repaired.json).
  Base emitted an image tag and TextCaps generated a caption omitting the
  digits. Reserve these for structured extraction and captioning.
- **German.** German-OCR 3.1 Q4 timed out after 1,200 seconds on the
  24,840-patch historical page. It read “Grüße aus München 123” exactly
  on the small control. Tesseract German with DBNet made 181 edits on
  1,009 reference characters on that historical page after collapsing
  whitespace. The driver had no pinned answer for that case.

## Formulae and scores

- BTTR, HMER and PosFormer matched their individual handwritten fixtures.
  On the printed quadratic, BTTR and PosFormer matched, HMER replaced
  the radical with an ellipsis and other symbols (36.67% normalized CER).
  Texo-Distill Q4 changed `4 a c` to `4 \partial C`, exactly at its 20%
  tolerance. Q8 repeated the same substitution with array markup.
  Treat both results as mathematically wrong. PP-FormulaNet-L
  Q8 matched the pinned output and Q4 differed in formatting (1.52%).
  The updated manifest scores the previously unscored live cases.
- MixTex, pix2tex, TexTeller and TrOMR matched their individual fixtures.
  Transcoda Q8 matched the pinned notation. Capture teacher-forced decoder
  scores and token IDs on harder samples before recommending lower precision.
- [Flova and SMT](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50768873363)
  have fresh Python references with 12 and 18 tensors. The [controlled
  substitutions](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50771856674)
  failed the workflow's strict aggregate gate. All 19 arms still produced
  exact manifest notation. [Individual controls](../tests/results/ocr-portfolio/omr.json)
  distinguish those outcomes.

| Model | Baseline | Best tested restoration | Remaining cost |
|---|---|---|---|
| Flova | F32 10/10, Q8 7/10, Q4_K 0/10 | Q8 with original encoder 10/10 | 371 MB vs 162 MB Q8. Neither attention nor FFN alone cleared all stages |
| SMT GrandStaff | F32 15/15, Q8 10/15 starting at decoder layer 0 | Restore everything except the head, 15/15 | 72 MB vs 25 MB Q8. Restoring decoder alone reached 14/15 |

## Other vision-language evidence

### Where cosine falls below 0.93

The [precision replay](../tests/results/ocr-portfolio/precision.json)
identifies the first **sampled** stage below 0.93. F16 passed all listed
checks for these models. A cosine is a similarity between tensors, not a
percentage of correct characters. Missing layers limit localization.

| Model | Precision | First sampled stage below 0.93 | Downstream cosine |
|---|---|---|---|
| TrOCR small | Q8_0 | Encoder 6, 0.854365 | Encoder output 0.634605 |
| TrOCR small | Q4_K | Encoder 3, 0.922620 | Encoder output −0.150944 |
| Qari 2B | Q8_0 and Q4_K | Vision 31, 0.886694 | Merger 0.694397 |
| Granite Vision 3.3 2B | Q4_K | Vision 15, 0.267137 | Projector 0.189584 |

Granite Q8 stayed above 0.93 on all seven checks despite its page errors.
The stage fixture starts with prepared pixels. The
[native image path](../src/granite_vision_ocr.cpp) originally used one square tile
and nearest-neighbor sampling. IBM's
[processor configuration](https://huggingface.co/ibm-granite/granite-vision-3.3-2b/blob/main/preprocessor_config.json)
specifies bicubic resampling, a 384-pixel tile and 26 grid choices.
Rendering IBM's [chat template](https://huggingface.co/ibm-granite/granite-vision-3.3-2b/blob/main/chat_template.json)
with one image and the native instruction `Convert this image to text.`
reproduced the native prompt string, including line breaks. This checks
formatting only. The multi-tile replay below also checks the actual IDs.
`CRISPEMBED_GRANITE_BICUBIC=1` isolates the filter on the single tile.

### Granite multi-tile Python replay

Granite Vision 3.3 uses the grid by default on files with a compatible
newline vector. It
selects a resolution, encodes the thumbnail and local tiles, unpads the
projected grid, appends the learned newline per row and processes long
prefills in chunks of 512. Set `CRISPEMBED_GRANITE_ANYRES=0` for one tile.

The [source replay](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50831339188)
ran IBM revision `bf66a824` in Transformers 4.57.6 with the fast processor.
The [native checks](../tests/results/ocr-portfolio/granite-original.json)
start with identical RGB bytes for an 800 × 200 two-line image. One
thumbnail and three horizontal tiles produced 2,451 visual tokens. All
three files matched the full 2,506-token prompt. The harness checks 28
tile tensors, packed features, prompt IDs, 40 decoder states at the last
prefill position, logits and generated IDs. The cosine cutoff is 0.99.
The two ID sequences must also match exactly.

| Published file | Stages passed | Packed minimum cosine | Prefill logit cosine | Generated IDs including EOS |
|---|---:|---:|---:|---|
| F16 | 72/72 | 0.999814 | 1.000000 | 33/33 exact |
| Q8_0 | 61/72 | 0.743206 | 0.999845 | 33/33 exact |
| Q4_K | 18/72 | 0.010097 | 0.970313 | 26 emitted, first mismatch at index 5 |

Q4_K had 53 failed numeric comparisons and one length mismatch. CI
correctly failed the combined job. The F16 thumbnail differed by up to
0.00784 in normalized pixel values. Passing the cosine threshold does
not imply bit identity or establish page quality.

On clean English and German prose the grid is 3 × 3 plus a thumbnail
for 5,427 visual tokens per page. [F16](../tests/results/ocr-portfolio/grid16.json)
made zero edits on English and one on German, down from 591.09% and
73.24% CER with one tile. [Q4_K](../tests/results/ocr-portfolio/grid4.json)
made no edits on either, down from 426.86% and 258.57%.
[Q8_0](../tests/results/ocr-portfolio/grid8.json) also read both
exactly, down from 592.08% and 73.24%. These six calls took 461–619
seconds each. Scores use normalized text, so they
cannot establish exact Markdown or token agreement.

On [Antiqua and degraded German](../tests/results/ocr-portfolio/gridprint.json)
the F16 grid scored 1.84% and 39.38% CER respectively. Degraded print
accounted for most of the remaining error, with only 29 of 79 expected
word occurrences recovered. The [form and table](../tests/results/ocr-portfolio/gridlayout.json)
scored 2.43% and 0.22%, with 389/400 and 88/88 word occurrences.
These counts ignore placement. Five pages scored below 3%, but the
six-page mean was 7.33%.

### Granite single-tile resize replay

| File | English default CER | English bicubic | German default CER | German bicubic |
|---|---:|---:|---:|---:|
| [F16](../tests/results/ocr-portfolio/granite16.json) | 591.09% | 74.01% | 73.24% | 52.40% |
| [Q8_0](../tests/results/ocr-portfolio/granite8.json) | 592.08% | 74.01% | 73.24% | 253.76% |
| [Q4_K](../tests/results/ocr-portfolio/granite4.json) | 426.86% | 58.54% | 258.57% | 70.04% |

F16 reproduced the severe English failure. Quantization alone cannot
explain it. With bicubic resizing, both F16 and Q8 repeated the English
heading 33 times. The scorecards count occurrences of the opening three
words in normalized text. The separate `repeat` field only checks stderr
for a repetition warning and missed both loops. Keep this switch off by
default. German Q8 regressed sharply, and every score exceeds 50% CER.

### InternVL2.5 2B Q8

The fallback prompt omitted the image delimiters and used a generic
system message. We rendered the
[checkpoint template](https://huggingface.co/OpenGVLab/InternVL2_5-2B/blob/573169ee54df216786bb9a189e9a32a060a008cf/conversation.py)
with its InternLM2 tokenizer, Transformers 4.57.6 and the default OCR
instruction. The fixed prefix includes BOS, the checkpoint system text
and the opening image delimiter. The suffix closes the image, inserts
the user instruction and opens the assistant role. Custom prompts retain
the existing tokenizer path.

| Native configuration | English CER | German Antiqua CER |
|---|---:|---:|
| Default | 44.31% | 96.23% |
| Source prompt | 2.72% | 7.19% |
| Add Pillow resize | 0.00% | 4.91% |
| Also use greedy decoding | 0.00% | 2.46% |

All six [controlled calls](../tests/results/ocr-portfolio/internchat.json)
confirmed the new prompt and used seven tiles. To reproduce the final
row, set `CRISPEMBED_INTERNVL25_2B_PROMPT=1`,
`CRISPEMBED_INTERNVL2_PIL_RESIZE=1` and `CRISPEMBED_INTERNVL2_GREEDY=1`.
These comparisons use printed text as gold. The source tokenizer check
does not establish intermediate parity for the vision tower or decoder.

The [other four pages](../tests/results/ocr-portfolio/internpages.json)
also used seven tiles. All three switches together gave 2.96% CER on
German prose, 17.53% on degraded print, 4.41% on the form and 21.88% on
the table. The six-page mean fell from 58.59% to 8.21%. The table
retained 87 of 88 expected word occurrences when order and punctuation
were ignored. That count cannot tell whether values landed in the right
cells. The original `internvl2-2b` alias selected Q4_K, a different file.

The [Q4_K alias replay](../tests/results/ocr-portfolio/intern4.json)
confirmed the same prompt and seven tiles on all six pages. It averaged
23.26% CER. English prose was exact. German prose, Antiqua and degraded
print scored 5.30%, 2.72% and 16.70%. The largest gap was on the form,
where Q4_K scored 76.12% against 4.41% for Q8. It recovered 392 of 400
word occurrences but emitted 3,783 characters against 2,178 expected.
The closing question appeared twice despite no repetition warning.
Table CER was 38.73% with 87 of 88 word occurrences recovered.
Prefer Q8 for this panel. Compare teacher-forced logits around the
first repeated span before attributing the drift to specific tensors.

### InternVL2.5 2B upstream stage replay

The [fresh replay](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50849109301)
ran OpenGVLab revision `573169ee` with Transformers 4.44.2 and CPU
PyTorch 2.7.1. It baked the normalized tiles, prompt, completion and
intermediate tensors for the small CC0 form and table. These images
differ from the long form and invoice in the page panel. Native inference
used the source inputs, greedy generation and the original tanh GELU.
The [stage scorecard](../tests/results/ocr-portfolio/internvl25-stages.json)
includes the reference hashes, norms, absolute errors and decoded IDs.
The raw reference files were temporary.

| Page | File | Minimum cosine ≥ 0.999 | Image embeddings min / global | Teacher-forced logits min | Free generation |
|---|---|---:|---:|---:|---|
| Form | F16 | 113/217 | 0.459607 / 0.998954 | 0.999936 | Diverges at index 43, 59 IDs |
| Form | Q8 | 55/217 | 0.362665 / 0.988123 | 0.997465 | Exact 62 IDs through EOS |
| Form | Q4_K | 55/217 | 0.362665 / 0.988123 | 0.901276 | Diverges at index 40, capped |
| Table | F16 | 63/109 | 0.937651 / 0.999835 | 0.999996 | Exact 96-ID prefix |
| Table | Q8 | 28/109 | 0.969479 / 0.999174 | 0.998692 | Diverges at index 7 |
| Table | Q4_K | 28/109 | 0.969479 / 0.999174 | 0.867995 | Diverges at index 7 |

The first cosine miss on tile zero was vision layer 14 for F16 and
layer 8 for both quants on both inputs. Form maximum absolute errors
at those first misses were 0.889748 and 0.082181 respectively. The
table reached the 96-token cap in Python and every native run. Both
quants omitted Markdown pipes there. Q4_K also repeated values across
cells. Identical image-stage scores for the two quants and different
decoder logits point to an additional decoder precision problem.

The [F32 conversion control](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50855956480)
used exact GELU and the full F32 computation mode. Both the published
F16 weights and the new F32 conversion [passed all cosine checks](../tests/results/ocr-portfolio/internvl25-f32.json)
and reproduced both token sequences. The reference hashes changed
between jobs, though prompt and completion hashes matched. F16 still
exceeded 0.002 maximum absolute error on 31 form and two table stages.
The largest F16 error was 0.017754 at pixel unshuffle on form tile 5.
At the logits, F16 maximum errors were 0.001163 and 0.002306.

The [paired experiment](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50859734164)
reused one bake per input for all four F16 combinations. The
[per-stage results](../tests/results/ocr-portfolio/internvl25-gelu.json)
isolate **exact GELU** as the change responsible for the recovery.

| F16 computation | Form cosine passes | Table cosine passes | Max absolute logit error, form / table | Matching IDs |
|---|---:|---:|---:|---|
| tanh GELU, default or F32 | 113/217 | 63/109 | 0.124399 / 0.045805 | Form diverges at 43, table prefix exact |
| erf GELU, default or F32 | 217/217 | 109/109 | 0.001178 / 0.002318 | Both exact to EOS or cap |

With erf GELU, 28 form and five table stages exceeded 0.002 max absolute
error. Cosine parity does not guarantee bit equality. For this F16 CPU
path add `CRISPEMBED_INTERNVL2_GELU_ERF=1` to the three prompt, resize
and generation switches above. The paired run did not need
`CRISPEMBED_INTERNVL2_F32_EXACT=1`. The normalized transcripts
for the [long form](../tests/results/ocr-portfolio/internexactform.json)
and [invoice](../tests/results/ocr-portfolio/internexacttable.json)
had identical hashes with and without both extra settings enabled together.

### InternVL2.5 form and invoice controls

The [trigram ban](../tests/results/ocr-portfolio/internblock.json)
reduced six-page Q4_K mean CER from 23.26% to 12.57%. It also removed
valid repeated text. The [form](../tests/results/ocr-portfolio/internform.json)
and [invoice](../tests/results/ocr-portfolio/interntable.json) tests
instead kept greedy decoding and substituted original F16 weights
one group at a time. The `f16` arm uses the full F16 file.

| File or substitution | Form CER | Form digit edits | Invoice edits without separators | Invoice digit edits |
|---|---:|---:|---:|---:|
| Q4_K | 76.12% | 39 | 2 | 0 |
| Q4_K with trigram ban | 4.64% | 7 | 19 | 4 |
| Q4_K with 98 Q8 vision matrices restored | 3.44% | 3 | 2 | 0 |
| Q4_K with 96 attention matrices restored | 11.71% | 21 | 3 | 0 |
| Q4_K with 24 down projections restored | 4.64% | 3 | 2 | 0 |
| Q8 | 4.41% | 3 | 2 | 0 |
| F16 | 4.41% | 3 | 2 | 0 |

The [layout scores](../tests/results/ocr-portfolio/layout.json) preserve
the raw measurements. For the invoice only, stripping pipes and standalone
Markdown rule cells reduced Q4_K edits from 177 to 2 and Q8 from 100 to
2 against 457 characters. The digit metric compares the ordered sequence
of 101 invoice digits or 87 form digits. It cannot verify cell placement.
Unlimited OCR 2 clean got both digit sequences exactly right.

Across all six pages, the 1,796,003,136-byte [restored vision file](../tests/results/ocr-portfolio/internvision.json)
averaged 11.36% versus 23.26% with the published Q4_K file and 8.11%
with [full F16](../tests/results/ocr-portfolio/internfull.json). Its
Antiqua and degraded German results regressed from 2.72% to 4.56%
and from 16.70% to 17.73%. The long form accounts for most of the
mean improvement. Keep it as a diagnostic conversion.

### Precision controls

The [Q8 substitution study](../tests/results/ocr-portfolio/mixed.json)
restored actual F16 tensors and preserved all other stored bytes in the
weight matrices. Each result refers to the same archived stage input.

| Model | Restored weights | Extra MB | Strict checks before → after | Lowest resulting cosine |
|---|---|---:|---|---:|
| TrOCR small | Encoder, 73 matrices | 20.1 | 1/14 → 14/14 | 1.000000 |
| Granite | Vision, 135 matrices | 259.9 | 4/7 → 7/7 | 0.999046 |
| Qari | Vision, 128 matrices | 589.8 | 4/6 → 6/6 | 0.999997 |
| H2OVL 2B | Decoder attention, 96 matrices | 368.6 | 42/54 → 54/54 | 0.999665 |

H2OVL output-head restoration alone added 240.7 MB and fixed zero
misses. Qari FFN-only restoration improved the minimum to 0.991414
but left two misses. These findings prioritize which groups to test.

The [paired CLI test](../tests/results/ocr-portfolio/paired.json)
then ran each original Q8 file, restored candidate and F16 file on the same
two images. Whitespace was collapsed and case was preserved. Each row
below gives the harder input. All three variants read the 50-character
fox sentence exactly except TrOCR, which made 34 edits in all three arms,
mostly capitalization.

| Model and input | Reference characters | Q8 edits | Restored edits | F16 edits |
|---|---:|---:|---:|---:|
| Granite, receipt | 407 | 32 | 31 | 27 |
| H2OVL 2B, receipt | 407 | 253 | 253 | 253 |
| DBNet and TrOCR, receipt | 407 | 345 | 345 | 345 |
| Qari, Arabic line | 12 | 4 | 4 | 4 |

H2OVL consistently omitted the middle of the receipt. Qari returned
“جريدة عربية” in all three arms. Revisit crop size, language prompts,
line segmentation and the original decoded outputs before spending the
extra memory. None of these four substitutions demonstrated a substantial
reading improvement.

### Q4_K file contents and restoration

The file suffix describes the overall recipe. The actual vision types
explain why the Q4_K and Q8 stage results sometimes coincide and sometimes
diverge. Counts below cover quantized tensors under the listed prefix.

| Published Q4_K file | Prefix | Actual storage |
|---|---|---|
| Granite | `vis.` | 135 Q4_0 |
| TrOCR | `enc.` | 60 Q4_0, 12 Q4_K, 1 Q8_0 |
| Qari | `v.` | 128 Q8_0 |

Granite's 1,152-wide rows cannot use 256-element K blocks. The
[current quantizer](../tools/quantize.cpp) already protects `vis.` and
`proj.` at Q8_0 for a Q4_K target. The measured file lacks that protection.
Rebuild from the original high-precision file and inspect the resulting
tensor types before comparing a new conversion.

The [first restoration run](../tests/results/ocr-portfolio/restore4.json)
matched Q8_0 and K types only. Its `all-vision` label refers to the prefix
filter. It selected zero Granite tensors and only 13 of 73 for TrOCR.
That partial TrOCR substitution passed just 1/14 checks. The original
Q4_K path triggered a loader refusal. The temporary file had a different
name and loaded, so no paired TrOCR accuracy gain can be inferred.
The [paired decodes](../tests/results/ocr-portfolio/paired4.json)
also show that restoring all 128 Qari vision matrices recovered 6/6 stages
while leaving the Arabic line at six edits. Full F16 made four.

The [second run](../tests/results/ocr-portfolio/restore40.json) included
Q4_0 and kept the original Q4_K decoder. The [paired outputs](../tests/results/ocr-portfolio/paired40.json)
use the same 50-character line and 407-character receipt as the Q8 study.
Extra storage is relative to the published Q4_K file, in decimal MB.

| Model and restored group | Matrices | Extra MB | Strict checks before → after | Line edits | Receipt edits |
|---|---:|---:|---|---|---|
| TrOCR encoder | 73 | 30.7 | 1/14 → 14/14 | refused → 34 | refused → 345 |
| Granite vision | 135 | 398.5 | 1/7 → 6/7 | 1 → 0 | 33 → 30 |
| Granite vision and projector | 137 | 418.1 | 1/7 → 7/7 | 1 → 0 | 33 → 31 |

With Granite vision alone restored, projector cosine rose from 0.189584
to 0.941481. Restoring both projector matrices cleared the remaining
threshold but cost one receipt edit relative to restoring vision alone.
Full F16 made 27 receipt edits. The TrOCR pipeline produced the same
edit counts as F16, which were still poor. Test isolated line crops and
detector recall separately before selecting a TrOCR recipe. These
substitutions used original F16 weights. Casting the published low-bit
tensors to F16 cannot recover the missing information.

### TrOCR isolated line replay

The [first controlled run](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50832459743)
confirmed that both empty Q4_K outputs were loader refusals reported as
success. Enabling the diagnostic override for the original file yielded
50 and 130 characters. The pipeline now propagates explicit model-load
errors. The first runner read the wrong JSON key for region counts,
so those counts are excluded.

The [corrected CI run](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50836565384)
checked the actual `n_regions` field. [Per-case results](../tests/results/ocr-portfolio/trocr-decodes.json)
confirm that the blocked file now returns exit code 1 and no JSON. F16
and the explicitly enabled diagnostic Q4_K file each returned ten regions
on the fox image, 21 on the receipt and zero on the 452 × 317 form.

The [DBNet resolution test](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50840120932)
isolated candidates before recognition. [Raw detector and pipeline counts](../tests/results/ocr-portfolio/dbnet.json)
show one candidate but zero returned form regions with the default 1×
upscale limit. `CRISPEMBED_OCR_DET_MAX_UPSCALE=2` gave 26 candidates
and 14 returned regions. The form still had 216 edits. The receipt went
from 21 to 39 returned regions and 345 to 313 edits. The fox image
regressed by one edit. More regions alone do not qualify a detector
setting, and box-level recall needs annotated boxes.

The [new encoder reference](../tests/results/ocr-portfolio/trocr-lines.json)
uses Microsoft TrOCR small printed revision `04e994ab`. The first
rendered line runs all 14 stages from image bytes. Default F16 missed
all 14, with encoder output cosine −0.100708. Using
`CRISPEMBED_TROCR_PILLOW=1` recovered 14/14 with cosine 1.000000.
Q8 and Q4_K reached 3/14 and 1/14 respectively. The same switch
with a fresh F16 encoder and Q4_K decoder passed all 14.

On ten isolated printed lines, the Pillow path matched Python's greedy
text on 10/10 for F16, Q8 and the diagnostic Q4_K run, and 9/10 for
the fresh mixed file. Default F16 matched 9/10. Python made 39 edits
against 124 printed characters and one after case folding. Default F16
made 38 and zero respectively. Matching the original can reproduce its
capitalization and transcription errors. Keep the Q4_K guard enabled.

### Fresh Q4_K conversions

The [conversion inventory](../tests/results/ocr-portfolio/requant.json)
records hashes, actual tensor types and byte sizes. The `f16` in the
case name identifies the source. Both outputs target Q4_K. The second
build uses `--tensor-type` to keep the specified matrices in F16.

| Model | Protected patterns | Extra MB | Checks, current → protected | End-stage cosine, current → protected |
|---|---|---:|---|---|
| Granite | `vis.*`, `proj.*` | 272.7 | 4/7 → 7/7 | projector 0.954141 → 0.999985 |
| Qari | `v.*` | 589.8 | 4/6 → 6/6 | merger 0.694397 → 0.999997 |
| TrOCR | `enc.*` | 7.6 | 1/14 → 14/14 | encoder −0.004874 → 1.000000 |

The [decode controls](../tests/results/ocr-portfolio/requant-text.json)
used single-tile Granite and default TrOCR preprocessing. Granite's
receipt changed from 30 to 31 edits. Qari stayed at six Arabic line
edits. TrOCR stayed at 34 and 345 edits. Both temporary TrOCR filenames
lacked the published Q4_K name pattern. These are isolated diagnostics.
The low additional cost of protecting TrOCR warrants further line tests.

### Granite conversions with the full processor

The [fresh multimodal replay](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50835285851)
compared the same 72 stages as the original files. Every
[new conversion](../tests/results/ocr-portfolio/granite-requant.json)
matched all 33 generated IDs including EOS. CI remains red for the
two Q4_K variants because their intermediate checks still fail.

| Starting type and overrides | Bytes | Passed | Packed cosine | Last decoder block | Logits |
|---|---:|---:|---:|---:|---:|
| Q4_K, current defaults | 2,153,379,520 | 46/72 | 0.743206 | 0.938245 | 0.991239 |
| Q4_K, F16 vision + projector | 2,426,032,960 | 57/72 | 0.999814 | 0.941863 | 0.991582 |
| Q8_0, F16 vision + projector | 3,642,381,120 | 72/72 | 0.999814 | 0.998570 | 0.999747 |

The protected Q4_K file first misses at decoder block 25. To build
either protected variant from the pinned F16 source, add
`--tensor-type 'vis.*=f16' --tensor-type 'proj.*=f16'` to
`crispembed-quantize`. The two clean prose pages above used the
original files. They do not qualify these new conversions.

The [decoder experiment](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50841232519)
kept vision and projector in F16. The [stage results and tensor counts](../tests/results/ocr-portfolio/granite-decoder.json)
show a benefit from protecting the feed-forward down projections.

| Decoder | Bytes | Passed | Last block cosine | Logits cosine | Generated sequence |
|---|---:|---:|---:|---:|---|
| Q4_K with Q8 attention and final block | 2,660,913,984 | 60/72 | 0.966288 | 0.994744 | Exact |
| Same plus 39 Q6_K down projections | 2,829,603,648 | 71/72 | 0.982249 | 0.997017 | Exact |
| Q6_K throughout | 3,053,212,480 | 71/72 | 0.995312 | 0.999228 | 31 IDs instead of 33 |

The second recipe missed only block 39. The third passed every numeric
check but diverged at token index 12, so the length mismatch excluded
the final sequence from the numeric counts. All three failed the strict
job. Retain the protected Q8 run as the passing control.

The second recipe averaged 5.15% CER across the
[six-page controls](../tests/results/ocr-portfolio/control-pages.json)
versus 7.33% for F16. It read [both prose pages](../tests/results/ocr-portfolio/gridmixprose.json)
exactly and tied F16 on Antiqua (1.84%) and the invoice (0.22%).
On [degraded print](../tests/results/ocr-portfolio/gridmixprint.json)
it improved from 39.38% to 21.03%, but on the
[form](../tests/results/ocr-portfolio/gridmixlayout.json) it regressed
from 2.43% to 7.81% despite dropping from four to two digit edits.
Do not promote this conversion on the strength of the mean alone.

### Granite full-page Python replay

The [stage measurements and output scores](../tests/results/ocr-portfolio/granite-source-pages.json)
use IBM revision `bf66a824`, Transformers 4.57.6, the fast LLaVA-NeXT
processor and F32 PyTorch SDPA. Each run baked reference tensors and
passed the same decoded RGB bytes to the F16 native test. Both decoders
generated greedily with a 1,024-token limit. The strict gate checks
minimum row cosine at 0.99 and requires exact prompt and completion
IDs. The two full-page tests failed that gate.

| Input | Prompt IDs matched | Passed | First failure | Packed minimum cosine | Prefill logit cosine | Completion IDs |
|---|---:|---:|---|---:|---:|---|
| Census form | 5,404 | 104/107 | Tile 6, layer 26 | 0.983801 | 1.000000 | 794/794 exact through EOS |
| Degraded print | 5,482 | 84/114 | Thumbnail, layer 15 | 0.049320 | 0.999994 | First 28 exact, Python 166 and native 159 through EOS |

**Census form.** The three failures were vision layer 26 on tile 6
(0.976140 cosine, 1.59 max absolute error), its projector and the packed
features. All 40 decoder block checks passed. Both models omitted page
47 and printed 8 and 28 for questions 3 and 23. Decoding the identical
IDs with the same tokenizer gave 53 edits each (2.43%). IBM's processor
removed three spaces before question marks, leaving 50 edits (2.30%).
The shared number errors already occur in the Python blueprint.

**Degraded print.** Python made 228 edits (47.01%) and native F16 made
245 (50.52%). At zero-based index 28, Python preferred ` P` over ` und`
by 0.001788. Native F16 preferred ` und` by 0.032349. Later logits depend
on different histories. The 30 failed checks include a length mismatch.
The thumbnail differed by up to 0.00784 after normalization. Layer 15
reached 0.603546 minimum cosine with 6.10 max absolute error. This native
transcript differs from the earlier F16 CLI run below, which loaded the
JPEG independently.

**Pixel control.** The same Python prompt and reference completion were
reproduced on a second CPU worker. Feeding its normalized tiles to the
F16 test recovered 114/114 checks and all 166 completion IDs. Minimum
packed cosine rose from 0.049320 to 0.999998. Prefill logit maximum
absolute error fell from 0.114 to 0.00435. This isolates an input
preprocessing difference even though the source itself struggles on
this page.

The [native resize comparison](../tests/results/ocr-portfolio/granite-tiles.json)
then tested the shared Torch uint8 bicubic implementation against the
fast processor using the same decoded RGB input on six pages and the
fox fixture. All 27,426,816 normalized values across 62 tiles matched
byte for byte. The previous Pillow path differed at 15,081 values,
including 9,090 on degraded print. These counts measure the input to
the vision tower. The 114/114 result above used injected Python pixels.

**Native F16 confirmation.** A separate CPU worker built revision
`cd1e91b08` and ran degraded print with `CRISPEMBED_GRANITE_TORCH_RESIZE=1`
on the same Pillow-decoded RGB bytes. No normalized tiles were injected.
All 114 checks passed, including all 166 completion IDs through EOS.
Packed minimum cosine reached 0.999998. Matching Python still leaves
47.01% character error on this page.

**File decoding.** The [six-page decoder comparison](../tests/results/ocr-portfolio/granite-decode.json)
used the pinned stb_image header and Pillow 12.2 with libjpeg-turbo 3.1.4.1.
All three PNGs matched exactly. For each JPEG the table counts differing
RGB channel values and normalized tensor elements when only the decoder
changes. Both resize modes reproduced their archived Pillow-input hashes.

| JPEG | RGB differences | Largest channel difference | Pillow resize | Torch resize |
|---|---:|---:|---:|---:|
| German Antiqua | 24,003 | 1 | 11,148 | 11,229 |
| Degraded print | 49,116 | 3 | 58,359 | 58,279 |
| Census form | 50,841 | 1 | 8,259 | 8,262 |

For a controlled comparison, save the Python RGB image as a lossless PNG
and give both runtimes that file.

**JPEG and resize effects on text.** The [four-way F16 replay](../tests/results/ocr-portfolio/granite-jpeg-pages.json)
used one CPU worker, one baked reference and the same original degraded
print JPEG. Both decoder outputs matched their archived RGB digests.
Every run matched all 5,482 prompt IDs and stopped at EOS. The ID
prefix counts consecutive tokens matching Python from the start.

| JPEG decoder | Resize | Checks passed | ID prefix / generated | Edits | CER |
|---|---|---:|---:|---:|---:|
| stb_image | Pillow (CLI default) | 81/114 | 28/184 | 191 | 39.38% |
| stb_image | Torch | 83/114 | 28/169 | 230 | 47.42% |
| Pillow | Pillow | 84/114 | 28/159 | 245 | 50.52% |
| Pillow | Torch | 114/114 | 166/166 | 228 | 47.01% |

With native JPEG decoding and default resizing the transcript matched
the archived F16 CLI output exactly. Both Pillow-decoded runs reproduced
the completion hashes from the earlier RGB comparisons. The three
divergent runs first failed at thumbnail layer 15 and chose ` und`
where Python chose ` P` at token index 28. Switching resize alone
cannot reproduce Python on the original JPEG. The default made 37
fewer edits than Python here. One degraded page cannot establish which
decoder is more accurate in general.

**Published Q8 comparison.** The [six-page A/B](../tests/results/ocr-portfolio/granite-torch-panel.json)
used the same file, page hashes and grid geometry. The exact resize
raised mean CER from 8.05% to 8.29%. The form rose from 51 to 79 edits
(2.34% to 3.63%). It grouped A through E before the descriptions and
kept all four digit errors. German prose gained one edit. Degraded
print changed wording but retained 213 edits. The other three normalized
outputs were identical. Keep Pillow rounding for normal use. Set
`CRISPEMBED_GRANITE_TORCH_RESIZE=1` for the fast processor's arithmetic.
The test revision `d10d930ff` selected that path by default.

### Granite decoder recovery

The previous scalar fallback continued at the current position with
an empty attention cache after a graph failure during generation.
On graph allocation failure, the decoder now transfers completed keys
and values from the F16 graph cache into the scalar layout. If compute
fails or the transfer cannot be performed safely, recognition returns
an error instead of continuing with missing history.

A [CPU test](../tests/results/ocr-portfolio/granite-source-pages.json) forced graph allocation failure after four decode steps on
the fox fixture. The test restored 2,510 positions (2,506 prompt and
four generated), passed all 72 checks and reproduced all 33 Python IDs
through EOS. This tests recovery on a short input. The six-page runs
below have no evidence of a mid-generation failure.

### Published Granite Q8 page replay

The [six-page comparison](../tests/results/ocr-portfolio/granite-panel.json)
uses the public Q8 file from the registry on CrispEmbed `8056c7412` with
the default image grid. The other columns rescore the earlier F16 and
mixed conversion runs with explicit grid selection. Those controls used
different runtime commits. The mixed column measures the local conversion
recipe before publication. All three used four CPU threads, a 1,024-token
generation limit and matching grid dimensions and packed token counts.
Each page has equal weight in the mean.

| Character error (%) | F16 | Published Q8 | Mixed Q4_K |
|---|---:|---:|---:|
| English prose | 0.00 | 0.00 | 0.00 |
| German prose | 0.12 | 0.00 | 0.00 |
| German Antiqua | 1.84 | 1.84 | 1.84 |
| Degraded German print | 39.38 | 43.92 | 21.03 |
| Census form | 2.43 | 2.34 | 7.81 |
| Invoice | 0.22 | 0.22 | 0.22 |
| **Mean** | **7.33** | **8.05** | **5.15** |

Mixed Q4_K printed the five form labels together before their descriptions.
F16 and Q8 kept text between successive labels but dropped page number
47. All three read question 3 as 8 and 23 as 28. All 101 invoice digits
matched in order. That check cannot establish cell placement. The degraded
page alone accounts for the advantage of mixed Q4_K in the mean. Retain
Q8 as the default based on the short stage replay and the form comparison.
See the [full-page source replay](#granite-full-page-python-replay) for F16.

| Family | What the CPU evidence supports | What still needs work |
|---|---|---|
| OvisOCR3 | At 4,032 patches the [test-only Markdown replay](ovisocr3-parity.md#native-replay-at-4032-patches) matched 689 and 1,543 completion IDs through EOS | 39/40 and 40/40 prefill checks. One final norm max error missed by 6.9%. Shipping plain mode caps at 1,024 patches. [Full paper](ovisocr3-parity.md#full-resolution-space-paper) matched 1,679 IDs and 39/40 stages. [Same-input RMSNorm](ovisocr3-parity.md#isolating-the-last-normalization-on-22-december) passed. [Image rows alone](ovisocr3-parity.md#visual-rows-and-vision-block-11) recovered 25/25 decoder checks when replaced with Python values. [Block 11](ovisocr3-parity.md#inside-vision-block-11) passed nine matched-input checks. Other full-sized examples and BF16 remain unverified |
| OvisOCR2 | F16 is suitable for testing small crops | Poor full-page results, especially the form. Keep independent of OvisOCR3 |
| InternVL2-1B | Exact short fixture, earlier corrected F16 replay 163/163 | 104 Q4_K misses on that replay. Prefer Q8 on pages, still 11.43% CER |
| H2OVL 2B | F16 54/54. Q8 preserved last argmax | 12 Q8 misses starting at decoder layer 7, last logits 0.998037 |
| Granite Vision | F16 7/7. Q8 visible text exact after extracting document markup | Q8 missed 3/7, Q4 missed 6/7. Q4 feature concatenation 0.089840 and projector 0.189584 |
| Qari | F16 6/6 | Q8 and Q4 both reached only 0.694397 at the merger despite F16 merger weights |
| GOT-OCR2 | F16-r2 19/19, Q4 normalized text exact | Q8-r2, Q4 and mixed missed 10, 16 and 11 strict comparisons. The looser manifest threshold passes Q4 |
| Jina OCR | Q8 and Q4 normalized text exact | Need original multimodal prefill and generation on long pages |
| TeleOCR | F16, Q8, Q4_K-M and mixed Q4 matched the short transcript | Incomplete mixed download resolved on [retry](../tests/results/ocr-portfolio/retry.json) |
| OXR-1.0 | F16, Q8 and Q4-head matched the short transcript | Exercise document layout, reading order and EOS on full pages |
| Nanonets-OCR-s and LFM2.5-VL | Both matched the short transcript in the [extended replay](../tests/results/ocr-portfolio/extended.json) | Replay LFM2.5-VL with the two paired processor references, and capture Nanonets prefill |
| PaddleOCR-VL 0.9 | Q8 reads the sentence | Drops the digits. Corrected oracle gives 12.24% CER against a 12% limit |
| LightOnOCR-2 | Exact short fixture | 28.01% CER on the form at 1,024 tokens. Repeat with a longer budget |
| DeepSeek-OCR2 and Unlimited | DeepSeek split and stacked matched short text. Unlimited stacked CER 2.20% | Check layout coordinates, truncation and long-page repeats separately |
| Qwen2.5-VL-3B | [Separate research replay](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50669436634) reached EOS with a newline replacing a space | 18/35 below 0.995, first at vision 14. Loader rejection in the new baseline is excluded from accuracy |

### Additional alias checks

The [29-case replay](../tests/results/ocr-portfolio/aliases.json)
confirmed exact visible text for all three PP-OCRv6 tiers, Tesseract
English, Granite Q8 and SmolDocling after the parsing repairs.
The old stage checks still fail on PP small and medium and Granite Q8.

- PaddleOCR-VL 0.9 Q4 returned only the first line. Both 1.6 Q8 and Q4
  dropped “over” and all five digits. 1.8 F16 was exact.
- H2OVL 800M and 2B, InternVL2.5 2B, Nanonets-OCR2 1.5B,
  MiniCPM mixed Q4 and MinerU Q8 and mixed Q4 matched the short text.
  Granite Q4 substituted a comma for the period. Qari Q4 read the
  Arabic line as “جريدة العربية” instead of “أبجدية عربية”.
- Unlimited-OCR-2 Q8-sh16 and mixed Q4 matched the text after the
  layout prefix. Their bottom coordinates differed by 12 units.
  The [standard F16 and Q8 files](../tests/results/ocr-portfolio/remaining.json)
  both matched the text and Q8-sh16 coordinates. InternVL2-1B Q8
  also read the short fixture exactly.
  SMT-FP produced notation on a score with no pinned SMT-FP answer.
- The initial OvisOCR2 alias call omitted the master engine switch.
  The [three-gate replay](../tests/results/ocr-portfolio/ovis.json)
  read the entire short text. This does not resolve its long-page errors.
- OvisOCR3 was reconstructed from the pinned checkpoint after running the
  Transformers 5.16.1 dual-EOS probe. The first attempt stopped before
  fetching weights because the installed-runtime proof was absent.
  The [retry](../tests/results/ocr-portfolio/ovis3.json) matched the
  [reviewed F16 file hash](../tests/results/qwen35-ocr/ovisocr3-native-model.json)
  and produced exact text in the plain CLI pipeline. The larger Markdown
  experiment still has separate limits.
