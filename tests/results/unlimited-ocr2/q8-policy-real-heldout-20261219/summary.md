# Unlimited-OCR-2 selected Q8 policy — real/held-out validation (19 December 2026)

Source commit `69c2014f342933795f11cfb6ed65f517c30f208b`. Policy
`unlimited_ocr2_q8_shared16_vision16_v1` built from the pinned published F16 GGUF
(`unlimited-ocr-2-f16.gguf` 6,692,677,696 B, SHA-256
`487b887eddaf73e070cd98c3e10d112d21749036ca06b5e7fc103c3fb4def517`) with the named
quantizer policy. Result: 4,002,527,456 B, SHA-256
`2394cdbc3b833e5b848931d21e388275ca49a7e74c9f53e51e2b276ce2021f32`; 146 Q8_0 and 593
F16 tensors, no Q4_0 tensors, protected tensors byte-exact (`protected_ok=true`). This
is 96 B larger than the v5 recipe's 4,002,527,360 B because the named policy adds the
GGUF metadata key/value `unlimited_ocr.quantization.policy=unlimited_ocr2_q8_shared16_vision16_v1`
(two 8-byte-aligned strings: 48+48 B); the tensor type census matches v5. The raw
reports retain `bytes_match_v5:false` and `type_counts_match_v5:true`.

All runs use the current default runtime with F32 vision (no `VISION_F32` override), fast
decoder and tiled pages. Real pages are the pinned images from `docs/ocr-real-scans-v2.json`
(all five admitted with exact SHA-256/length); held-out synthetic pages are frozen renders
`two-column`, `a4-dense`, `scan-sim` whose PNG SHA-256 matches `trial.json` (they are not
among the four tuning pages `paragraphs/table/receipt/german`). Reference for real pages is
the original F32 Python stream in `tests/results/ocr-real-scans/ref-uocr2.json`; held-out
synthetic pages have no original-Python stream in this run and are scored against the
same-host native F16 control and ground truth. Every run reached EOS before its token cap.

## CPU device path (hosted Kaggle CPU, Intel Xeon 2.20 GHz x4, 31.4 GiB RAM)

Report: [cpu-report.json](cpu-report.json) (16/16 runs exit 0; five real + three held-out
pages; 2,609 generated positions per arm, 5,218 logits rows across both arms). `q8_policy`
vs F16: IDs exact **3/8** (`de-fraktur-grimm-319`, `two-column`, `scan-sim`); normalized
text equal **8/8**; box-stripped text equal **8/8**; every difference is a box-coordinate
token with max box delta **1 px** (`en-prose@10`, `en-table@120`, `de-degraded@102`,
`receipt@163`, `a4-dense@4`). Against the original Python reference on the five real
pages, F16 was ID-exact 5/5 and raw-text-exact 5/5, while Q8 was ID/raw-text exact 1/5
(`de-fraktur-grimm-319`) with normalized text equal 5/5. Real-page mean CER/WER are
identical (0.0353 / 0.0591) for Q8 and F16; held-out mean CER/WER are identical
(0.0083 / 0.0119). Q8 real-page wall time sum 1000.6 s vs F16 1120.7 s; peak RSS max
7,691.5 MiB vs 12,822.2 MiB.

| Page | Kind | IDs exact vs F16 | Q8 first diff | norm. text / boxes = F16 | max box Δ | Q8 / F16 CER, WER | Q8 / F16 wall s |
|---|---|---|---:|---|---:|---|---|
| `en-prose-constitution-13` | real | no | 10 | yes / yes | 1 | 0.046, 0.0291 / 0.046, 0.0291 | 225.6 / 238.1 |
| `de-fraktur-grimm-319` | real | yes | – | yes / yes | 0 | 0.0221, 0.0604 / 0.0221, 0.0604 | 188.6 / 213.1 |
| `en-table-climatic-26` | real | no | 120 | yes / yes | 1 | 0.0268, 0.0330 / 0.0268, 0.0330 | 355.2 / 410.8 |
| `de-degraded-freiligrath-46` | real | no | 102 | yes / yes | 1 | 0.0412, 0.1266 / 0.0412, 0.1266 | 122.1 / 141.1 |
| `receipt-cord-test-16` | real | no | 163 | yes / yes | 1 | 0.0406, 0.0465 / 0.0406, 0.0465 | 109.1 / 117.6 |
| `two-column` | held-out | yes | – | yes / yes | 0 | 0.0, 0.0 / 0.0, 0.0 | 161.6 / 159.1 |
| `a4-dense` | held-out | no | 4 | yes / yes | 1 | 0.0, 0.0 / 0.0, 0.0 | 138.6 / 163.6 |
| `scan-sim` | held-out | yes | – | yes / yes | 0 | 0.0249, 0.0357 / 0.0249, 0.0357 | 117.1 / 112.1 |

## Vulkan device path (hosted physical Tesla T4, driver 580.82.07, NVIDIA EGL ICD)

Report: [vulkan-report.json](vulkan-report.json) (16/16 runs exit 0; same pages and
positions). `q8_policy` vs F16: IDs exact **7/8**; normalized text equal **8/8**;
box-stripped text equal **8/8**; max box delta **1 px**; the only ID difference is
`en-table-climatic-26@120`. Against the original Python reference on the five real pages,
both F16 and Q8 were ID-exact 3/5 and normalized-text-equal 5/5; mean CER/WER are
0.0353 / 0.0591 for both (held-out 0.0083 / 0.0119). Q8 real-page wall time sum
196.1 s vs F16 273.2 s; peak RSS max 4,131.4 MiB vs 4,427.0 MiB.

| Page | Kind | IDs exact vs F16 | Q8 first diff | norm. text / boxes = F16 | max box Δ | Q8 / F16 CER, WER | Q8 / F16 wall s |
|---|---|---|---:|---|---:|---|---|
| `en-prose-constitution-13` | real | yes | – | yes / yes | 0 | 0.046, 0.0291 / 0.046, 0.0291 | 43.5 / 66.5 |
| `de-fraktur-grimm-319` | real | yes | – | yes / yes | 0 | 0.0221, 0.0604 / 0.0221, 0.0604 | 37.5 / 51.0 |
| `en-table-climatic-26` | real | no | 120 | yes / yes | 1 | 0.0268, 0.0330 / 0.0268, 0.0330 | 53.0 / 67.0 |
| `de-degraded-freiligrath-46` | real | yes | – | yes / yes | 0 | 0.0412, 0.1266 / 0.0412, 0.1266 | 31.5 / 45.0 |
| `receipt-cord-test-16` | real | yes | – | yes / yes | 0 | 0.0406, 0.0465 / 0.0406, 0.0465 | 30.5 / 43.6 |
| `two-column` | held-out | yes | – | yes / yes | 0 | 0.0, 0.0 / 0.0, 0.0 | 32.5 / 45.5 |
| `a4-dense` | held-out | yes | – | yes / yes | 0 | 0.0, 0.0 / 0.0, 0.0 | 35.0 / 48.0 |
| `scan-sim` | held-out | yes | – | yes / yes | 0 | 0.0249, 0.0357 / 0.0249, 0.0357 | 29.0 / 42.0 |

## Limits and Q4 negative

- Q8 policy is not token-identical to F16 across devices: CPU box-coordinate differences
  occur on 5/8 pages (all 1 px) and Vulkan on 1/8 page (1 px), while normalized/body text
  and CER/WER match F16 everywhere. The policy's selected basis remains its tuning-panel
  final-logit cosine (0.9853 CPU / 0.9766 CUDA v5); this validation tests real/held-out
  free-decoding behavior, not a new publication bar.
- Real-page scope is five public scans covering prose, Fraktur, table, degraded Fraktur and
  a CORD receipt; not all 20 manifest pages, not independent human gold beyond the
  manifest's provenanced ground truth, and not a model-quality qualification.
- The three held-out synthetic pages are frozen license-clean fixtures; their evidentiary
  reference is native F16 and ground truth, not a fresh original-Python capture. F16 matched
  the original on the four tuning pages in the v5 receipts and on the five CPU real pages
  here.
- Metal and a fresh CUDA run on these pages were not measured in this validation; the
  additional device path measured here is Vulkan. CPU and Vulkan arms ran the same source,
  policy recipe, page pixels and current runtime defaults.
- Current-runtime Q4_K remains negative: no v5 Q4_K recipe cleared 0.94 on both CPU and
  CUDA; `q4kns_vall16` passed CUDA 0.9467 but failed CPU 0.9223 and the published
  `unlimited-ocr2-q4_k-mix-experimental` scores 0.9320 CPU / 0.9291 CUDA under the current
  default F32-vision runtime (historical 0.9634 / 0.9540 with `VISION_F32=0`). The caveat
  is explicit in `docs/quantized-models.md` and `docs/unlimited-ocr2-q4k-recipes.md`.
- No published file, alias, default, recipe or app pin changed; no republishing.
