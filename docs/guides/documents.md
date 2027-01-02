# Document recognition and evaluation

[Project overview](../../README.md) · [Guide index](README.md)

## OCR & document AI

15+ engines for image → text, most auto-detected from GGUF metadata via the
unified `crispembed_ocr_model_*` C API. Available through CLI (`--ocr`), server
(`POST /ocr/model`), Python (`CrispOcrModel`), Rust, and Dart/Flutter.

### OCR engine matrix

| Model | Architecture | Params | Use case | License |
|-------|-------------|--------|----------|---------|
| **PP-OCRv6** | PPLCNetV4 + light-SVTR + CTC | 5–63 MB | Text regions and line recognition. See the [synthetic corpus](#measured-against-the-engines-we-port) | Apache-2.0 |
| **Waraqa v1** | Conv stem + 6L Transformer + CTC | 11.8M (24 MB F16, 12.3 MB Q6_K, 7.9 MB Q4_K) | Arabic printed lines incl. diacritics, CPU/browser-friendly; hosted GGUFs `waraqa-v1-{f16,q6_k,q8_0}`, `--ocr-engine waraqa` ([doc](../../docs/waraqa-ocr.md)) | Apache-2.0 |
| **HeOCR handwriting v1.4** | Conv blocks + 8L Transformer + CTC, 3-scale beam + 6-gram LM | 31.2M (63 MB F16, 41 MB Q8_0) | Hebrew handwritten/printed lines, logical reading order, CPU-friendly; published `heocr-handwriting-v1.4-{f16,q8_0}` aliases (`cstr/heocr-handwriting-v1.4-GGUF`), `--ocr-engine heocr` ([doc](../../docs/heocr-ocr.md)) | Apache-2.0 |
| **HeOCR handwriting mobile v1.0** | Conv blocks + 4L Transformer + CTC, 3-scale beam + 6-gram LM | 7.32M (16 MB F16, 13 MB Q8_0) | Distilled Hebrew handwriting line reader; published `heocr-handwriting-mobile-{f16,q8_0}` aliases (`cstr/heocr-handwriting-mobile-v1.0-GGUF`), `--ocr-engine heocr`; 100-line CER panel norm 0.187 vs v1.4 0.269 ([doc](../../docs/heocr-ocr.md)) | Apache-2.0 |
| **HeOCR CRNN 48 px family** | Conv stem (32/64/128/128/192/192) + 6/8L Transformer + raw CTC logits; greedy CTC + softmax confidence, pointed/fullypointed convention correction head | print/literature 15.28M (31 MB F16, 17 MB Q8_0), modern/table 8.43M (17 MB F16, 10 MB Q8_0), pointed/fullypointed 15.70M (32 MB F16, 19 MB Q8_0) | Hebrew printed lines: old print, modern, literature, pointed (modern/biblical/liturgical conventions) and tables; `--ocr-engine heocr-crnn` (engine 32, `CRISPEMBED_HEOCR_CRNN_OCR`), aliases `heocr-{print,modern,literature,pointed,fullypointed,table}`; 100-line Rivok dev panel modern norm CER 0.0201 (raw 0.0538) ([doc](../../docs/heocr-crnn.md)) | Apache-2.0 |
| **HeOCR page helpers** | UVDocnet (32 filter, 5x5) grid unwarping; 9-conv table detector + 68->240->1 link head | 7.89M (16 MB F16, 8.6 MB Q8_0); 0.22M (0.4 MB F16, 0.34 MB Q8_0) | Page-level helpers, no text: `--flatten-page` (`CRISPEMBED_UVDOC`), `--table-detect` (`CRISPEMBED_HEOCR_TABLE_DET`); published `heocr-flatten-uvdoc-v1.0-GGUF`, `heocr-scan-table-detector-v1.3-GGUF` ([doc](../../docs/heocr-page-helpers.md)) | MIT / Apache-2.0 |
| **PyLaia HOME-Alcar** | 4x conv + 3x BiLSTM + CTC, greedy | 5.36M (10.7 MB F16, 5.8 MB Q8_0) | Medieval Latin handwritten lines (Himanis + HOME-Alcar); PyTorch stage parity, published `pylaia-home-alcar-{f16,q8_0}` aliases (`cstr/pylaia-home-alcar-GGUF`), `--ocr-engine pylaia` ([doc](../../docs/pylaia-ocr.md)) | MIT |
| **Muharaf Arabic handwriting** | CNN + attention height pooling + 4L Transformer + CTC | 4.25M (10.5 MB F16, 7.4 MB Q8_0) | Arabic handwritten manuscript lines, greedy CTC, CPU-friendly; published `muharaf-arabic-ocr-{f16,q8_0}` aliases (`cstr/muharaf-arabic-ocr-GGUF`), `--ocr-engine muharaf` ([doc](../../docs/muharaf-ocr.md)) | MIT |
| **TrOCR medieval** | ViT-B encoder + 12L TrOCR decoder (encoder-decoder) | 334M (669 MB F16, 418 MB Q8_0) | Medieval Latin/French/Spanish handwritten lines (base, print, textualis fine-tunes of `medieval-data/trocr-medieval-*`, CATMuS/medieval test CER 0.18/0.085/0.13 on 60-line subsets); published `trocr-medieval-{base,print,textualis}-{f16,q8_0}` aliases (`cstr/trocr-medieval-*-GGUF`) ([doc](../../docs/trocr-medieval.md)) | MIT |
| **EasyOCR** | VGG/ResNet + BiLSTM + CTC | 16 MB | General doc pipeline, EasyOCR-compatible output | Apache-2.0 |
| **PARSeq** | ViT + Transformer | 24M | Scene text (SOTA, ECCV'22) | Apache-2.0 |
| **DBNet + TrOCR** | ResNet-18+FPNC → DeiT+Transformer | 7+63M | General doc pipeline (~200ms/region) | MIT / Apache-2.0 |
| **Tesseract-LSTM** | VGSL Conv+LSTM+CTC | <2 MB | 12 languages, tiny GGUFs | Apache-2.0 |
| **PP-FormulaNet-L** | SAM-ViT + MBart | 181M | Printed math (best) | Apache-2.0 |
| **MixTeX** | Swin-Tiny + RoBERTa | 86M | CN+EN LaTeX | Apache-2.0 |
| **Texo-Distill** | HGNetv2 + MBart | 20M | Printed math (small) | AGPL-3.0 |
| **PosFormer / BTTR / HMER** | DenseNet + Transformer/GRU | 6–7M | Handwritten math (CROHME) | CC-BY-NC-SA-3.0 |
| **SMT** | ConvNext + Transformer | 21M | Printed music (systems) → bekern (96.3% GrandStaff) | MIT |
| **SMT++ full-page** | ConvNext + Transformer | 11M | Whole pianoform *page* → bekern (no segmentation) | MIT |
| **Polyphonic-TrOMR** | ResNetV2+ViT + 4-head decoder | ~22M | Printed music photos → symbolic | Apache-2.0 |
| **Flova/omr_transformer** | DonutSwin + mBART-4L | 143M | Handwritten/whiteboard music → LilyPond | Apache-2.0 |
| **Transcoda-59M** | ConvNeXt-V2 + 8L RoPE cross-attn | 59M | Zero-shot full-page score → Humdrum `**kern` | [CC BY-NC 4.0 for the GGUF](https://huggingface.co/cstr/transcoda-omr-GGUF/blob/5f4c34c2aff379de5c9121874c626a59598f948d/README.md) |
| **GOT-OCR2** | SAM ViT-B + Qwen1.5-0.5B | 0.7B | Doc OCR (text+LaTeX+tables); `got-ocr2` / `got-ocr2-f16` (F16-r2, token-exact vs the original pipeline) / `got-ocr2-q8_0-experimental` / `got-ocr2-q8-q4k-mix-experimental` (gold-corpus CER on par with F16, not token-exact) / `got-ocr2-q4_k-experimental` (superseded); needs `CRISPEMBED_ACCEPT_TONGYI_QIANWEN_LICENSE=1` | Tongyi Qianwen Research (non-commercial) |
| **PaddleOCR-VL 1.8** | NaViT/SigLIP + ERNIE-4.5 | 0.9B | Full pages. The `paddleocr-vl-1.8` F16 download is 2.39 GB and matched the original on five fixtures | Apache-2.0 |
| **GLM-OCR** | CogViT + GLM-0.5B | 0.9B | Clean-page doc OCR (8 langs); shared panel mean 1.85% CER, exact English prose/table; forms/degraded scans remain experimental-only | MIT |
| **InternVL2 / 2.5** | InternViT + Qwen2/InternLM2.5 | 0.9–2.1B | Experimental page OCR. The 1B alias uses Q8_0 | MIT |
| **Qwen2.5-VL / Qwen3-VL** | ViT (+DeepStack) + Qwen LLM | 2.4–3.6B | Prompt-driven OCR. Qwen3-VL-2B Q4_K exceeded 3% CER on forms, degraded scans and the table | [Varies by checkpoint](model-terms.md#model-licenses). The 2.5-VL-3B loader requires Qwen Research acceptance |
| **[TeleOCR (experimental CPU)](../../docs/teleocr.md)** | Windowed ViT + QK-normalized Qwen decoder | 1.26B | Default-off (`CRISPEMBED_TELEOCR=1` + `CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE=1`); `teleocr-f16` / `-q8_0` / `-q4_k-m` / `-q4_k-mix` | Qwen Research (non-commercial, vision tower lineage); see [provenance](../../docs/teleocr-license.md) |
| **[MinerU2.5-Pro-2604 (experimental)](../../docs/mineru25-pro.md)** | Qwen2-VL graph | 1.2B | Document parsing; `CRISPEMBED_MINERU25_PRO=1`; `mineru25-pro-f16` / `-q8_0` / `-q4_k-mix`; token-exact vs the original on the 8-case protocol | Apache-2.0 |
| **[OXR-1.0 (experimental)](../../docs/oxr.md)** | SigLIP2-NaViT + Qwen3 | — | Document OCR + native D-FINE layout; `CRISPEMBED_OXR=1` + `CRISPEMBED_ACCEPT_OXR_LICENSE=1`, download with `--accept-license oxr`; `oxr-1.0-f16` / `-q8_0` / `-q4_k-head`, `oxr-1.0-dfine-layout` | OXR License (extra terms) |
| **[OvisOCR2 (experimental)](../../docs/ovisocr2.md)** | Qwen3.5-OCR format 2 | 853M | F16 CPU crops up to 1,024 visual patches. Use the [tested settings](../../docs/ovisocr2.md#using-the-qualified-f16-alias) | Apache-2.0 |
| **LightOnOCR-2 1B** | Pixtral ViT + Qwen3 | 1B | Compact clean-page OCR. The `lightonocr` Q4_K download is 622 MB. Long forms may exceed the token limit | Apache-2.0 |
| **DeepSeek-OCR-2 / Unlimited-OCR** | dual ViT + DeepSeek-V2 MoE | 3–3.3B | Full-page doc OCR + layout grounding | Apache-2.0 / MIT |
| **Unlimited-OCR-2 (experimental)** | SAM + CLIP + DeepSeek-V2 MoE, page-2D RoPE + DASH attention | 3B-class | Default-off (`CRISPEMBED_UNLIMITED_OCR2=1`); registry `unlimited-ocr2` (F16) / `unlimited-ocr2-q8` / `unlimited-ocr2-q8_0-experimental` (Q8_0 + F16 shared experts, ≥ 0.97 on CPU and CUDA); F32 vision products by default, automatic F16 fallback when RAM is short (`CRISPEMBED_UNLIMITED_OCR2_LOW_MEMORY`); [spec](../../docs/unlimited-ocr2-inference-spec.md) | MIT |
| **MiniCPM-OCR 1.0 (experimental)** | SigLIP + MiniCPM resampler + Qwen3.5 decoder | 1.3B | Default-off (`CRISPEMBED_MINICPM_OCR=1` + `CRISPEMBED_QWEN35_OCR=1`; Q8_0 also needs `CRISPEMBED_QWEN35_QUANT=1`); registry `minicpm-ocr` (F16) / `minicpm-ocr-q8` (Q8_0); engine 23; graph decoder + F32 vision by default (6.2x the old path, token-identical on 20 real pages), low-memory fallback `CRISPEMBED_MINICPM_OCR_LOW_MEMORY`; [spec](../../docs/minicpm-ocr-inference-spec.md) | Apache-2.0 |
| **jina-ocr-v1** | SAM + CLIP-L + DeepSeek-V2 MoE (Unlimited-OCR engine) | 3.4B (570M active) | Doc OCR → Markdown; text exact vs transformers | CC BY-NC 4.0 |
| **Qari-OCR** | Qwen2-VL-2B + LoRA | 2B | Arabic OCR with diacritics | Apache-2.0 |
| **Kraken PP-OCRv6 lines** | PP-OCRv6 CTC (kraken 7, H=96, 1623 classes, 44 languages) | 0.69M–15.9M (1.7–34.7 MB F16) | Named downloads `kraken-ppocrv6-{tiny,small,medium}`; real handwritten-line benchmark on 40 HOME-Alcar lines (`docs/kraken-ppocrv6.md`); pair with BLLA line finding | Apache-2.0 |
| **Kraken Genizah BLLA** | kraken 7 TorchVGSL BLLA (6 convs + GN(32) + 4 separable BiLSTMs, RGB H=1800, 4 classes) | 1.26M (4.53 MiB F16 mixed / 1.32 MiB Q8_0) | Cairo Genizah baseline/region segmenter via C ABI `crispembed_blla_*` / `test-kraken-blla` (no CLI engine id); exact kraken 7 stage parity on real crops, full-page parity `docs/kraken-genizah-blla.md`; published `cstr/kraken-genizah-blla-GGUF` (F16 + Q8_0) | Apache-2.0 |
| **[Old printed books (convert it yourself)](../../docs/eynollah.md)** | Eynollah text lines + CNN-RNN | 128 MB for both | Fraktur and other historical print, PAGE XML output. 0.7 % character errors on four pages of 1819, Tesseract 8.8 % | CC BY 4.0 |
| **LFM2.5-VL** | SigLIP2 NaFlex 400M + LFM2 hybrid conv/attn 3B | 3.4B | Doc OCR (VLM); needs `CRISPEMBED_ACCEPT_LFM_LICENSE=1` | LFM-1.0 (revenue-capped) |

<a id="document-vlm-qualification-status-20-december-2026"></a>

### Document OCR quality

**PaddleOCR-VL 1.8 F16** had the lowest mean character error rate (CER)
and the lowest worst-page error on the [20 December CPU panel](../../tests/results/vlm-runtime-panel-20261220.json).
For clean English prose and table text, **GLM-OCR Q8_0** also made no
transcription errors. Check table cells and reading order separately.
The scorer strips HTML, decodes entities and normalizes Unicode and whitespace.

Lower CER is better. The mean includes three prose pages (rendered German
and English and a scanned German novel), degraded Fraktur, a historical
form and a synthetic invoice table.

| Model | Mean CER | Worst page | Degraded Fraktur | Historical form | Invoice table |
|---|---:|---:|---:|---:|---:|
| PaddleOCR-VL 1.8 F16 | **0.82%** | **2.27%** | 2.27% | 1.93% | 0% |
| MiniCPM-OCR Q8_0 | 1.29% | 5.15% | 5.15% | 1.74% | 0% |
| MiniCPM-OCR F16 | 1.32% | 5.36% | 5.36% | 1.74% | 0% |
| MinerU2.5-Pro F16 | 1.72% | 4.91% | 4.74% | 4.91% | 0% |
| GLM-OCR Q8_0 | 1.85% | 6.39% | 6.39% | 3.54% | 0% |
| LightOnOCR-2 Q4_K | 7.34% | 28.01% | 13.20% | 28.01% | 0.44% |
| OvisOCR2 F16 | 18.28% | 72.50% | 28.25% | 72.50% | 2.63% |

These are six development pages on a portable CPU build with four threads
and a 1,024-token limit. PaddleOCR-VL 1.8 averaged 121.6 seconds per page.
The [3% target](../../PLAN.md#compact-ocr-support-and-quality-gates) applies
to each document class. A larger independent sample is needed to estimate
accuracy on a new collection.

#### Experimental models

**For full-page OCR, try `paddleocr-vl-1.8` first.** Its F16 model was the
only one below 3% character error on every page of our [six-page CPU comparison](#document-ocr-quality).
For a smaller detector and recognizer that returns text regions, start with
PP-OCRv6. For cropped regions, [OvisOCR2](../../docs/ovisocr2.md) has a tested
F16 CPU configuration. Its accuracy drops sharply when fitting large pages
into the same image budget. [OvisOCR3](../../docs/ovisocr3-parity.md) is a
separate experiment. Its current patch limit excludes all five demo pages
at their original size. A [larger test configuration](../../docs/ovisocr3-parity.md#native-replay-at-4032-patches)
matched Python's text on two real pages and passed 79 of 80 layer checks.
The [full-resolution paper test](../../docs/ovisocr3-parity.md#full-resolution-space-paper)
also matched all 1,679 Python IDs through EOS at 14,628 patches.
Final normalization was the only failed check out of 40. A
[controlled replay](../../docs/ovisocr3-parity.md#isolating-the-last-normalization-on-22-december)
traced the discrepancy to differences already present in its inputs.
Replacing [only the image embeddings](../../docs/ovisocr3-parity.md#visual-rows-and-vision-block-11)
with Python values cleared all 25 decoder checks. Replacing only the text
embeddings left the failure in place. [Vision block 11 controls](../../docs/ovisocr3-parity.md#inside-vision-block-11)
narrowed the discrepancy to the attention calculation on this page.

The [CPU audit by model and precision](../../docs/ocr-portfolio-status.md)
shows which outputs matched original Python runs, where quantization
changed a result and which reference files need replacing. For example,
Qwen3-VL 2B Q8 reproduced the entire short transcript despite missing
55 of 58 strict stage checks. Q4 added ten tokens before the text.
On a [Qwen3-VL 2B Q8 receipt](../../docs/ocr-portfolio-status.md#qwen3-vl-2b),
the default repeated-trigram ban changed `48.04` to `36.04`. Setting
`CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM=0` restored all ten amounts.
Keep the ban for Q4_K, where it prevented a loop on a form.

[FireRed-OCR](../../docs/ocr-portfolio-status.md#firered-ocr) now has a corrected
Q8 file under `firered-ocr` and F16 under `firered-ocr-f16`. Both matched all 752 Python token choices on
five synthetic inputs. Real scans still need testing. Avoid the legacy
`firered-ocr-q4k` weights, which can print numeric IDs instead of text.

The [additional six-page tests](../../docs/ocr-portfolio-status.md#additional-six-page-cpu-results)
show where the short tests miss problems. olmOCR-2 7B Q4_K stayed below
3% character error on four prose pages but reached 20.16% on a form and
42.67% on a table. Granite Vision 3.3 2B struggled even on clean
prose with the old single tile. With the new default image grid,
F16 made just one edit across two prose pages, and the original Q8 and Q4_K read both
exactly. The [Python replay](../../docs/ocr-portfolio-status.md#granite-multi-tile-python-replay)
still found significant Q4_K drift. F16 averaged 7.33% across six pages,
including 39.38% on degraded print. Allow several minutes per page on CPU.

**Granite Vision 3.3 2B** now uses [Q8 with F16 vision and projector](https://huggingface.co/cstr/granite-vision-crispembed-GGUF/tree/1f751fe8a902bf6dd632ed967cfc80dd9114e7f5)
under `granite-vision`. It passed [72/72 stage checks](../../docs/ocr-portfolio-status.md#granite-conversions-with-the-full-processor).
On the [six-page CPU panel](../../docs/ocr-portfolio-status.md#published-granite-q8-page-replay)
Q8 read both clean prose pages exactly but averaged 8.05% error, including
43.92% on degraded German print. Check form numbers manually.
The [original Python model](../../docs/ocr-portfolio-status.md#granite-full-page-python-replay)
made the same census number mistakes as F16. For processor parity use
`CRISPEMBED_GRANITE_TORCH_RESIZE=1`. It matches Python's normalized
pixels but worsened Q8 form layout, so the default retains Pillow rounding.
The smaller `granite-vision-q4k` passed 71/72, missed decoder block 39
and averaged 5.15% error but grouped the form headings together. Both reproduced the
33-token reference. Use `granite-vision-q8-legacy` or `granite-vision-q4k-legacy`
to repeat the earlier comparisons.

**For plain text from Unlimited OCR 2 Q8-sh16**, the
[fast decoder with clean output](../../docs/ocr-portfolio-status.md#unlimited-ocr-2-fast-decoder)
finished all six pages at 3.27% mean character error. The old reference decoder
timed out on every page. Fast decoding is now the CPU Q8-sh16 default. Clean output removes coordinates. Check the
[alias and file table](../../tests/results/ocr-portfolio/coverage.csv) for the
exact weights and available measurements.

**InternVL2.5 2B** averaged 8.21% error with Q8 and 23.26% with the
original Q4_K file using the [same prompt, resize and greedy
decoding settings](../../docs/ocr-portfolio-status.md#internvl25-2b-q8).
The `internvl2-2b` alias now selects Q8. Use `internvl2-2b-q4k-legacy`
for the old file, which repeated text on the form.
The experimental [`internvl2-2b-q4k`](https://huggingface.co/cstr/internvl2.5-2b-crispembed-GGUF/tree/cb71d28e4f57b22468506ff99e11b5193b17891e)
[conversion](../../docs/ocr-portfolio-status.md#internvl25-form-and-invoice-controls)
restoring the vision matrices to F16 brought Q4_K down to 11.36% on
average but worsened both historical German pages. On the invoice,
Markdown separators accounted for 175 of the 177 Q4_K character edits.
All 101 digits matched in order.
For `internvl2-2b-f16` on CPU, exact GELU is now the default. It recovered [326 of 326 cosine checks](../../docs/ocr-portfolio-status.md#internvl25-2b-upstream-stage-replay)
and matched the Python form completion and table prefix. The previous
tanh approximation passed 176.

**PaddleOCR-VL 0.9B and 1.6** now use interpolated positions by default.
Set `CRISPEMBED_PADDLEOCR_VL_INTERP_POS=0` to restore the packing lookup. On the
[same six pages](../../docs/ocr-portfolio-status.md#paddleocr-vl-position-interpolation),
changing position interpolation alone reduced mean character error
from 112.36% to 6.50% for 0.9B Q8 and from 153.44% to 8.61% for Q4_K.
Newer files with the upstream runtime profile already use this setting.

**Check the actual tensor types when choosing a quant.** The original
Granite and TrOCR Q4_K files include Q4_0 vision matrices. Restoring
original F16 weights recovered [the archived encoder or image checks](../../docs/ocr-portfolio-status.md#q4_k-file-contents-and-restoration).
The [TrOCR replay](../../docs/ocr-portfolio-status.md#trocr-isolated-line-replay)
traced two empty outputs to loader refusals. Keep the Q4_K guard enabled.
The TrOCR restoration remains a diagnostic.

Three details matter when choosing a model.

- **Availability.** Some engines require an explicit [environment setting](../../docs/environment-variables.md).
  These include MiniCPM-OCR, OvisOCR2, MinerU2.5-Pro, Unlimited-OCR-2,
  TeleOCR, OXR, MoEdernColBERT, Josev SystemOne and the inpainting engines.
  Check the [model license](model-terms.md#model-licenses) separately.
- **Quality.** The same model can work well on clean prose and miss entire
  fields on forms. Check the [results by document type](#document-ocr-quality)
  and test your own inputs with the same weights and token limit.
- **Precision and hardware.** A smaller GGUF can change the output.
  Check [quantized variants](performance.md#quantized-and-experimental-variants) and
  [backend measurements](#ocr-reference-and-gpu-checks) before switching.

#### Choosing an experimental model

- **Crops and small regions.** Use [OvisOCR2 F16](../../docs/ovisocr2.md) within
  1,024 visual patches. Fitting the form reduced 22,320 patches to 912.
  Crop before recognition or use a full-page model. The quantized Ovis
  variants have yet to pass the same checks.
- **Clean forms and tables.** MiniCPM-OCR performed well on both.
  The Q8_0 alias `minicpm-ocr-q8` needs `CRISPEMBED_QWEN35_QUANT=1`
  in addition to the two [engine settings](commands.md#quick-start).
  [MinerU2.5-Pro](../../docs/mineru25-pro.md) matched the original on eight
  inputs. Run full pages with `--ocr-pipeline --ocr-engine mineru25-pro`:
  the six pages then averaged [0.85% CER, 2.68% at worst](../../tests/results/vlm-followup-20261220.json),
  with a limit of 2,048 tokens.
  Evaluate layout, merged cells and reading order on your documents.
- **Long forms.** LightOnOCR-2 stopped at the token limit. An earlier
  4,096-token run scored 2.85% on the form. Check the end of the output
  for missing rows. On degraded scans try `CRISPEMBED_LIGHTONOCR2_HF_PARITY=1`,
  which prepares the image as the original does: F16 fell
  [from 16.29% to 4.33% CER](../../docs/vlm-gap-closure-20261220.md) on the one page tested. [Unlimited-OCR-2](../../docs/unlimited-ocr2-inference-spec.md)
  also had severe errors on three receipts.
- **Other VLMs.** On the [earlier six-page comparison](../../tests/results/ocr-shared-page-panel-20261217.json),
  Qwen3-VL-2B Q4_K averaged 3.37% CER and [InternVL2-1B Q8_0](../../tests/results/vlm-runtime-defaults-20261217.json) averaged
  11.43%. SmolDocling-256M Q8_0 can repeat text. [TeleOCR](../../docs/teleocr.md)
  and [OXR](../../docs/oxr.md) have additional license conditions.

### OCR reference and GPU checks

We compare the native pipeline with the original Python processor and
decoder, then compare the transcript with ground truth. These checks
answer different questions. Both implementations can reproduce the
same incorrect column order.

| Check | Result and limit |
|---|---|
| [OvisOCR3 Markdown](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50669847394) | Native F16 matched Transformers F32 on both inputs, all 190 generated IDs and both stops. Column order still caused 40.65% CER. A [layer comparison](../../docs/ovisocr3-parity.md#markdown-layer-comparison) passed 40/40 checks on columns and 31/40 on structure. |
| [InternVL2-1B](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50669433168) | All four configurations read the fox image exactly. Only F16 with `CRISPEMBED_INTERNVL2_GELU_ERF=1` cleared 0.995 cosine at all 163 stages. |
| [Qwen2.5-VL-3B Q4_K](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50669436634) | The fox transcript differed by a line break. 18 of 35 stages fell below 0.995 cosine. |
| [PaddleOCR-VL 0.9B Q8_0](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50669434820) | This older export dropped the final five digits on the fox image. [Opt-in settings](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50731297668) restored exact inputs and text. F32 still missed 20 of 54 numerical checks. The 1.8 results use different weights. |
| [Windows RTX A1000](../../HISTORY.md#windows-rtx-a1000-ocr-verification-20-21-december-2026) | CUDA and Vulkan both read the German PP-OCRv6 line and the LightOnOCR-2 fox image exactly. On the receipt, PP-OCRv6 candidate `b8ba93a0e` missed a header on both backends. Axis-aligned boxes recovered the region, but the model read Qty as 2ty. |

See the [regression guide](../../tests/regression/README.md) for the
[reference fixtures](https://huggingface.co/datasets/cstr/crispembed-regression-fixtures/tree/main),
intermediate tensor comparisons and output checks. A skipped reference
comparison leaves numerical accuracy unverified.

### Measured against the engines we port

`tests/ocr_synth_corpus.py` renders 20 fixtures that carry their own exact
ground truth, and `tests/ocr_external_parity.py` runs the native lanes beside
system Tesseract, Python EasyOCR and Python PaddleOCR on the same images.
Character/word error over that corpus:

| engine | kind | CER | WER |
|---|---|--:|--:|
| `crispembed --ocr-engine ppocrv6` | native | **0.0031** | **0.0178** |
| PaddleOCR 2.10 (Python) | external | 0.0185 | 0.1153 |
| Tesseract 5.5.2 (`--psm 6`) | external | 0.0256 | 0.0890 |
| `crispembed --ocr-engine tesseract` | native | 0.0290 | 0.1623 |
| EasyOCR 1.7.2 (Python) | external | 0.0769 | 0.2363 |
| `crispembed --ocr-engine easyocr` | native | 0.0808 | 0.3190 |

Latency for one CLI invocation of the same page, on an idle machine with
`tesseract` measured before and after as a control (0.12/0.15 s):
`tesseract-cli` 0.135 s, `--ocr-engine tesseract` 0.48 s, `--ocr-engine ppocrv6`
1.39 s, `--ocr-engine easyocr` 1.47 s. `tesseract-cli` is the like-for-like
comparison — one subprocess per image, model load included on both sides.

Reproduce with `python tests/ocr_synth_corpus.py --output <dir>` then
`python tests/ocr_external_parity.py --images <dir> --model-dir <gguf dir>`.
The harness also reports latency, in two columns that are deliberately not
comparable: `proc_ms` covers a whole invocation including model load, while
`engine_ms` excludes it. Run it on an **idle** machine — it prints the
`tesseract-cli` arm as a load control, and if that is far above ~150 ms the
timings are measuring contention rather than the engines.

Formula/music engines validated per-stage against their HF references (typically
cos ≥ 0.999, byte-exact greedy decode). VLM engines ingest the full page and
letterbox internally — the pipeline skips scan-cleanup for them.
`CRISPEMBED_MAX_PIXELS` trades resolution for CPU speed on all variable-resolution
VLMs.

### Optical Music Recognition (OMR)

Three permissively-licensed engines, all auto-detected via `--ocr`:

- **SMT** (MIT, `smt-grandstaff`) — printed polyphonic staff systems → bekern.
  Reproduces the reference exactly (per-stage cos = 1.0, 96.3% vs GrandStaff).
- **SMT++ full-page** (MIT, `smt-fp`) — a whole pianoform *page* → bekern in one
  pass, no staff/system segmentation (per-stage cos ≥ 0.9998, byte-exact greedy
  decode vs the HF reference).
- **Polyphonic-TrOMR** (Apache-2.0) — staff photos → rhythm/pitch/lift streams.
  Robust on real photos; byte-exact decode on the reference examples.
- **Flova/omr_transformer** (Apache-2.0) — the only permissive *handwritten*
  music model; whiteboard "simple notes" → LilyPond, byte-exact incl. the native
  no-`transformers` preprocessing path.
- **Transcoda-59M** (CC BY-NC 4.0, `transcoda`) — zero-shot *full-page* score →
  Humdrum `**kern` in one pass. ConvNeXt-V2-Tiny encoder + 8-layer RoPE
  cross-attention decoder; OMR-NED SOTA on real historical scans. Clean-room
  engine (per-stage cos = 1.0, byte-exact greedy decode vs the HF reference).

### Layout, detection & preprocessing

- **Layout detection** — RT-DETRv2 (ResNet-50 + deformable decoder), 17 region
  types. `--layout`, `POST /layout/detect`. Encoder cos = 1.0 vs HF; Q8_0 43 MB.
- **Text detection** — Surya EfficientViT segformer (38M, 91 languages,
  GPU-accelerated), plus a model-free connected-component fallback (0 downloads,
  4 ms/page). `--text-detect`.
- **Scan cleanup** — Tier 1 classical (deskew with dual-detector consensus,
  Otsu/Sauvola binarize, border crop, background whitening, cubic-baseline
  dewarp, 1-bit DWA morphology — 21× faster than float, all reimplemented from
  Leptonica). Tier 2 learned NAFNet denoise. `--cleanup-only` / `--cleanup`.
- **Text super-resolution** — PAN (4× whole-page, 0.5 MB), TBSRN (2× per-line,
  2 MB), NAFNet-SR scaffold; parity cos ≥ 0.9996. Eight SR backbones total (HAT,
  DAT, ESRGAN, SwinIR, TBSRN, SAFMN, Restormer, SCUNet).
- **Experimental inpainting** — MI-GAN CPU/F32 removes masked image regions,
  including burned-in subtitles, with same-size PNG output. Includes overlapping
  native-resolution tiles, optional DBNet text masks and a persistent-model
  directory/TSV batch mode. Opt in with `CRISPEMBED_MIGAN=1`; see the
  [inpainting guide](../../docs/inpainting-cli.md) for model preparation, commands and
  validation limits. Separately gated MI-GAN512, Moebius and PixelHacker
  profiles (shared SDXL VAE) are described in the [engine guide](../../docs/inpainting-engines.md)
  and published as `migan512-*`, `moebius-*`, `pixelhacker-*`, `sdxl-vae-inpaint-*`
  (non-F32 files also need `CRISPEMBED_INPAINT_QUANT=1`; MI-GAN512 Q4_K is below the
  0.94 bar on one street crop). Video: `--inpaint-stream` with temporal consistency
  (`CRISPEMBED_INPAINT_STREAM=1`). DBNet text masks score thin subtitle lines over
  thresholded pixels (`CRISPEMBED_INPAINT_TEXT_MASK_SCORE_UNDILATED=0` restores the old
  scoring). Representative subtitle/video quality is not yet qualified; LaMa is not
  implemented.
- **HeOCR page helpers** — UVDoc page flattening (HeOCR flatten-uvdoc v1.0,
  MIT, `--flatten-page`, `CRISPEMBED_UVDOC=1`) and the HeOCR scan-table
  detector v1.3 + continuation link head (Apache-2.0, `--table-detect`,
  `CRISPEMBED_HEOCR_TABLE_DET=1`). No text output, no engine enum; C ABI,
  CLI, server endpoints (`/preprocess/flatten-page`, `/table/detect`) and
  published `cstr/heocr-{scan-table-detector-v1.3,flatten-uvdoc-v1.0}-GGUF`
  F16/Q8_0 ([doc](../../docs/heocr-page-helpers.md)).
- **PDF DPI profiling** — zero-dependency PDF parser computes effective page DPI
  to auto-select OCR resolution (downsample high-DPI, super-resolve low-DPI).
- **Output formats** — plain text, hOCR, ALTO 3.1 XML, searchable PDF, with
  multi-page accumulation. An **orchestrator** routes by source type
  (screenshot/scan/photo) with accept-gate cascading and VLM fallback.
