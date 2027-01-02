# Page-level end-to-end OCR pipeline evaluation (24-page frozen panel)
This is the first page-level measurement for the Waraqa and HeOCR engines: a real DBNet detector + line recognizer run through `--ocr-pipeline` on frozen whole pages, scored against the page transcription, and compared with the same pages' pre-cropped line-panel receipts. The result is a negative finding for the current page wiring: the detector produces many word/sub-line regions, so sequential page text scoring is dominated by extra/misordered regions even though the line recognizers themselves score well on crops.
## Frozen panel and models
- Manifest: `tests/results/page-pipeline/20270102/manifest.json` (label `page-pipeline-eval-v1`, 24 pages: 12 Arabic from 6 books and 248 GT lines; 12 Hebrew from 2 books and 399 GT lines). All 24 render URLs were SHA-256 verified (`render_verification.checked=24, failed=0`).
- Dataset: proofread Wikisource `Page:` pages (ns=104, quality >= 3) with CC-BY-SA-4.0 transcriptions; scans are public-domain Arabic Wikisource / Seligman Baer; the Agadat file page states no licence, so only URLs/hashes and CC-BY-SA transcriptions are committed (no page images are redistributed here). Excluded pages: 0.
- Models (pinned in the manifest + model_hashes.h): `dbnet-ic15-q8_0` detector (Apache-2.0, cstr/dbnet-ic15-GGUF rev `980de5fa`), `waraqa-v1-f16` (rev `4576dd70`), `heocr-print-v1.1-f16`, `heocr-handwriting-v1.4-f16` (rev `b247c2fe`), and `uvdoc-f16` for the ablation. Binary SHA-256 `b12f12ef5582f0d39ae391927ee8353efbcd0c18cef689a1db2d765769a6ec17` (hosted Colab CPU build of branch `feat/page-pipeline-eval-20270102`).
## Commands
```sh
CRISPEMBED_WARAQA_OCR=1 build/crispembed --ocr-pipeline <page> --ocr-det <dbnet-det.gguf> --ocr-rec <waraqa-v1-f16.gguf> --ocr-engine waraqa --json
CRISPEMBED_WARAQA_OCR=1 build/crispembed --ocr-pipeline <page> --ocr-det <dbnet-det.gguf> --ocr-rec <waraqa-v1-f16.gguf> --ocr-engine waraqa --output-format hocr
CRISPEMBED_HEOCR_CRNN_OCR=1 build/crispembed --ocr-pipeline <page> --ocr-det <dbnet-det.gguf> --ocr-rec <heocr-print-v1.1-f16.gguf> --ocr-engine heocr-crnn --json
CRISPEMBED_HEOCR_OCR=1 build/crispembed --ocr-pipeline <page> --ocr-det <dbnet-det.gguf> --ocr-rec <heocr-handwriting-v1.4-f16.gguf> --ocr-engine heocr --json
CRISPEMBED_UVDOC=1 build/crispembed --flatten-page <uvdoc-f16.gguf> <page> > <flat.png>
```
Every page was run twice (JSON and hOCR); all 24 Arabic/Hebrew pages and the 3 deliberate HeOCR-v1.4 subset pages completed (`ok=true`). This lane also restored the `engine::waraqa` branch in `src/ocr_orchestrator.cpp` (lost in the engine-29 merge), fixing `--ocr-engine waraqa` for the page pipeline.
## Aggregate page results
| Engine | Pages | GT lines | Detected regions | Norm CER micro / macro | Raw CER micro / macro | Norm WER micro | Same-pages line-panel norm CER micro / macro |
|---|---|---|---|---|---|---|---|
| ar-waraqa-f16 | 12 | 248 | 923 | 0.7138 / 0.6986 | 0.7238 / 0.7032 | 0.8992 | 0.0446 / 0.0478 |
| he-heocr-crnn-print-f16 | 12 | 399 | 3159 | 0.6658 / 0.6614 | 0.6817 / 0.6757 | 0.8989 | 0.0177 / 0.0159 |
| he-heocr-handwriting-v14-f16 | 3 | 80 | 656 | 0.7324 / 0.7307 | 0.7386 / 0.7373 | 0.9762 | 0.0177 / 0.0159 |

- Arabic Waraqa: 923 regions for 248 GT lines (675 extra_regions), norm CER 0.7138 vs 0.0446 on the same pages' frozen line crops (248 lines).
- Hebrew CRNN print: 3159 regions for 399 GT lines (2760 extra_regions), norm CER 0.6658 vs 0.0177 on the 80-line held-out crop subset.
- HeOCR v1.4 handwriting: 656 regions for 80 GT lines on 3 pages, norm CER 0.7324 (no line-panel receipt on those pages).
- Missing-line lower bound is 0 on every page (the over-detection leaves no GT line without a nearby box), but page-level text order/content comparison fails because detectors emit word/sub-line boxes and reading order is not reconstructed to GT line sequences. This is a segmentation/reading-order gap, not a recognition-accuracy contradiction.
## UVDoc flattening ablation
Bounded two-page chainability check (`uvdoc-flatten-ablation.json`): `--flatten-page` returned rc 0 on both pages (`ar-v2-rum-p071` 2.94 s, `ar-v1-riyad-p034` 4.44 s), and the chained `--ocr-pipeline ... --ocr-engine waraqa` returned the same region counts (119 and 48) with flat PNG SHA-256 hashes recorded. This tests CLI chaining and output; it is not a CER improvement claim.
## Receipts
- `tests/results/page-pipeline/20270102/manifest.json`
- `page-cer-ar-waraqa-f16.json` + `predictions-ar-waraqa-f16.json`
- `page-cer-he-heocr-crnn-print-f16.json` + `predictions-he-heocr-crnn-print-f16.json`
- `page-cer-he-heocr-handwriting-v14-f16.json` + `predictions-he-heocr-handwriting-v14-f16.json`
- `uvdoc-flatten-ablation.json`
- `summary.json`
## Limits
- Small frozen panel (24 pages, 2 Hebrew books, 60 lines for the HeOCR-v1.4 subset); not a full-book or held-out TEST evaluation, and no quality claim beyond this set.
- Page transcriptions are Wikisource proofread text; line breaks and some orthography/whitespace differ from the printed page, and the sequential page-level CER treats page text as one string, so line order differences add edits.
- Detector over-segmentation is measured only through the CLI JSON/hOCR result count; raw DBNet box counts are not separately exposed and word-level crop recognition can add duplicate/noisy text. No line-merging/reading-order postprocessing was implemented in this lane.
- UVDoc ablation covers only 2 pages and does not score CER; table-detector chaining and WASM/browser page rendering were not evaluated. Hosted runs used Colab CPU; timings are process wall clock on that VM (~10–25 s per Arabic/Hebrew CRNN page, ~170–250 s per HeOCR v1.4 page).
- The Agadat scan file page has no explicit licence; no images are redistributed, only URLs/hashes and CC-BY-SA Wikisource text.
