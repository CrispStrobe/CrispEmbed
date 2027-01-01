# Old printed books with Eynollah's models

Two models of [Eynollah](https://github.com/qurator-spk/eynollah) (Staatsbibliothek zu
Berlin) read Fraktur and other historical print: one outlines the text lines of a page,
the other reads each line. CrispEmbed runs both without Python. On four pages of 1819
they made 0.7 % character errors, where Tesseract's `deu_latf` made 8.8 %
([measurements](../tests/results/htr/eynollah/README.md)).

## Convert the models

There is no download by name yet. Get the models from
[Zenodo](https://zenodo.org/records/21381102) (CC BY 4.0) and convert them:

```bash
python models/convert-eynollah-to-gguf.py --input modelens_textline_0_1__2_4_16092024.onnx --output textline.gguf
python models/convert-eynollah-to-gguf.py --input model_eynollah_ocr_cnnrnn_20250930 --output ocr.gguf  # needs tensorflow
```

They take 74 and 54 MB.

## Read a page

```bash
crispembed --ocr-pipeline page.png --ocr-engine eynollah --ocr-det textline.gguf --ocr-rec ocr.gguf
```

Add `--output-format page` for PAGE XML with regions, reading order, line outlines,
baselines, text and confidence. OCR-D and Kraken read these files. In an OCR-D
workflow, use the [processor](../tools/ocrd/README.md). From C, use engine `CRISPEMBED_OCR_ENGINE_EYNOLLAH` and
`crispembed_ocr_pipeline_page_xml()`.

To read lines one by one, for example after correcting their outlines, use
`eynollah_seg_lines()` for lines and regions in reading order, then
`eynollah_ocr_set_page()`, `eynollah_ocr_line()` and `eynollah_ocr_baseline_path()`
([`eynollah_seg.h`](../src/eynollah_seg.h), [`eynollah_ocr.h`](../src/eynollah_ocr.h)).
CrispFolio reads pages this way.

- The page is read as scanned, without cleanup.
- The number of columns is estimated from the line widths. Set
  `CRISPEMBED_EYNOLLAH_COLUMNS` to 1–6 if it is wrong.
- Text of a facing page at the edge of the scan is read too. Crop it first.
- The models keep historical letters such as `ſ` and `uͤ`.
- A book page of 32 lines takes 14 seconds with four threads. Peak memory is 1.3 GB.
