# Splitting a page stack into documents

Finds where each document starts in one ordered stack of pages, such as a
morning's mail scanned into a single PDF. This is a native port of
[PageCleave](https://github.com/arbazsiddiqui/pagecleave) 1.0.2 (Apache-2.0):
401 text and layout features per page join and 300 gradient-boosted trees in a
1.3 MB model. It runs on the CPU without Python, and never contacts the network
except to download the model when you ask for it by name.

```bash
crispembed --auto-download --doc-split pagecleave --doc-text pages.txt \
  --doc-page p1.png --doc-page p2.png --doc-page p3.png
```

```
1-2	1.0000
3-3	0.9763
```

Each line is a document: first and last page, and the probability that its first
page starts a document.

## Input

Every page has two inputs:

- **Text**, one line per newline. The model was trained on Tesseract text; PDF
  text layers and other OCR engines work too.
- **Image**, at any size. It is reduced to a 224 x 224 grey square. The model was
  trained on pages rendered at 150 dpi.

Images are optional, but text alone is much less accurate: upstream reports F1
0.69 against 0.95 on its development set. Blank pages need an empty text.

Results depend on the whole stack, so split all pages in one call. `cut` is the
probability at which a page starts a new document. It is 0.48 in the model; a
lower value finds more documents.

## Interfaces

| Interface | Standalone | OCR pipeline step | PDF through Marker |
|---|---|---|---|
| CLI | `--doc-split M --doc-text F --doc-page IMG` | `--doc-split M --ocr-pipeline IMG` per page | `crispembed-marker in.pdf --output out.md --doc-split M` |
| C | `crispembed_doc_split_*` | `crispembed_ocr_pipeline_set_doc_split`, `_documents`, `_reset_pages` | `crispembed_marker_split_documents` |
| Python | `CrispDocSplit` | `CrispOcrOrchestrator.set_doc_split`, `documents`, `reset_pages` | `CrispMarker.split_documents` |
| Rust | `DocSplitter` | `CrispOcrPipeline::set_doc_split`, `documents`, `reset_pages` | `Marker::split_documents` |
| Dart | `CrispDocSplit` | `CrispOcrOrchestrator.setDocSplit`, `documents`, `resetPages` | `CrispMarker.splitDocuments` |
| HTTP | `POST /doc/split` with `texts` | `POST /doc/split` with `images` only | not available |
| Browser | `CrispEmbedDocSplitter` | `CrispEmbedOCRPipeline.setDocSplit`, `documents`, `resetPages` | not available |

The model argument is the upstream `tiny.json` or a GGUF made by
`models/convert-pagecleave-to-gguf.py`. The `crispembed` CLI, the server, Python
and Rust also accept the registry name `pagecleave`.

### In the OCR pipeline

The step is off until you set a model. After that, every successful run also
records its page. Run one stack in page order, ask for the documents, and reset
before the next stack:

```python
from crispembed import CrispOcrOrchestrator

ocr = CrispOcrOrchestrator("surya-det", "qwen3vl-2b")
ocr.set_doc_split("pagecleave")
for page in pages:
    ocr.run(page)
for doc in ocr.documents():
    print(doc.first_page, doc.last_page, doc.start_probability)
ocr.reset_pages()
```

Page numbers count successful runs, starting at 1. If a page fails, retry it or
reset the stack. A long stack costs 50 kB per page plus its text.

The CLI does the same when `--ocr-pipeline` is repeated. It prints each
document's text under a heading, or everything as JSON with `--json`.

### PDFs through Marker

`split_documents` works on the PDF that Marker converted last. It takes the text
from the conversion and renders the pages again at 150 dpi, so the original file
must still be readable. Page numbers refer to the original PDF, also when only a
page range was converted. `crispembed-marker --doc-split` writes the result as
`documents` in the metadata file.

### HTTP

```bash
crispembed-server --doc-split pagecleave --image-root /srv/scans
```

```bash
curl http://localhost:8080/doc/split -H 'Content-Type: application/json' \
  -d '{"images": ["/srv/scans/1.png", "/srv/scans/2.png"], "texts": ["...", "..."]}'
```

The response has `documents` and one probability per page. Without `texts`, the
server reads every page with its OCR pipeline (`--ocr-pipeline`) and returns the
`texts` too. `cut` is optional.

## Switching it off

`CRISPEMBED_DOC_SPLIT=0` disables splitting on every surface: loading a model
then fails with that reason. Nothing splits documents unless you ask for it.

## Agreement with upstream

`tests/test_pagecleave.cpp` compares the port with reference values from the
upstream Python package (`tools/dump_pagecleave_reference.py`). On 1,204 page
joins, every feature value is equal and the probabilities differ by at most
1.1e-16.

Two differences are known:

- Upstream's regular expressions use Python's Unicode tables. Characters added in
  Unicode 15 may be classified differently here. None occurred in the panel.
- Upstream sends one request on first use to count installs. The port does not.

Upstream reports F1 0.929 over 15 languages and 0.947 on English for document
starts. Those figures have not been reproduced with this port.
