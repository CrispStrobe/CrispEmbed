# Table regions and column order: protocol fixed before any run

Written 22 December 2026, before the layout model saw any page here and before any text box existed
for the Wikisource pages. [`pages.json`](pages.json) holds every page with its hash, licence, role, size and
gold table boxes, and the SHA-256 of the rule, the corpus and the model. After this commit neither the rule, the
roles, the threshold nor the failure criterion changes. A failed prediction is reported as failed.

## The one change under test

[`order/README.md`](../order/README.md) proposed it: **rows with a box in a detected table are never read as columns.**
[`table_rule.py`](table_rule.py) adds only that to `order/rule.py`: such a row ends a band, like a heading.

- A detected table is a region with canonical label `table` at the runtime's default threshold, 0.3.
- A box is in a table if its centre is in the region, as in `order/collect.py`.
- `form`, `key_value_region`, `document_index` and lower scores do not count. They are recorded only.

## Runs

One hosted CPU job, four threads. All pages go through `crispembed_ocr_pipeline_*` with DBNet f16, TrOCR
small printed f16 and docling-layout-heron f32. `CRISPEMBED_OCR_DET_SCORE_UNDILATED=1`, no cleanup, no
router, no super-resolution, no table or formula routing, no acceptance limits. One process per page.

1. Layout only, all 47 pages, threshold 0.05, twice each: time, repeatability, scores just below 0.3.
2. Detector boxes with the gate on, eight pages whose script or gold text rules out text scoring.
3. Pipeline with layout: the two counterexamples, small tables, the independent two-column and single-column
   pages, the 29 frozen pages, then the two long table controls.
4. Pipeline without layout on `simple_form`, `columns` and `structure`: does layout change boxes or text, and
   what does it cost in time and memory?

A page whose bytes do not match its hash is blocked, not replaced. If a counterexample is blocked, the job
stops before it builds anything. A page that does not fit in the time is missing, not estimated.

## Evidence kinds, never added together

| Kind | Boxes | Text | Layout |
|---|---|---|---|
| Captured | pipeline | recognizer | pipeline |
| Captured boxes | detector | none | layout model |
| Simulated | gold words filled into block boxes, as in `order/score.py` | gold | layout model |

## Measures

Orders compared on identical boxes and text: `rows` (pipeline), `rule` (boxes only), `table_rule`.

- **Edits**: page edits against the gold text, as in `gate_score.py`.
- **Word inversions**: words of three or more letters or digits that occur exactly once in the gold text and
  once in the output. Count the pairs in the wrong order. The set of words does not depend on the order tested.
- **Block inversions**, captured boxes only: pairs of boxes in different gold blocks in the wrong order. A box in
  no block or in several is left out and counted.
- **Table coverage**: share of text boxes in the gold table box that are also in a detected table. Missed: below
  0.5. Partial: below 0.9. Boxes in detected tables outside the gold table are counted as false.

## What refutes the change

Any one of these:

1. The contributor table, `en-2col-eb1911-v25-5`, is missed.
2. On any captured page with role table, counterexample, receipt, invoice, form or single column,
   `table_rule` has more edits or more word inversions than `rows`.
3. The same with block inversions on a captured-boxes page with role table.

Simulated results are reported but cannot refute or confirm. If nothing above happens, the change is *not
refuted* on these pages. It is useful only if `table_rule` also keeps the gain on two-column pages.
Missing pages leave the result incomplete.

## Negative controls

1. No table boxes: identical to `rule` on every page. Every box in a table: identical to `rows`.
2. Layout of another page: each page gets the regions of the next page in `pages.json` that has a table, scaled
   to its size. If this protects the counterexamples as well as their own layout does, the regions are not the reason.
3. Gold table boxes instead of detected ones. This separates layout misses from errors of the rule.
4. The runtime's reading order equals `rows`, and boxes and text on frozen pages equal the earlier capture.

## Predictions

1. The contributor table is found. Uncertain: it has braces but no ruled lines.
2. The French price list, `fr-table-tableau-france-2`, is missed, because it looks like a list with dot leaders.
   If real boxes also show two columns there, the change is refuted.
3. `columns` and `commons_test_ocr_document` keep the gain of the rule: 289 edits on the large page.
4. Receipts, the invoice, the form and the 20 synthetic pages keep the pipeline's order.
5. `en-2col-eb1911-v04-246` stays in row order under both rules, because figures interrupt its columns.
6. Layout changes no box and no text. It adds less than 10 s and less than 500 MB per page.

## Known limits

- A table inside one column of a two-column page also breaks the rows of the column beside it.
- The two counterexamples were found by simulation. The rule may not fail on their real boxes. Then the run
  says nothing about the change on that page, and this is reported.
- Gold table boxes come from Tesseract words aligned with Wikisource text. Their edges are approximate.
