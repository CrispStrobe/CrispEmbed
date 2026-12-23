# Reading order: rule, predictions and holdouts fixed before scoring

Written 22 December 2026, before the rule or its author read a box from any page below.
`rule.py` SHA-256: `28b4c422df934092cfe42e592b140de7a0121aab046cf1938a3e9096e0fc4020`. No constant changes after this
commit. If a prediction fails, the failure is reported and the rule stays as it is.

## What was already known

This is not a blind test on the two-column pages. The author knew the following:

- `commons_test_ocr_document` and `columns` have two columns, and their gold text.
- The hand-made left-half-first sort takes the large page from 1867 to 289 edits, gate on.
- A comment in `src/ocr_orchestrator.cpp` gives the large page's gutter as 0.055 of its width.
- The form's labels read its left column first; the row order inverts 84 pairs there.

So these pages are development pages. Only the holdouts below test the rule on unseen layouts.

## Reasons for the constants

| Constant | Reason |
|---|---|
| Corridor 1.0 box heights | A word space is about a quarter of the type size, so it cannot open a corridor |
| 4 rows on each side | Leaves out short address or signature pairs, and the three-line synthetic pages |
| Unbroken run of 5 box heights | About 15 characters: longer than a price, quantity or date, shorter than a line of prose |
| Overlap 0.5 | Columns stand beside each other. Same share as the repository's ink balance test |

## Orders compared, always on identical boxes and text

| Name | Kind |
|---|---|
| `rows` | Current pipeline order |
| `rule` | Blind algorithm, boxes only |
| `marker` | Blind algorithm: the constants and steps of `column_cut` in `src/marker_document.cpp`, applied to word boxes although it was built for paragraphs |
| `left_half_first` | **Manual control, not an algorithm.** A person chose it after seeing the large page. It is applied to every page to show what it does elsewhere |

## Frozen pages

29 pages, gate off and on, without cleanup and on the command line. Measure: page edits as in
`gate_score.py`, only the order of the regions differs.

1. Large page, gate on: the rule lowers the edits.
2. Large page, gate off: uncertain. Three quarters of the words are missing, so runs may be too short.
3. `columns`: the rule lowers the edits, gate on.
4. Unchanged order: both receipts, the invoice, the 20 synthetic pages, `field_report`,
   `accented_dispatch`, `structure`, and the form. On the form this keeps the known error.

## Holdouts, not opened yet

1. **15 CORD receipts** in `docs/ocr-gold-corpus-v1.json`: hand-drawn cell and block boxes. The gold
   order is by rows, so it favours the row order by construction. Prediction: unchanged on all 15.
2. **Wikisource pages** in the same file with a box for every block. Words are simulated: the gold
   text of each block fills its real box. Line pitch p, box height 0.8 p, character width 0.4 p, and p
   is the largest value at which the wrapped text fits. Table cells fill an even grid. The truth is the gold
   block order. This tests real layouts, not OCR. Prediction: fewer inverted pairs in total than `rows`, and
   more on no single-column page.
3. **Marker PDFs** in `tests/results/marker/upstream-model-free-attempt-2/`: real text line boxes.
   Prediction: `multicolumn` improves; the others are unchanged.

## What refutes the rule

Any receipt, invoice, table or single-column page whose order gets worse. One such page is enough to
keep the rule out of a default. Expected failures, drawn in `layouts.py`: a table with two
columns of long text, and a short left-aligned footer below two columns.
