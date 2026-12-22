# DET-01 reading order: columns from box geometry alone

22 December 2026. Offline work on boxes and text that were already captured. No model ran and no
runtime code changed.

**A rule that sees only boxes repairs both two-column pages, but it also takes a real table for
columns. By the criterion fixed beforehand it is refuted and should not become a default.**
Boxes alone do not separate a table with two columns of long text from two columns of prose. The
next step is to capture table regions; the collector for that is here.

## Results

Edits on 29 frozen pages, 8529 characters. Boxes and text are identical in each row; only the
order differs.

| Boxes from | Score gate | Current row order | Rule (blind) | Marker cut (blind) | Left half first (**manual**) |
|---|---|---:|---:|---:|---:|
| Pipeline, no cleanup | off | 3759 | 3759 | 5247 | 4901 |
| Pipeline, no cleanup | on | 3255 | **1111** | 4584 | 3201 |
| Command line | off | 3951 | 3951 | 5344 | 5248 |
| Command line | on | 3312 | **1162** | 4313 | 3249 |

- **Two pages make the whole difference.** With the gate on, the large page goes from 2323 to 289
  edits and `columns` from 130 to 20 (command line: 2331 to 288, 133 to 26). The other 27 pages
  keep their exact order.
- **With the gate off the rule changes nothing.** Too many words are missing on the large page for
  lines to look like prose: the median unbroken run on the left is 3.7 box heights and the rule asks for 5.
- **Left half first is not an algorithm.** A person chose it after seeing the large page. On the two
  column pages, gate on, the rule finds the same order by itself. On most other pages the manual
  order does harm: 58 to 264 edits on the labelled receipt.
- **The Marker cut** is `column_cut` from `src/marker_document.cpp`, built for paragraphs. On word
  boxes it splits receipts and short pages. This says nothing about its use inside Marker.

Inverted pairs on the holdouts:

| Holdout | Pages | Row order | Rule | Rule: better, equal, worse |
|---|---:|---:|---:|---|
| CORD receipts, drawn boxes | 15 | 28 | 28 | 0, 15, 0 |
| Wikisource, every block boxed, simulated words | 17 | 78174 | 54852 | 1, 15, **1** |
| Extension: Wikisource, some blocks without a box | 23 | 297339 | 90049 | 3, 18, **2** |
| Marker PDF text lines | 9 | 7 | 1 | 1, 8, 0 |

The three pages that got worse:

| Page | Inverted pairs | Cause |
|---|---:|---|
| `en-2col-eb1911-v25-5` | 730 → 14491 | A table of contributors and their articles. Of the 464 boxes read as columns, 444 lie in the labelled table |
| `fr-table-tableau-france-2` (extension) | 18 → 610 | A table of volumes and titles; 112 of 114 boxes |
| `en-catalogue-library-11` (extension) | 1004 → 2894 | Not reliable evidence. About 600 characters of dot leaders were squeezed into boxes drawn around the words, so the simulated type is far too small |

[`SUMMARY.md`](SUMMARY.md) lists every page and [`report.json`](report.json) all values.

## Predictions

Rule, constants and predictions were committed in `dd78086f5` before any real page was scored.
The constants have not changed since; a test compares the file's hash.

| Prediction | Result |
|---|---|
| Large page and `columns` improve, gate on | Held |
| Large page, gate off: uncertain | No change |
| Receipts, invoice, form, synthetic and other pages unchanged | Held |
| CORD unchanged on all 15 | Held |
| Wikisource: fewer inversions in total, no single-column page worse | Held on the registered 17 pages |
| Marker: only `multicolumn` changes, and improves | Held |
| Refuted if any receipt, invoice, table or single-column page gets worse | **Refuted** by `en-2col-eb1911-v25-5`, which is tagged multi-column but is a table |

The preregistration names a table with two columns of long text as an expected failure.

Corrections and additions:

- The preregistration says the manual sort takes the large page "from 1867 to 289 edits, gate on".
  Wrong: 1867 is the manual sort with the gate off, 289 with it on. The row order gives 2268 and 2323.
- The extension was chosen after seeing which blocks have boxes and before scoring, but it is not
  in the preregistration.
- The first run gave the Marker cut and the manual order the width of the original page for
  command-line boxes, which refer to the cleaned page. The fix moved the manual totals by 3 and 4
  edits. The rule uses no width.
- The count of boxes in labelled tables was added after the first run, for diagnosis only.

## Limitations

- Both column pages among the 29 were known before the rule was written. They are not blind evidence.
- The holdouts test order, not OCR. The Wikisource words are simulated from block boxes, with no
  skew, noise or missing words. Some labelled blocks overlap both columns, which adds inversions to
  every order. Two of the 42 pages have no boxes and are left out.
- The labelled order of the CORD receipts runs by rows, which favours the row order.
- Marker joins table rows into one line box, so its table page cannot test this failure.
- Edits also depend on recognition. The 289 edits left on the large page are not all order errors.
- The form keeps its known order error; the rule does not address it.

## Missing capture fields

| Field | Why | State |
|---|---|---|
| Layout regions with label, confidence and box | To keep table rows together | In the review JSON when a layout model is configured. Our runs had none and did not save the field |
| `coordinates_valid_for_input` | Layout boxes refer to the input page, text boxes to the cleaned page | False in every captured command-line run, because that route always cleans the page |
| `reading_order` and page sizes | To compare with the order in use | In the review JSON, only partly saved |

[`collect.py`](collect.py) keeps these fields from one review JSON. It returns `in_table: null` when
the two sets of boxes cannot be compared, and an empty list when no table was found. It is
tested on made-up reviews only; no real review with layout regions exists here.

## Commands

From this folder, Python 3 standard library, one thread, about 20 seconds in total:

```bash
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
python3 test_rule.py        # 4 tests: 19 drawn layouts, ties, crossing headings, controls
python3 test_score.py       # 9 tests: evaluator, agreement with earlier reports, collector
python3 score.py --check    # report.json and SUMMARY.md are current
python3 collect.py REVIEW.json > PAGE.json
```

Inputs, all read only: `../gate_pages.json`, `../hosted/gate-capture.json`,
`../hosted/followup-capture.json`, `docs/ocr-gold-corpus-v1.json`, `tests/fixtures/marker/expected.json`
and `tests/results/marker/upstream-model-free-attempt-2/`.

## Next step

One hosted run, gate on, through the C API with cleanup off and a layout model configured, saved
with `collect.py`. Pages: the 29 frozen ones, the two tables above, and new two-column pages and
tables. Before it runs, register one change: rows with a box in a detected table are never read as
columns. **Refuted if** the layout model misses the contributor table or if any table, receipt or
single-column page gets worse.

Whether the layout model finds tables without ruled lines is unknown. Until then the row order
should stay, and gains on two-column pages should not be credited to the score gate alone.
