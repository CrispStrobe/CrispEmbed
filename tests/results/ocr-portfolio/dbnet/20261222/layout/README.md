# DET-01 table regions: result and handoff

22 December 2026. One private CPU run, all 47 pages, nothing blocked, skipped or retried. The capture used the original runtime.

**The table rule is refuted as registered, but the cause is a runtime defect: layout regions come back in
the wrong place on every page that is not 640 pixels wide and high.** With the regions put back, the
contributor table is found completely and no guarded page gets worse. That correction was made after the
result was known, so it does not reverse the verdict. The row order stays the default.

## The defect

`detect()` returns boxes in page pixels (`src/layout_detect.cpp:2337`). `heron_detect_rgb()` then divides them
by 640 / page size again (`:2406-2416`). On a page 1920 wide every x is three times too large.

- It has been there since the port of June 2026. The capture predates the fix in `c7beb95f6`.
- Every caller of `detect_file` with this model gets these boxes: C API, bindings, `--layout`, server and the
  pipeline. The pipeline also crops tables and formulas with them when that routing is on; not tested here.
- The two layout test programs only print the final boxes and do not check them, so they did not show it. The OXR model has its own path.
- Labels, scores, detected text boxes and recognized text are unaffected in this run.

| Regions of score 0.3 or more | On the page | Text boxes inside a region |
|---|---:|---:|
| As captured | 278 of 762 | 1396 of 3343 |
| Corrected | 732 of 762 | 3336 of 3343 |

The correction is the inverse of that division and nothing is fitted. The 30 regions still off the page overshoot
its edge by more than 2 %. On four pages the corrected boxes were also checked by eye against the scan.

## Results

| | Registered | Corrected, **post hoc** |
|---|---|---|
| Contributor table | **missed**, 76 of 171 boxes | found, 171 of 171 |
| Guarded pages worse with the table rule | none | none |
| Criterion | **refuted** | not refuted |
| Edits on 39 captured pages: rows, rule, table rule | 8531, 6394, 6392 | 8531, 6394, 6392 |

- **The gain comes from two pages:** the large page goes from 2323 to 289 edits and `columns` from 130 to 20.
  Both were known before the rule was written. New two-column pages do not confirm it: `en-2col-eb1911-v04-246`
  goes from 2582 to 2587 edits, and on two of the three captured `gartenlaube` pages block inversions fall by
  less than 0.3 %; the third does not change. Many boxes there lie in no single gold block and are left out.
- **The harm is small on real boxes.** On the contributor table the plain rule costs 2 edits, not the disaster of the
  simulation (730 to 14491 inversions). Recognition is poor there, 1870 edits on 3187 characters, so this page
  is weak evidence for the table rule. The French list keeps its order on real boxes.
- **The model does not call every table a table.** Corrected, three of the nine pages with a gold table are found, one
  is mostly missed (10 of 31 boxes) and five have no table region. Three of those five are called
  `document_index`, with scores from 0.78 to 0.98. A threshold of 0.05 adds only `columns`, which is no table.
- **In the simulation that gap still hurts:** the French list goes from 18 to 610 inversions and the library
  catalogue from 1004 to 2894, with or without the table rule.
- **Cost:** 3.3 to 3.7 s per page for layout alone on 47 pages. Peak memory rises by 468 to 498 MiB on the three small
  pages that were compared; larger pages were not. The highest peak of a whole pipeline run was 5.3 GiB.

[`SUMMARY.md`](SUMMARY.md) is the registered table, [`CORRECTED.md`](CORRECTED.md) the post hoc one.
Captured boxes with text, captured boxes without text and simulated boxes are never added together.

## Predictions

| | Result |
|---|---|
| 1. Contributor table found | Failed as captured; found after correction |
| 2. French list missed | Held. Its real boxes show no two columns |
| 3. The large page and `columns` keep the gain | Held |
| 4. Receipts, invoice, form and synthetic pages keep their order | Held |
| 5. `en-2col-eb1911-v04-246` stays in row order | **Failed**: both rules reorder it |
| 6. Layout changes no box or text, adds under 10 s and 500 MB | Text and boxes held on all 29 frozen pages, time on the three compared. Memory is at the limit: `structure` adds 498 MiB, which is 522 MB |

## Controls

- No table boxes gives the plain rule, and all boxes in a table gives row order, on all 65 comparisons.
- Boxes and text equal the earlier capture on all 29 frozen pages. Layout repeats are identical on 47 pages.
- Regions of another page do not protect the contributor table. They also cost the large page 1150 edits after correction.
- One check failed: on `en-2col-eb1911-v04-246` the runtime order differs from our port for 10 boxes. The port uses
  64-bit numbers and breaks a near tie differently. A 32-bit version matches all 39 pages. With the runtime's own
  order the page has 2593 edits, not 2582. The 5 edits lost to the rules there are too few to interpret.

## Provenance

| | |
|---|---|
| Protocol, worker, correction | `5bbffbdd4`, `5d4af3497`, `a25759140` |
| Public base and overlay | `cb5f1d3b7`, 15 files whose hashes match `5d4af3497` |
| Kernel | `${KAGGLE_ACCOUNT}/crispembed-dbnet-layout-cpu-1222`, version 1, private, no GPU |
| Time | dispatched 16:55:44Z, last heartbeat 18:06:34Z, 4252 s in total |
| Machine | 4 cores, Intel Xeon 2.20 GHz, 4 threads |
| Hashes | [`receipt.json`](receipt.json): inputs, outputs, steps. Models and pages: [`pages.json`](pages.json) |

The Wikisource pages are public domain. Raw review files stay outside Git.

## Commands

From this folder, one thread, no model:

```bash
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
python3 -m unittest test_layout test_corrected   # 17 tests, about 2.5 minutes
python3 layout_score.py --check                  # registered report
python3 corrected.py --check                     # post hoc report
```

The correction script checks the original base and overlay revisions before
applying the inverse transform. New captures must use the actual page coordinates.

## Next step

Run `test-layout-detect layout-heron-f32.gguf --check-heron-coordinates` on
the repaired build and replay the frozen pages. Compare with upstream boxes.
Evaluate reading order separately on new tables and two-column pages with the
treatment of `document_index` specified in advance.
