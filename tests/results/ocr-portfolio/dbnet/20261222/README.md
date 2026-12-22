# DET-01: DBNet word labels, matcher and first losses

22 December 2026. Branch `audit/ocr-dbnet-20261222`. Two hosted runs are complete:
the first found where DBNet loses words, the second tested a gate that recovers them.

## The gate

`CRISPEMBED_OCR_DET_SCORE_UNDILATED=1` makes the OCR pipeline score each text
component without the one-pixel ring that dilation adds. It is off by default and
read on every call. Thresholds, scale and inpainting are unchanged.

**Keep it off by default.** It lowers text errors overall, but it adds wrong extra
words, makes three of the four noisy pages worse and takes more time.

The same recognizer read 28 of 29 frozen pages with the gate off and on:

| Pages | Regions | Edits | Error rate | Pages better, equal, worse | Matched words | Extra words | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| All 28 | 739 → 904 | 1491 → 932 | 0.269 → 0.168 | 14, 10, 4 | 589 → 685 | 172 → 256 | 866 → 1050 |
| 26 pages, without the form and receipt from the first run | 707 → 818 | 1048 → 717 | 0.214 → 0.147 | 12, 10, 4 | 563 → 635 | 165 → 213 | 828 → 949 |
| Form | 1 → 21 | 235 → 157 | 0.951 → 0.636 | 1, 0, 0 | 1 → 12 | 1 → 16 | 2 → 25 |
| Labelled receipt | 31 → 65 | 208 → 58 | 0.511 → 0.143 | 1, 0, 0 | 25 → 38 | 6 → 27 | 37 → 76 |
| Historical receipt | 92 → 123 | 348 → 259 | 0.453 → 0.337 | 1, 0, 0 | 43 → 55 | 49 → 68 | 110 → 145 |
| Invoice | 37 → 44 | 47 → 8 | 0.163 → 0.028 | 1, 0, 0 | 34 → 43 | 4 → 4 | 43 → 51 |
| 4 documents | 175 → 207 | 397 → 248 | 0.305 → 0.190 | 3, 0, 1 | 118 → 149 | 66 → 73 | 204 → 241 |
| 16 synthetic, clean, blur, skew, low DPI | 336 → 347 | 140 → 107 | 0.069 → 0.053 | 6, 10, 0 | 310 → 321 | 30 → 31 | 393 → 404 |
| 4 synthetic, noise | 67 → 97 | 116 → 95 | 0.229 → 0.187 | 1, 0, 3 | 58 → 67 | 16 → 37 | 79 → 107 |

*Edits* are character edits of the whole page text, ignoring case. They include
fragments and wrong order. The 26-page row is the fairer estimate, because the form
and the labelled receipt are the pages that suggested the gate.
[`hosted/gate-summary.md`](hosted/gate-summary.md) has every page.

- **Worse pages.** `synth_00_noise` 5 → 12, `synth_02_noise` 25 → 37 and
  `synth_03_noise` 14 → 19 edits: the gate lets in fragments that read as `***` or
  `X`. `columns` 126 → 130: the gate finds "Tür", but it is read as "TOR". On that
  two-column page most edits come from reading across both columns.
- **Labelled boxes.** Form words found rise from 2 to 27 of 36 with no fragments.
  Receipt words rise from 27 to 48 of 70, and fragments from 4 to 18. No false
  positives or duplicates on either page.
- **Order.** The form has 84 inverted pairs of 344 with the gate on, because its left
  column should be read first. The receipt has 3 of 1127. Of the matched words, 669 of
  685 are in order with the gate on and 579 of 589 with it off.
- **Time.** Detection takes the same time. The recognizer runs once per region, at
  about 1.1 s each on that CPU, so the cost follows the region count.
- **Rollback.** Unset, `0` and unset again after `1` give identical regions and text on
  every page. Each state also matches the detector called with the option set directly.
- **Scale.** The default limit is already 1x for all 29 pages, so "1x" and "current
  default" are one condition. Setting 1x explicitly on the form and receipt gave
  identical output.
- **CLI with page cleanup, form only.** Regions 0 → 13 and edits 247 → 185 of 247, but
  only 3 words match and 13 are extra.
- **Memory is not measured.** The peaks in the hosted files add up over all arms in one
  process, so the higher "on" values do not show a cost of the gate.

### Not covered in the first gate run

The [29-page follow-up](FOLLOWUP.md) fills the large-page and CLI gaps below.

- `commons_test_ocr_document`, the large two-column page, in every state. The time
  limit ended the run first.
- The CLI comparison for both receipts, the invoice and the synthetic pages, for the
  same reason. The labelled receipt has only its gate-off CLI run.
- A second independent form. None with gold text is in the repository; the invoice is
  the closest page. `gate_pages.json` lists the other excluded files and why.
- Scale limits above 1x with the gate on. Only the box counts below cover those.

### For the coordinator: environment inventory

`docs/environment-variables.md` does not list the variable yet, and CI fails until it
does. Run `python3 tools/list_env_vars.py --write` when integrating. It adds:

```
| `CRISPEMBED_OCR_DET_SCORE_UNDILATED` | on | off | bool | default-off experimental / opt-in | `src/ocr_pipeline.cpp` | Score DB components without the dilation ring, whose low probabilities pull small text under box_threshold. Default off: it also admits more fragments. |
```

## First run: where the words are lost

DBNet's network matches the original checkpoint. Most words are lost right after
it, when native postprocessing scores each text component and drops it below 0.5.

On the raw page at the default 1x limit, native boxes cover 2 of 36 form words and
27 of 70 receipt words. Of the lost words, 28 of 34 and 33 of 43 lie under a
component that the score floor rejected.

Native dilates the thresholded map by one pixel, then includes that low-probability
ring in the score. Leaving the ring out, with the 0.5 floor unchanged, recovers
most of these words:

| Page | Limit | Native: found | Ring not scored: found | Floor 0.3: found | MMOCR postprocess: found |
|---|---:|---:|---:|---:|---:|
| Form (36 words) | 1 | 2 | 27 | 27 | 27 |
| Form | 2 | 27 | 33 | 33 | 31 |
| Form | none | 29 | 33 | 33 | 33 |
| Receipt (70 words) | 1 | 27 | 48 | 47 | 42 |
| Receipt | 2, none | 39 | 54 | 54 | 46 |

*Found* means one box holds at least 80% of the word's ink rectangle. All arms in
a row use the same native map. [`hosted/summary.md`](hosted/summary.md) has every
arm with strict IoU, rejections, fragments and order.

The runtime already had this switch, `detect_options::score_undilated`, on for the
inpainting text mask. The gate above exposes it for OCR.

### What each step loses

1. **Network: nothing measurable.** On the same input, native and original maps
   differ by at most 0.0014, with cosine at least 0.9999999. At most 12 pixels per
   page cross the 0.3 threshold differently.
2. **Resize: a real difference, mixed effect.** Native samples at `y / scale`;
   MMOCR samples at pixel centres. When the page is enlarged the maps differ by up
   to 0.52. Native postprocessing on the MMOCR-resized map finds 22 instead of 27
   form words at 2x, 29 in both cases without a limit, and 40 instead of 39 receipt
   words.
3. **Component score: the largest loss**, as above. At 2x it still covers 6 of 9
   lost form words and 23 of 31 lost receipt words.
4. **Scale cap.** This checkpoint's MMOCR config enlarges the form 2.322x and the
   receipt 1.472x; native stops at 1x. On the form at 1x, not scoring the ring
   finds as many words as native does at 2x.
5. **Fragments: the cost of keeping more.** Receipt boxes that hold no whole word
   rise from 4 to 18 at 1x and from 7 to 14 at 2x when the ring is not scored.
   Removing dilation gives tighter boxes but more fragments (23 and 15).
6. **Reading order: form only.** Assembled order inverts 84 of 350 form pairs at 2x
   and 117 of 526 when more words are found. The labels read the left column first,
   which a row sort cannot do. The receipt has at most 5 inversions in any arm.

No arm produces duplicates or false positives. Three form words (`F`, `Disable`,
`button`) have no candidate component even without a limit. Native loses all 19
one-character receipt words at 1x and 2x.

### Recognizer edits on crops

The fixed recognizer read crops from the raw page. *Page loss* adds the characters
of missed words to the edits, so an arm cannot gain by finding less. Case is
ignored because this recognizer mostly writes capitals.

| Page | Crops | Missed characters | Edits | Page loss |
|---|---|---:|---:|---:|
| Form | gold | 0 | 54 | 54 / 212 |
| Form | native 1 | 202 | 1 | 203 / 212 |
| Form | native 2 | 56 | 58 | 114 / 212 |
| Form | native none | 38 | 59 | 97 / 212 |
| Form | MMOCR map and postprocess, none | 14 | 37 | 51 / 212 |
| Receipt | gold | 0 | 2 | 2 / 338 |
| Receipt | native 1 | 184 | 2 | 186 / 338 |
| Receipt | native 2, none | 100 | 2 | 102 / 338 |
| Receipt | MMOCR map and postprocess, none | 98 | 8 | 106 / 338 |

The receipt's loss is almost all detection. The form also loses text in
recognition: gold crops still cost 54 characters. Text that fragment boxes would
add is not counted, so arms with many fragments look slightly better than they are.

The CLI pipeline is separate: it cleans the page and detects again. It returned no
form text at 1x, 14 regions at 2x and 10 without a limit; the receipt gave 21, 39
and 39. Do not compare those with the boxes above.

## Provenance

Gate run:

- One private Kaggle CPU kernel, version 1, dispatched 12:57 UTC, 4941 s. No failure,
  no retry.
- Checkout `cb5f1d3b78d00725e23aa9aded27e927a0782024` plus nine files from
  `ab8327fa68715a314253b9adfb36dcf4488a3d30`, SHA-256 checked in the kernel. Same ggml and
  model revisions as the first run.
- The kernel also built and passed `test-ocr-detect-score` and `test-ocr-pipeline-pool`.
- `gate_pages.json` froze pages, gold text and hashes before the run. The 20 synthetic
  pages come from a private dataset, so Git has only their hashes and text.

First run:

- One private Kaggle CPU kernel, version 1, 12:01 to 12:23 UTC. No failure, no retry.
- Checkout `df730f337b69159ed61a063c6afdac8ef154b5fa` plus five lane files from
  `54740dc8cba3f035c5f2bfdfd7b8e1cceadb3776`, SHA-256 checked in the kernel.
  ggml `78f79429f4ed1a4051ca880b0c01a543f1e7ebff`.
- Model revisions and the checkpoint SHA-256 are in `hosted/detections.json`.
- MMOCR rules: `open-mmlab/mmocr` v1.0.1, `1dcd6fa6958de22bcb997319833f0ac19c180ec7`.
- Box counts at 1x and 2x equal the archived run 50840120932, with edges within the
  log's 0.5 px rounding. That rounding explains 28 archived receipt words at 1x
  against 27 here.
- The raw maps (`maps.npz`, 24 MB, SHA-256 `a50943d0775e03c0a4f1d3a0141687909c58ac0adec61803c92f35d63fe77fa6`)
  are not in Git. They exist in the private kernel output and one local copy.

## Files and commands

| File | Content |
|---|---|
| `labels.json`, `freeze_labels.py` | 36 form and 70 receipt words, frozen in `23e3d3cd3` before any prediction was opened |
| `evaluate.py` | Matcher, reading order, rejection causes, crops |
| `hosted/`, `hosted_summary.py` | Hosted boxes, rejected components, map parity, recognizer reads, receipt and their summary |
| `detections.json`, `report.json`, `crops.json`, `import_archive.py` | Boxes and scores from the archived run; the `gold` crops are for REC-01 and REC-02 |
| `gate_pages.json`, `freeze_gate_pages.py` | The 29 frozen pages, arms and exclusions |
| `gate_score.py`, `gate_import.py` | Scorer for the gate run; import and check of its output |
| `hosted/gate-*` | Regions and text, scores, summary and receipt of the gate run |
| `test_gate.py` | 23 tests of the gate, scorer, frozen pages and hosted evidence |
| `test_evaluate.py` | 16 tests, including that the hosted report and crops reproduce byte for byte |
| `runner/` | `gate_run.py` does the gate run, `capture_run.py` did the first one; `kaggle_run.py` packs the gate run as a private kernel (the first run's version is at `54740dc8c`) |

```bash
L=tests/results/ocr-portfolio/dbnet/20261222
python3 $L/freeze_labels.py --check
python3 $L/evaluate.py --check
python3 $L/hosted_summary.py --check
python3 $L/gate_import.py --check
python3 -m unittest discover -s $L
python3 $L/runner/kaggle_run.py prepare ACCOUNT FOLDER   # packs a new kernel, does not start it
```

All checks and all 39 tests pass. The freeze commit was amended once before any push, only to
remove a bytecode file; the labels did not change.

## Next step

1. Coordinator: update the environment inventory as above, then integrate. The branch is
   local. No blocker remains in this lane.
2. Before anyone proposes the gate as a default: find a way to reject the noise fragments,
   for example by component size or recognizer confidence, and test it on these pages
   plus the large page, the missing CLI runs and a second labelled form.

Two label doubts remain on the form: `checkbox1` is partly covered, and the separator in
`code-lib` is ambiguous.
