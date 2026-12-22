# DET-01 follow-up: large page, command line and noisy pages

22 December 2026. Continues [`README.md`](README.md), which stays as it was. One hosted CPU
run closed the gaps listed there. All 29 pages now have the pipeline comparison and the
command-line comparison.

**`CRISPEMBED_OCR_DET_SCORE_UNDILATED` should stay off by default for now.** It recovers many
words, but without scan cleanup it reads speckle as text, and it costs time and memory. The
speckle problem has a likely fix that already exists in the code. It needs one test on new pages.

## Results

| Route | Pages | Regions | Edits | Matched words | Extra words | Better, equal, worse | Seconds |
|---|---:|---:|---:|---:|---:|---|---:|
| Pipeline, no cleanup | 29 | 877 → 1210 | 3759 → 3255 of 8529 | 724 → 1117 | 235 → 430 | 14, 10, 5 | not totalled |
| Command line, default cleanup | 29 | 828 → 1174 | 3951 → 3312 of 8529 | 659 → 1060 | 246 → 478 | 17, 10, 2 | 801 → 1123 |

Arrows are gate off → on. [`hosted/followup-summary.md`](hosted/followup-summary.md) has every page.

**Large page, `commons_test_ocr_document`.** Matched words rise from 135 to 432 of 556, but
edits also rise, from 2268 to 2323 of 2981. The cause is reading order: the page has two columns
and the pipeline reads across both. With the same regions sorted left column first, edits fall
from 1867 to 289. That sort is a diagnostic made after seeing the result, not a pipeline feature.
Without cleanup the page takes 128 s off and 283 s on, with process peaks of 1920 and 3348 MB.

**Command line, by group:**

| Pages | Count | Edits | Matched words | Extra words | Seconds | Highest peak MB |
|---|---:|---:|---:|---:|---:|---:|
| Labelled receipt | 1 | 283 → 116 of 407 | 16 → 26 | 5 → 38 | 21 → 59 | 667 → 974 |
| Historical receipt | 1 | 288 → 244 of 768 | 53 → 57 | 52 → 64 | 100 → 113 | 1927 → 2062 |
| Invoice | 1 | 94 → 28 of 288 | 23 → 34 | 10 → 16 | 29 → 45 | 662 → 766 |
| Form | 1 | 247 → 185 of 247 | 0 → 3 | 0 → 13 | 1 → 13 | 278 → 469 |
| 4 noise | 4 | 26 → 17 of 507 | 75 → 78 | 11 → 13 | 83 → 87 | 557 → 568 |
| 4 clean | 4 | 26 → 13 of 507 | 76 → 80 | 10 → 10 | 82 → 86 | 530 → 536 |
| Large page | 1 | 2330 → 2331 of 2981 | 117 → 436 | 47 → 172 | 104 → 276 | 1628 → 3165 |

- The two worse pages are the large page, by one edit, and `structure`, 24 → 25.
- Time and memory rise with the number of regions. Each command-line run was its own process,
  so these peaks can be compared, unlike those in the README. Every arm ran once.
- `0` gives the same text as unset on the receipt and the invoice.

## Why noisy pages got worse

The README blamed fragments. That was wrong: **most of the harm comes from boxes with no text in
them.** The generator draws its specks from a known seed, so text and specks can be separated
exactly, without using predictions.

- Without cleanup, the gate adds 30 boxes on the four noise pages; 15 raise the edits. Of those,
  13 contain no text ink, only specks below the last line. The other two are a second read of a
  digit and a sliver between two lines.
- The detector proposes 61 components without text ink. None reaches the 0.5 floor by default;
  13 do with the gate, scoring 0.50 to 0.67. The added boxes that lower the edits score 0.56 to 0.81, so a higher
  floor would also lose words.
- On the command line the noise pages do not get worse. Its cleanup runs a despeckle filter
  before detection. A port of that filter leaves 40 of the 1479 dark pixels below the text. It
  also thins text: Courier on `synth_01_noise` loses a third of its ink pixels.

That despeckling is what helps is an inference. The run did not switch it on alone; cleanup also
deskews, crops and whitens. Off the noise pages, cleanup often costs edits: with the gate on, the
labelled receipt goes from 58 to 116 and the invoice from 8 to 28.

## Predictions

Committed in `2bfdaddeb` while the kernel was running, before its output was available.

| Prediction | Result |
|---|---|
| The stroke rule does not raise edits on the large page | Held, but a weak test: the rule removes none of the 168 added boxes, whose shortest stroke is 6.5 pixels |
| On the command line three noise pages get worse and one better | **Wrong.** Two are equal and two better |
| Candidate boxes do not depend on the gate, only scores do | Held on all 29 pages |

The stroke rule in `fragments.py` keeps a box that only passes because of the gate if it holds a
connected stroke of at least 4 detector pixels. It lowers noise edits from 95 to 46. On the
historical receipt, whose print is broken, it raises them from 259 to 270 by dropping real words.

## Proposed remedy and how to refute it

Use the existing despeckle filter alone, before detection, whenever the gate is on. Keep the
stroke rule as the alternative. Both came from these four noise pages, so test them on new ones
and change no limit after looking.

- **Pages:** at least 20 new noise pages with new text, fonts and seeds; speck density 1 in 80, 40
  and 20 pixels; specks of 1 and of 3 to 5 pixels; a clean copy of each. Add faint real receipts.
- **Arms:** gate off, gate on, gate on with despeckle only, gate on with the stroke rule.
- **Despeckle is refuted if**, with one-pixel specks, more text-free boxes are read than with the
  gate off, or if edits on the clean copies or real pages are higher than with the gate alone.
- **Expected limit:** the 3x3 filter should fail on specks of 3 pixels or more, and the stroke rule
  on specks of 4 detector pixels or more. If larger specks do no harm, this explanation is wrong.

## Provenance and checks

- One private Kaggle CPU kernel, version 1, dispatched 14:36 UTC, 3224 s, no failure, no retry.
  Base `cb5f1d3b78d00725e23aa9aded27e927a0782024` plus ten files from `50ec3acd4`.
- Runtime, base, ggml, both models, frozen pages and the shared lane files have the same hashes as
  in the gate run. The importer stops if one differs.
- Matching controls: detector boxes equal the gate run's on all 28 pages, to the printed
  precision. The command-line text equals it for the form, off and on, and the receipt, off.
- On the large page, unset and unset again after `1` give identical regions and text.
- The probability maps (23 MB) are in the kernel output, not in Git. `followup-receipt.json` has
  their SHA-256.

```
python3 -m unittest discover -s tests/results/ocr-portfolio/dbnet/20261222
python3 followup_import.py --check
python3 followup_import.py DOWNLOAD     # from the kernel output
python3 fragments.py SYNTH_PAGES        # from the 20 synthetic pages
python3 runner/followup_kaggle.py ACCOUNT FOLDER   # packs the kernel, does not start it
```

## Still open

- The despeckle test above. It needs new pages and a run; no runtime change is needed to measure it.
- Column order. It hides the gain on the large page and on `columns`, and belongs to layout.
- A second independent form with gold text.
