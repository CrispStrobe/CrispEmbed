# Tesseract line models for Polish, Hebrew and Persian

The [Polish F16 and F32 packages](https://huggingface.co/cstr/tesseract-lstm-GGUF/tree/1966abe3bd4d3e33cd7652fe8f43ab634cbab444)
read all four synthetic lines exactly. The comparison preserves spaces,
case, marks, punctuation, digit order and code points. This small panel
tests integration. It does not measure document accuracy.

| Language | Minimum logit cosine F32 / F16 | Worst stage F32 / F16 | Exact native lines F32 / F16 | Official exact |
|---|---|---|---|---|
| Polish | 0.999991 / 0.999986 | pool 0.999972 / 0.999972 | 4 / 4 | 4 |
| Hebrew | 0.999999 / 0.999999 | conv FC 0.999998 / 0.999998 | 0 / 0 | 4 |
| Persian | 0.999998 / 0.999998 | pool 0.999986 / 0.999985 | 0 / 0 | 3 |

All 432 [numerical comparisons](stages.tsv) passed the harness's 0.99
gate. These compare with a NumPy reconstruction of the network. The
[transcripts and digests](report.json) include official Tesseract 5.3.4
with OEM 1 and PSM 7 as a separate control. Hebrew F16 added a colon on
the first line compared with NumPy. Both right-to-left models emitted
visual order, including numbers that must keep their internal order.
Neither is published. The official Persian control returned an empty
third line. The Q8_0 and Q4_K trials each retained ten F32 matrices in
each language, so their outputs do not establish quantized parity.
The current quantizer protects all Tesseract weight matrices.

## Replay

Use [tessdata_best](https://github.com/tesseract-ocr/tessdata_best/tree/e12c65a915945e4c28e237a9b52bc4a8f39a0cec)
(Apache-2.0) with the three source hashes and DejaVu Sans hash in
`report.json`. Build from CrispEmbed `236b6348c` with ggml
`1954f130d2ba20a40cd026b321edb61603b67906` and the evaluator in this
branch. The portable Linux x86-64 CPU run used one thread, Python 3.13,
NumPy 2.1.3, Pillow 13.0.0 with libraqm and gguf 0.19.0.

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG" \
  -DGGML_NATIVE=OFF -DCRISPEMBED_NATIVE=OFF -DCRISPEMBED_ARABIC_NLP=OFF
cmake --build build --target crispembed-quantize test-tesseract-lstm-diff
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/tesseract_languages.py \
  build data results /path/to/DejaVuSans.ttf
```

The [CLI replay](cli.json) used the same base with both registry entries
and pins added. Each alias failed offline before installation, downloaded
and passed SHA-256 verification, then read the four PNGs offline. A
rebuild with an intentionally wrong F16 digest refused installation.
[Compatibility results](compat.json) cover the released 0.17.21 Linux
x86-64 shared library, direct F16 path and RGB inputs. Neither run
changes automatic routing. Pass a different alias to revert.

```sh
crispembed -m tesseract-pol --auto-download --ocr pol-0.png -t 1
crispembed -m tesseract-pol-f32 --auto-download --ocr pol-1.png -t 1
```

## Separate direction from character mistakes

Run `python3 tools/tesseract_languages_order.py` from the repository root
to replay [the recorded predictions](order.json). This diagnostic only
accepts unmarked, space-separated words in a single alphabet, with at most
one isolated numeric token. It reverses word order and the letters of each word,
preserving digit order. It leaves unsupported inputs for review. Apply it
only to the raw visual-order predictions from this comparison.

| Language | Exact raw F32 / F16 | Exact after direction correction F32 / F16 | Unresolved |
|---|---|---|---|
| Persian | 0 / 0 | 4 / 4 | Official Tesseract still missed one line |
| Hebrew | 0 / 0 | 2 / 2 | Extra punctuation on the first and fourth lines |

These are post-hoc diagnostics on the same development set. The raw
recognitions and release criteria are unchanged. Correcting direction
does not remove punctuation, reconstruct marks or qualify either model
for distribution. Check new crops and mixed-script controls before
enabling a decoder change.

## Opt-in native order check

Set `CRISPEMBED_TESSERACT_RTL_ORDER=1` for direct line recognition with
the Hebrew or Persian source digest in [report.json](report.json).
Leave it unset or set it to `0` to restore visual output. This option takes
precedence over the Arabic diagnostic on those two sources. It never
selects a model. It accepts unmarked words with single spaces and at most
one separate number. A single dot, slash or colon between digits from the
same digit set is allowed. The number keeps its internal order, including
the separator. Per-character scores follow their characters.

For [Hebrew prose](#historical-hebrew-scans) with no digits, the option
also preserves repeated internal spaces and the six ASCII punctuation
marks `.,?!:;`. It reverses the order of code points and their scores
together. Leading or trailing spaces, other punctuation, combining marks,
mixed scripts and mismatched score counts leave the raw result intact.
There is no general bidirectional layout support. The Persian rule has
not changed.

For the original native replay and confidence tables use the scripts and
runtime at `dcf2c2136` and the portable build flags above. Later versions
also reorder Hebrew prose.
Place the three original traineddata files in `data/`. Install gguf 0.19.0
and the reference dumper dependencies.

```sh
cmake --build build --target test-tesseract-rtl-order test-tesseract-lstm-diff
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/tesseract_languages_native_order.py \
  build data native-order.json
```

The replay checks the source, GGUF and image hashes, then compares
default, explicit-off and enabled runs against the same visual NumPy
reference. An expected difference in decoded text still returns exit
code 1 from the diff. The replay verifies that diagnostic and compares
the enabled transcript separately with the Python ordering rule.
All nine numerical comparisons must pass in every mode. A successful
replay alone does not qualify a model for publication.

### Native replay results

The [native replay](native-order.json) at `e71ac1ed9` on Linux x86-64 CPU
passed the standalone C++ unit test. All 648 stage comparisons passed
across 12 lines, two precisions, three modes and nine stages. Explicit
off matched default on all 24 pairs. The printed stage metrics were
identical across modes. This comparison uses the precision printed by
the harness. It does not establish bitwise equality of activations.

| Language | Exact raw → enabled per precision | Lowest cosine F32 / F16 | Stage at minimum |
|---|---|---|---|
| Polish | 4 → 4 | 0.999972 / 0.999972 | max pool |
| Hebrew | 0 → 2 | 0.999998 / 0.999998 | convolution FC |
| Persian | 0 → 4 | 0.999986 / 0.999985 | max pool |

The raw visual reference matched 23/24 native reads. The Hebrew F16
colon is the exception. Enabling logical order deliberately changes 12
more reads relative to that reference. The receipt preserves each diff
exit code. The comparison with human-readable truth is a separate check.

## Native confidence checks

Build the optional score probe against the same CPU backend. Supply the
DejaVu Sans font pinned in `report.json` and Pillow with libraqm. Run
from the repository root.

```sh
cmake --build build --target test-tesseract-rtl-order-scores
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/tesseract_languages_scores.py \
  build data /path/to/DejaVuSans.ttf scores.json
```

The probe reads the public line recognizer's character, word and sequence
confidence APIs. Each score is printed with nine significant digits to
round-trip a float. For greedy decoding the Python oracle reverses the
score vector, then restores the numeric span's internal order. Explicit
off must equal the default. Aggregate scores must stay fixed. Width-two
beam search must keep its empty character score vector. On Hebrew and
Persian the new option has priority when both ordering flags are set.

For the original twelve images, the default greedy transcript must match
the frozen native result for that precision. The score report retains both
character vectors and the common word and sequence confidence values for
each decoding method. This lets reviewers check the numeric spans without
rerunning inference.

The additional fixtures use 44-pixel type and right-to-left shaping.
They include four simple and three mixed or marked lines per language.
The safeguard examines the recognizer's output. If OCR drops a mark or
misreads Latin characters, the remaining prediction can still look like
a simple line. These checks cover individual crops only.

### Native confidence and unseen lines

The [score replay](scores.json) ran on a Linux x86-64 Kaggle CPU worker
on 2026-12-29 (run `rtl-desktop-6vq-v1`, CrispEmbed `7a3ae7302`,
ggml `1954f130d2ba20a40cd026b321edb61603b67906`). It used the same
portable build flags, source digests and font as above. The 14 new
strings and rendering settings were fixed before this run. They are
synthetic controls, separate from the 12 original images.

| Lines | Count per precision | Default greedy exact | Enabled greedy exact | Enabled beam exact |
|---|---:|---:|---:|---:|
| Original Polish | 4 | 4 | 4 | 4 |
| Original Hebrew | 4 | 0 | 2 | 1 |
| Original Persian | 4 | 0 | 4 | 3 |
| New Hebrew, simple | 4 | 0 | 0 | 0 |
| New Persian, simple | 4 | 0 | 0 | 0 |
| New Hebrew, mixed or marked | 3 | 0 | 0 | 0 |
| New Persian, mixed or marked | 3 | 0 | 0 | 0 |

Counts agree at F32 and F16. All 52 image and precision combinations
preserved the expected alignment of 493 greedy character scores.
The ordering option changed 18 transcripts containing 142 scores.
Explicit off equaled default. Aggregate scores were unchanged, beam
character vectors stayed empty, and enabling both flags together gave
the same output as RTL alone on the two targeted models.

**Keep both models experimental.** Even simple new lines failed. For
example, Persian `تهران` gained a period in the visual output, so the
conservative rule left it alone. The mixed Persian input `کد ABC` became
`کد ۰۸۵۴` with ordering enabled. The recognizer had already replaced Latin
letters with digits. Confidence alignment cannot recover those letters.

## Border sensitivity

These two tables record the integer-only decoder at `195e8acbc`.
The [numeric separator replay](#numeric-separator-replay) below measures
the later rule against the same images.

The [border sweep](padding.json) changed only white pixels around the 14
missed lines and eight fresh controls, all rendered at 44 px. The original
14 PNG hashes and the raw native transcripts at each precision match
`scores.json`. Horizontal and vertical margins are per side in source pixels.
Counts are exact lines. Both native precisions gave the same transcripts.

| Horizontal × vertical | Simple with order / 8 | Mixed or marked / 6 | Fresh / 8 | Native total / 22 | Official / 22 |
|---|---:|---:|---:|---:|---:|
| 16 × 8 | 0 | 0 | 0 | 0 | 17 |
| 4 × 8 | 8 | 0 | 4 | 12 | 17 |
| 16 × 4 | 0 | 0 | 0 | 0 | 15 |
| 4 × 4 | 7 | 0 | 4 | 11 | 15 |

Shortening the side margins removed the spurious period on `تهران`.
The actual periods in `שלום.` and `سلام.` remained in visual order.
The rule also declined to reorder times and dates. Mixed Latin text and
combining marks still suffered recognition errors. No punctuation was
stripped. Official Tesseract returned an empty line for `صبح بخیر` at
the original margins.

All 3,168 stage comparisons passed across 352 diff calls. Minimum cosines
were 0.999934 at F32 and 0.999933 at F16, both after max pooling. Raw
native output matched NumPy throughout. The receipt retains nonzero exits
when logical text differs from the visual reference. The harness checks
that all nine printed stage metrics agree between modes for every pair.

### Independent text-size check

The [follow-up](holdout.json) fixed the comparison at 16 × 8 versus 4 × 8
before rendering 14 different strings at three sizes in the same font.
Each size includes eight simple lines, two with final periods, two with
decimal prices and two with Latin letters. These are repeated renderings
of 14 strings, not 42 independent examples.

| Font size | Native 16 × 8 | Native 4 × 8 | Official at either margin |
|---|---:|---:|---:|
| 28 px | 1/14 | 8/14 | 12/14 |
| 44 px | 2/14 | 8/14 | 11/14 |
| 64 px | 3/14 | 8/14 | 11/14 |
| Total | 6/42 | 24/42 | 34/42 |

With ordering enabled, narrowing the sides raised Hebrew from 1/21 to
12/21 and Persian from 5/21 to 12/21. All 24 simple renderings passed.
Neither margin recovered any of the 18 complex renderings. At 44 px with
narrow sides, the visual output preserved the period and decimal digits
in both languages but corrupted `XYZ` in both. The distinction matters
when testing future ordering changes.

Both precisions matched NumPy on all 84 raw transcripts. All 3,024 stage
comparisons passed. The lowest cosine at each precision was 0.999917
after max pooling. Changing tensor precision did not affect any transcript
on either panel. Keep both models unpublished. Check scanned lines and
other fonts before applying any crop rule to real documents.

### Reproduce the two border runs

Use the CPU build above with source `958905c83586234737b971b749f749a11809d2b0`,
the evaluation script at `195e8acbc` and Tesseract 5.3.4 on PATH.
The Kaggle CPU runs on 2026-12-30 were `padding2-6vq-v1` and
`holdout-6vq-v1`. Each command verifies the font, source models and
converted GGUFs. Compare the resulting records with the linked files.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python tools/tesseract_languages_padding.py build data /path/to/DejaVuSans.ttf padding.json
python tools/tesseract_languages_padding.py --holdout build data /path/to/DejaVuSans.ttf holdout.json
```

## Numeric separator replay

The optional decoder now preserves one internal dot, colon or slash in a
single separate numeric token. This is a reading order rule. It does not
validate a date, time or amount. A leading or trailing separator, repeated
separators, mixed digit sets or multiple numbers leave the line untouched.

The [changed transcripts and scores](numbers.json) use the same images
that motivated the change. These figures measure the effect of the rule
on known examples. They do not estimate accuracy on new text.

| Panel at 4 × 8 | Integer only | With separator | Official |
|---|---:|---:|---:|
| Border sweep | 12/22 | 16/22 | 17/22 |
| Text-size comparison | 24/42 | 29/42 | 34/42 |

Across all margins, 15 of 172 images changed at each precision. Fourteen
became exact. On the 64 px Hebrew price with narrow margins the raw
reader had already turned `12.50` into `172.50`. The new output retains
that incorrect amount. Neither model is ready for automatic routing.

The CPU replay repeated 688 native calls and all 6,192 numerical stage
comparisons. Image hashes, official and NumPy output, raw native text and
stored numerical summaries matched the previous run. For each changed
image and precision, the score probe checked default, explicit off, on,
combined flags and width-two beam search. All 306 greedy scores followed
their characters, including the numeric separator. All 30 ordered outputs
kept exit code 1 against their visual references.

Run at `610cd8dd7` using the portable build above and the same pinned
inputs as the two border runs. Kaggle CPU run `numsep2-6vq-v1` on
2026-12-30 used the native sources and evaluation scripts in this change
over `195e8acbc`.

```sh
cmake --build build --target test-tesseract-lstm-diff test-tesseract-rtl-order test-tesseract-rtl-order-scores
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/tesseract_languages_numbers.py \
  build data /path/to/DejaVuSans.ttf numbers.json
```

## Historical Hebrew scans

Use every original line from each source, without trimming or adding
borders. Both datasets are distributed as training data. The second book
was independent of the first prose rule in this experiment. No claim is
made about prior exposure in model training.

- [Dolitzky, 1911](https://huggingface.co/datasets/HeOCR/dolitzky-1911-pairs-train/tree/2254e2d6071d90e5e95d97ad3a57e2104e13b76b)
  has 16 lines and 839 reference characters. The [rights notice](https://huggingface.co/datasets/HeOCR/dolitzky-1911-pairs-train/blob/2254e2d6071d90e5e95d97ad3a57e2104e13b76b/RIGHTS_NOTICE.md)
  identifies the Brandeis scan and Project Ben-Yehuda witness.
- [Ahad Ha’am, 1903](https://huggingface.co/datasets/HeOCR/oldprint-pairs-train/tree/60e1456f89fc10d75b30ab3d098fe2cec22f2fe9)
  has 49 lines and 3,000 reference characters. Its [dataset card](https://huggingface.co/datasets/HeOCR/oldprint-pairs-train/blob/60e1456f89fc10d75b30ab3d098fe2cec22f2fe9/README.md)
  identifies the University of Illinois scan and Project Ben-Yehuda witness.

HeOCR describes both compilations as CC0 with public-domain print and
witness text. The runner verifies the pinned manifests, crop hashes and
UTF-8 label hashes. Character error rate is the sum of per-line edit
distances divided by total reference characters, including punctuation
and spaces. It does not normalize or delete characters.

The [original Dolitzky run](scans.json) showed that the numeric rule
left all 16 lines in visual order. A Python diagnostic reversing only
Hebrew letters, spaces, commas and periods reduced 690 edits to 119.
Two lines contained spurious question marks. The first native prose
rule included those marks and preserved every character.

The [first native outputs](first-prose.json) are keyed by image SHA-256.
On Ahad Ha’am, five lines containing unsupported punctuation accounted for
265 of the 281 edits. After examining those lines we allowed exclamation
marks, colons and semicolons on digit-free Hebrew lines. The last native
row below is a replay on known examples.

| Reader | Dolitzky exact / 16 | Edits / 839 | Ahad Ha’am exact / 49 | Edits / 3,000 |
|---|---:|---:|---:|---:|
| Previous numeric rule | 0 | 690 | 2 | 2,317 |
| First native prose rule | 6 | 18 | 29 | 281 |
| Updated native prose rule | 6 | 18 (2.15%) | 30 | 120 (4.00%) |
| Tesseract 5.3.4, OEM 1, PSM 7 | 7 | 16 (1.91%) | 38 | 16 (0.53%) |

The previous numeric row uses the recorded 1911 result and the old
Python rule applied to the unchanged 1903 raw predictions. F32 and F16
gave identical greedy transcripts. Two Ahad Ha’am lines stayed in visual
order. An unmatched parenthesis on `c0141_p564b024` and a backslash on
`c0152_p564b006` account for 51 edits each. Keep both cases in the
denominator. Hebrew remains unpublished and disabled for automatic use.

The [Dolitzky](prose.json) and [Ahad Ha’am](ahad.json) receipts include
every stage, reference transcript, greedy score vector and beam reading.
All 2,340 stage comparisons passed across 65 lines, two precisions, two
ordering modes and nine stages. Both precisions reached their lowest
cosine of 0.999944 after max pooling on Dolitzky. All 130 raw transcripts
matched NumPy. The harness kept the 126 nonzero exits for logical outputs
that differ from visual order. All 7,708 greedy character scores stayed
aligned. Explicit off matched default. The beam character vectors stayed
empty and the aggregate confidence checks passed.

The synthetic rerun added 648 original and 6,192 border stage comparisons,
all passing. The original 52 score-probe cases kept their visual transcripts
and scores. On the existing 4 × 8 synthetic crops, exact readings reached
17/22 on the border sweep and 32/42 on the text-size comparison. These
are further replays on known examples.

### Reproduce the historical scan comparison

Build the three targets from the numeric separator replay with this
revision. Use the same portable CPU flags, ggml pin and traineddata.
The first command downloads 16 small crops and the second downloads 49.
The runner also accepts already cached inputs under `crops/dolitzky/`
and `crops/ahad/`. Each directory contains `metadata.jsonl` and the
original PNGs. Keep each book's files together.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python tools/tesseract_languages_scans.py build data crops prose.json
python tools/tesseract_languages_scans.py --book ahad build data crops ahad.json
python -m unittest discover -s tests -p 'test_tesseract_languages*.py'
```

Kaggle CPU on 2026-12-31 used `dcf2c2136` for the baseline
(`scans-6vq-v1`), then the first rule (`prose-6vq-v1`, `ahad-6vq-v1`)
and this change's decoder and probes (`sentence2-6vq-v1`). The tests
replay the first rule from the raw readings and compare it with the
saved outputs. No training or changes to the GGUFs were involved.
