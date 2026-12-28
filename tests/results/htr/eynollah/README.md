# Eynollah in ggml — 28 December 2026

Eynollah's text line and line OCR models, run natively from the scan to the text,
against Tesseract 5 with `deu_latf` (tessdata_best). Counts by page are in
[results.json](results.json). The F16 files were used.

## Text

| Pages | Characters | Native, whole page | `deu_latf`, whole page | Native, same lines | `deu_latf`, same lines |
|---|---:|---:|---:|---:|---:|
| Drey 1819, 4 pages | 5,020 | **0.72 %** | 8.84 % | 0.78 % | 7.07 % |
| Göttingen primer 1782, 2 pages | 1,465 | **3.69 %** | 12.70 % | 3.00 % | 18.43 % |

"Same lines" gives both engines the same cut-out lines. The whole-page differences are
−8.1 points [−9.5, −6.9] and −9.0 [−12.1, −6.4], with 95 % intervals from 2,000 resamples
of lines. Each reference line is compared with the closest output line, so reading order
does not count, and lines under five characters are left out. `ſ` counts as `s`, and
other old letter forms are folded in the same way for both engines.

- The Drey text was transcribed with the help of AI and has not been checked by a person
  to the end. The primer comes from [Fibeln](https://github.com/UB-Mannheim/Fibeln).
- Neither book is known to be in Eynollah's training data, but that is not proven either.

## Line detection

| 763 lines on 10 pages, 1506–1784 and newspapers | Found | Merged | Split | Missed | Extra |
|---|---:|---:|---:|---:|---:|
| Original Eynollah model | 733 | 2 | 23 | 5 | 68 |
| Native | 733 | 2 | 23 | 5 | 68 |
| BLLA in CrispEmbed | 645 | 9 | 40 | 69 | 120 |

Most extra lines are text of a facing page. Hiding what the main regions model does not
call text removed 9 of 63 and lost 2 real ones, so it is not used. These pages come from
[OCR-D ground truth](https://github.com/OCR-D/gt_structure_text) and
[AustrianNewspapers](https://github.com/UB-Mannheim/AustrianNewspapers), which Eynollah may
have been trained on.

Reading order: 678 of 687 neighbouring line pairs follow each other as in the reference.

## Equal to the original

- Text lines, one page, F32: scores within 2e-6, the same class for all 1,570,000 pixels.
- Main regions, F16: 11 to 261 of about 1.5 million pixels differ on ten pages. On a page
  with columns, read in tiles, 17,519 of 2.1 million do.
- Line OCR, F32: probabilities within 1e-4. F16: within 0.011, the same best class at each step.

## Speed

Four-core x86 machine, F16. ONNX Runtime ran the original text line model.

| | 4 threads | 1 thread |
|---|---:|---:|
| Text lines, one tile (a book page has 6) | 0.93 s | 2.4 s |
| Same in ONNX Runtime | 0.95 s | 3.2 s |
| One line of OCR | 0.23 s | 0.54 s |

`CRISPEMBED_EYNOLLAH_WINOGRAD=0` takes about three times as long for text lines and two to three and a half
times for OCR. 

## PAGE XML

The files of 13 pages pass the 2019-07-15 schema and OCR-D's validator 3.13.3, baselines
of 12 of them included. Kraken 7.3 loads 422 of the 425 lines on these 12. The other three
are fragments too narrow for a baseline.

Kraken reads only what the baseline spans. It covers at least 80 % of the outline on all
but 8 of 819 lines, which are fragments up to 122 pixels wide.

The OCR-D processor ran in a workspace of two pages, one of them marked by hand as
cropped and turned by 0.7°. Its files pass OCR-D's workspace check. The line outlines land
within 4 pixels of those found on the whole scan.

Baselines are straight lines fitted to the ink of each line. On two newspaper pages with
drawn baselines, 415 lines, the largest distance along a line is under 0.08 and 0.11 of
the line height for nine in ten lines. The median offset is 0.04 and 0.06 above.
