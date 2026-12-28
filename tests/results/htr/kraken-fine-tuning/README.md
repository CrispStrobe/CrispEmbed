# Fine-tuned Kraken models in both programs — 28 December 2026

One page of an Austrian newspaper from
[AustrianNewspapers](https://github.com/UB-Mannheim/AustrianNewspapers), with its
published transcription. `kraken-ppocrv6-small` was trained with Kraken 7.3 for six epochs
on 245 lines (14,214 characters) of the first two columns and tested on the 116 lines
(6,773 characters) of the third. Lines were cut out by each program from the same baselines
and outlines.

| Model | CER in Kraken | CER in CrispEmbed | Lines read alike |
|---|---:|---:|---:|
| Before training | 4.67 % | 4.67 % | 116 of 116 |
| After training | 1.30 % | 1.30 % | 116 of 116 |
| Before, bilinear scaling | 4.67 % | 4.67 % | 110 of 116 |
| After, bilinear scaling | 1.30 % | 1.31 % | 100 of 116 |

- Training lowers the error rate by 3.4 points (95 % interval over lines 2.8 to 3.9). **All
  of that is the transcription's rules**: `ſ` instead of `s`, and `⸗` for the hyphen. If
  these count as equal, the untrained model is better, with 0.80 % against 1.30 % (measured
  in Kraken). So few lines of clear print teach rules, not reading.
- **Test and training lines are from one page.** This shows that the way through both
  programs works, not how well a tuned model reads other pages.
- The bilinear rows are the former behaviour (`CRISPEMBED_PPOCRV6_KRAKEN_LANCZOS=0`).
  Kraken scales lines with Pillow's Lanczos filter, which `src/core/pil_lanczos_u8.h` now
  repeats: same bytes on 6,000 random images. F32 instead of F16 weights changed nothing.
- PAGE files exported by CrispFolio, after two lines were swapped, pass OCR-D's strict
  check. Kraken loads all 245 and 29 lines of two pages with the same text, baselines and
  outlines.
- **Slower:** CrispEmbed needs about 2.4 processor seconds for a line, Kraken about 1. Both
  were timed once on a busy machine. To do: profile the recogniser on wide lines.
