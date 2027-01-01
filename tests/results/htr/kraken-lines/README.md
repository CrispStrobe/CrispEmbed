# Kraken line geometry against ours — 28 December 2026

One recogniser reads the same text lines from six ways of cutting them out. This
decided which part of Kraken 7.3's geometry to port. Kraken itself made all line
images here, so only the geometry differs.

Pages: six French manuscripts of [CREMMA medieval](https://github.com/HTR-United/cremma-medieval)
and six Arabic or Persian ones of [OpenITI](https://github.com/OpenITI/arabic_ms_data)
(CC BY 4.0), the middle page of evenly spaced folders. Up to 24 evenly spaced
lines per page, 4,601 French and 6,905 Arabic characters. Output lines are matched
to the truth by area, so reading order does not count. Counts by page are in
[geometry-ab.json](geometry-ab.json).

| Lines from | Cut as | French CER | Arabic CER |
|---|---|---:|---:|
| Ground truth | outline, straightened | 6.59 % | 34.71 % |
| Ground truth | box | 8.02 % | 41.85 % |
| Kraken | outline, straightened | 14.08 % | 41.62 % |
| Kraken | box | 14.71 % | 43.81 % |
| CrispEmbed | outline, straightened | 15.82 % | 46.56 % |
| CrispEmbed | box | 14.89 % | 42.00 % |

Differences in CER points, with 95 % intervals from 2,000 resamples of pages and lines:

| Comparison | French | Arabic | All |
|---|---|---|---|
| True outlines instead of boxes | −1.4 [−2.6, −0.3] | −7.1 [−13.8, −3.7] | −4.9 [−8.6, −2.0] |
| Kraken's outlines instead of our boxes | −0.8 [−2.7, +0.5] | −0.4 [−4.0, +2.9] | −0.6 [−2.7, +1.6] |

- **Ported: the line image.** Masking and straightening helps when outlines follow
  the ink. `crispembed_line_image` gives Kraken's bytes on 1,769 of 1,769 lines
  of these pages and on 410 of 410 generated ones, in grey and RGB.
- **Not ported: ridge filter, path tracing and seam outlines.** On detected lines
  they gain nothing measurable over a box.
- **What costs more is missed text.** On one French page the network skips the
  first six lines, in Kraken as well.
- **Reading order.** Share of line pairs in the order of the truth, on our lines.
  The Persian page with notes in its left margin goes from 41.9 to 92.6 % with the
  right-to-left rule, the other five from 89 to 100 % to 98 to 100 %. Left-to-right
  pages have 94.3 to 100 % with our rule and 97.9 to 100 % with Kraken's, so that
  rule stays an option there. The native order equals Kraken's on all nine pages
  compared.

Limits: 12 pages, one small recogniser, and a model that reads these Arabic hands
poorly in every arm.

Repeat the byte comparison with `python tests/test_kraken_line_image.py` after
`pip install kraken==7.3`.
