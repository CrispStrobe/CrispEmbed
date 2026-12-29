# Nuqta on four short Arabic forms

[Raw reads and timing](forms.json) use the [four PDFium controls](08b/pages/truth.json)
without text normalization. Each whole-form read replaced two line feeds with
spaces. That accounts for all eight edits in 143 characters (5.59% CER) per
model. Reading the same pages in strips preserved all 12 lines and gave
zero edits on both sizes. All numeric fields survived either path.

| Published alias | Full form, exact | Strips, exact | Full total | Strips total | Added time |
|---|---:|---:|---:|---:|---:|
| nuqta-08b-q4k-experimental | 0/4 | 4/4 | 217.181 s | 303.834 s | 39.9% |
| nuqta-4b-q4k-experimental | 0/4 | 4/4 | 1788.095 s | 2318.861 s | 29.7% |

For short, clean single-column forms like these, start with 0.8B.
The four synthetic controls do not establish accuracy on photographs,
tables, dense pages, handwriting or other fonts. The timing is a single
paired run on a shared CPU with one available processor reported by
`nproc`. It includes recognition and strip preparation, excludes downloads
and model loading, and does not predict desktop throughput.

## Replay

The run used CrispEmbed `60dfbe2e55811400562e9e3a54a97680411dbd17` with
the reader and test from `fada1d78d`, ggml
`1954f130d2ba20a40cd026b321edb61603b67906`, GCC 13.3 and a Release
shared library with `-O2 -DNDEBUG`, GGML_NATIVE and CRISPEMBED_NATIVE
both off. Enable the [CPU flags](experimental-downloads.md), plus
`CRISPEMBED_QWEN35_WEIGHT_CACHE=1` and
`CRISPEMBED_QWEN35_WEIGHT_CACHE_BYTES=268435456`. Use the pinned
companions. For each alias load one Python `CrispOcrModel` with
`n_threads=4`. For dues, visit, order and room in that order, open
the PNG with Pillow, time `reader.recognize(image)`, then time
`nuqta_ocr_read_lines.read_lines(reader, image)` on the same input.
Compare to the original text, including every space and line break.
