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
one isolated integer. It reverses word order and the letters of each word,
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
one separate integer. The integer keeps its internal order. Per-character
scores follow their characters. Punctuation, combining marks, mixed
scripts, ambiguous spacing and mismatched score counts leave the raw
result intact. There is no general bidirectional layout support.

For the native replay, use this branch and the portable build flags above.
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
