# Nuqta 0.8B on four three-line PDF pages

**Retain the smaller precision baseline for diagnostics.** The extra
1 MiB reduced recurrent error but did not change a single token.
Whole-page reading preserved all nine numeric fields in order. All
four pages came back as one line, including on the original BF16 and
F32 models. The eight LF-to-space substitutions account for all
8 edits in 143 characters (5.59% CER). Folding whitespace would hide
the entire error. See the [complete results](pages.json).

## Precision and parity

The two mixed trials start from Q4_K with Q8_0 full-attention
projections and F16 layer 0 recurrent QKV. Only the layer 0 linear
attention output matrix changes, from Q4_K in `first` (731,330,592
bytes) to Q8_0 in `only` (732,379,168 bytes). The quantizer readback
checked all 495 tensors. For each page the first 42 comparison rows
had identical statistics. The first changed row was layer 0 decoder
output. Its RMS error fell on every page. Both layer 0 cache
comparison rows remained unchanged.

| Page | Decisions incl. EOS | Layer 1 negative rows, first → only | Minimum score cosine, first → only |
|---|---:|---:|---:|
| [Receipt](pages/dues.pdf) | 28 | 726 → 422 | 0.971167 → 0.975459 |
| [Purchase order](pages/order.pdf) | 20 | 590 → 287 | 0.982481 → 0.983582 |
| [Room card](pages/room.pdf) | 17 | 461 → 236 | 0.970545 → 0.976470 |
| [Appointment](pages/visit.pdf) | 23 | 483 → 213 | 0.971040 → 0.969592 |

Over 84 continuation steps, layer 1 negative rows fell from 2,260 to
1,158 out of 172,032 and RMS fell from 0.001606 to 0.001116. The
minimum score across the panel fell from 0.970545 to 0.969592. Both
trials passed the 0.94 Q4_K score gate. They each failed 988 of
1,112 ordinary strict checks, starting at the vision position
embeddings. The separate layer 1 cache interventions never feed
back into free generation.

The native F32 control recovered all four original NPZs from
their GGUFs and verified all 8,612 arrays and their tap manifests.
It reproduced all 88 F32 decisions, as did both mixed trials.
F32 had 20 strict failures. Six remained after calibration, all on the
order. Its first strict miss was vision block 11's second norm
(maximum absolute error 0.002304). Its largest strict miss was the
down projection (0.069656). Both final decoder norms missed the
strict limit (0.004635). The largest score error across the four F32
decodes was 0.000056.

### Purchase order attention replay

The [six settings](order-calibration.json) use the same verified
F32 weights and original references on the purchase order and
receipt. The default reproduced the earlier failure counts and
maximum score error. Enabling only
`CRISPEMBED_QWEN35_VISION_PRECISE_ATTN=1` cleared the six calibrated
failures on the order. The first changed comparison was vision
block 0. The order's block 11 down-projection maximum error fell
from 0.069656 to 0.014893, the merger error fell from 0.0000391 to
0.0000310, and the final prefill and full-prefix norm errors fell
from 0.004635 to 0.000656. The receipt's two final norms crossed
the strict limit, rising from 0.001566 to 0.002316 and staying
within the calibrated limits.

Source interpolation, precise normalization and cascade
normalization all retained six calibrated misses on the order.
The combination of source interpolation, precise normalization and
precise attention also retained six. All twelve runs reproduced the
original tokens. The attention switch remains a candidate for
replay on another CPU and additional pages. The comparison used
the existing strict and calibrated limits.

Each private CPU run used four threads on an Intel Xeon reporting
2.20 GHz. Peak process RSS for the instrumented reader was 3,585,452
KiB for `first`, 3,586,524 KiB for `only` and 8,373,128 KiB for F32.
The mixed probes took 369.0 and 368.3 seconds respectively in total.
These single runs include reference arrays and diagnostics. They
cannot establish a speed advantage or the memory needs of the app.

## Line breaks

The [source diagnostic](../../../../../tools/nuqta_ocr_lines.py)
repeated the author's BF16 path with its original prompt, then appended
“Preserve each line break in the image.” to the prompt, then used
the original prompt on separate horizontal strips. The extra sentence
left every transcript unchanged. The strips recovered all 12 lines
exactly. Whole pages took 187.8 seconds and the three reads per page
took 287.0 seconds in total on the same loaded backend.

The splitter identifies a text row by a grayscale value below 192.
It cuts at the midpoint of blank gaps of at least eight pixels or
one twentieth of the page height, whichever is larger, preserving
the entire width. No reference or expected line count is supplied.
The scorer checks the RGB hashes and prompt lengths and joins strip
outputs with one LF. This method assumes clean, separated,
single-column lines. Tables, close diacritics, skew and noise need
different controls. The four pages became development examples
once the layout failure motivated these follow-ups.

The [standalone reader](../../../../../tools/nuqta_ocr_line_reader.py)
used `first.gguf` with `--read`, a 256-token limit and a fresh process
per image. It loaded no oracle, history or expected text. It first
reproduced the four flattened full-page transcripts. All 12 strips
then matched the source text and their joined transcripts matched
all four labels, including the eight line breaks. This test checks
decoded text, prompt lengths and stops. It does not compare the
internal state of the strip reads.

| Page | Whole page (s) | Three strips (s) |
|---|---:|---:|
| Receipt | 73.6 | 100.6 |
| Purchase order | 66.3 | 89.6 |
| Room card | 48.2 | 83.2 |
| Appointment | 69.4 | 91.8 |
| Total | 257.5 | 365.2 |

The 42% increase includes process startup and loading for every
call. It excludes Python segmentation and PNG encoding. Before
considering an opt-in line mode, measure missed lines, spurious
splits, exact fields and cost on independent scans and multi-column
negatives. The probe does not establish a safe layout policy.

## Inputs and scoring

The [labels and hashes](pages/truth.json) were frozen with the four
original, synthetic, three-line PDFs in `49efd2824` before inference.
Selection of the [output projection](prefill.md) used different inputs.
These short controls test line layout and numeric transcription on
previously unseen text. They do not measure scans, handwriting, large
pages, or the shipping GGUF worker.

The PDFs use Pango 1.52.1 with `pango-view -q --rtl --language=ar
--pixels --margin=20 --spacing=11`, the font and text in the manifest
and PDF output. Render page zero onto opaque white BGRx with PDFium
at 1.5 pixels per point, rounding each dimension to nearest, ties to even.
Rotation and flags are zero. The [pixel replay](../../../../../tests/test_nuqta_ocr_pages.py)
calls `FPDF_RenderPageBitmap` through pypdfium2 5.16.1 and compares RGB
bytes against both the PNG and the saved hash. It skips on a different
library build. These dimensions keep the Nuqta preparation unchanged
and the vision processor under the diagnostic limit of 1,024 patches.
CrispSorter's normal desktop renderer uses different page sizing.

Exact pages compare raw Unicode strings. CER divides total NFC edit
distance by total NFC reference length including LF. Exact lines count
NFC-equal strings at the same line index. Missing lines earn no matches.
The ordered field check retains digit script, adjacent signs and punctuation
between digits, including decimal and grouping marks, slashes, hyphens and
colons. The per-line check also requires the same number of lines
and the same fields on each line. It can pass despite a word error.
All four inputs are required. A missing comparison, truncated output,
wrong stop or incomplete cache history invalidates the report.

## Replay

Use the [history setup](history.md#replay) through the creation of
`first.gguf` and the [projection recipe](prefill.md) for `only.gguf`.
Use the probe and tools at `e18e8504d` for the diagnostic build.
Take the pages, tests and [scorer](../../../../../tools/nuqta_ocr_pages.py)
from the present checkout. The report verifies the [earlier source and matrix hashes](output-projection.json)
and [F32 hash](cross.json). Rebuilding gave different executable hashes
on each worker. The report records these separately. It checks variant
order against a separate timing and memory log written during the run. Use an empty results directory per job.

The following example assumes the probe checkout as working directory,
four threads and the environment from the history setup. Set `pages` to
the absolute path to this directory's `pages` subdirectory. Put the two
mixed files and `f16.gguf` in the build output directory for each mixed
run, or use links to them. Set `job` to `slips`, `cards` or `control`.
The control reuses the captures from the two mixed jobs. Here `ROOT`
is the common parent of all three results directories.

```bash
set -euo pipefail
export CRISPEMBED_QWEN35_VISION_PROBES=1
dest="$ROOT/$job"
mkdir "$dest"
case "$job" in
  slips) names=(dues order) ;;
  cards) names=(room visit) ;;
  control) names=(dues order room visit) ;;
  *) exit 2 ;;
esac
variants=(first only)
files=(f16.gguf first.gguf only.gguf)
if [[ $job == control ]]; then
  variants=(f32)
  files=(f32.gguf)
else
  python3 tools/nuqta_ocr_overrides.py "$OUT/first.gguf" "$OUT/only.gguf" out > "$dest/only.json"
fi
{
  (cd "$OUT" && sha256sum build/{crispembed-quantize,test-nuqta-ocr-diff} "${files[@]}")
  sha256sum tools/nuqta_ocr_{dump,verify,operators,history,history_report,cross,cross_report,overrides,operator_report,isolate}.py \
    tests/test_nuqta_ocr_{diff.cpp,operators.h,cross.h} tests/qwen35_vision_operators_impl.h
} > "$dest/hashes.txt"
for name in "${names[@]}"; do
  dir="$dest/$name"
  image="$pages/$name.png"
  if [[ $job == control ]]; then
    source_job=cards
    if [[ $name == dues || $name == order ]]; then source_job=slips; fi
    src="$ROOT/$source_job/$name"
    mkdir "$dir"
    cp "$src"/{capture.json,reference.json,taps.json,history.json,cross.json,prepared.png,bf16.npz,official-delta.gguf,history.gguf,cross.gguf} "$dir/"
    python3 tools/nuqta_ocr_verify.py "$dir" --restore
    cmp "$dir/taps.json" "$src/taps.json"
  else
    python3 tools/nuqta_ocr_cross.py "$MODEL" "$UPSTREAM/src/nuqta" "$image" "$dir" --limit 96
  fi
  for kind in "${variants[@]}"; do
    raw="$dir/$kind-raw"
    mkdir "$raw"
    log="$dir/$kind.diff"
    CRISPEMBED_DIFF_DUMP_DIR="$raw" "$OUT/build/test-nuqta-ocr-diff" "$OUT/$kind.gguf" \
      "$dir/official-delta.gguf" --cross "$dir/history.gguf" "$dir/cross.gguf" \
      "$MODEL/tokenizer.json" "$image" > "$log" 2>&1 || test $? = 1
    tail -1 "$log" >> "$dir/check.log"
    precision=q4_k
    if [[ $kind == f32 ]]; then precision=f32; fi
    python3 tools/nuqta_ocr_cross_report.py "$dir" "$MODEL" "$log" "$raw" "$precision" > "$dir/$kind.json"
  done
done
```

Run the line experiment with the same original model environment from the
present checkout. For the final scoring step use tokenizers 0.22.2 and Pillow. The full reference and native
arrays can stay on the workers. Only JSON, hashes, check logs and diff logs are
needed locally.

```bash
python3 tools/nuqta_ocr_lines.py "$MODEL" "$UPSTREAM/src/nuqta" "$pages" "$ROOT/lines"
for group in rowsa rowsb; do
  mkdir "$ROOT/$group"
  names=(dues order)
  if [[ $group == rowsb ]]; then names=(room visit); fi
  for name in "${names[@]}"; do
    python3 tools/nuqta_ocr_line_reader.py "$OUT/build/test-nuqta-ocr-diff" "$OUT/first.gguf" \
      "$MODEL/tokenizer.json" "$ROOT/$group/$name" "$pages/$name.png"
  done
done
python3 tools/nuqta_ocr_pages.py "$ROOT/slips" "$ROOT/cards" "$ROOT/control" "$MODEL" \
  --lines "$ROOT/lines" --readers "$ROOT/rowsa" "$ROOT/rowsb" > pages.json
python3 -m unittest discover -s tests -p 'test_nuqta_ocr*.py'
```
