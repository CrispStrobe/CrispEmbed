# Historical OCR with CrispEmbed

These are experimental local profiles. No weights ship with the library. Run from the repository root.
Use the full shared library with the symbols from `src/qwen35_ocr.h` and
`src/tesseract_lstm.h`. Set `LIB` to its path. The Python client uses Pillow.
Conversion uses NumPy, gguf and huggingface_hub.

For a first long-ſ test, use 4B Q8_0. Both published Q4_K profiles added
a blank line on the synthetic two-line page. See the [precision measurements](lector-precision.md)
for exact outputs, mixed recipes and remaining limits.

## Choose a unit of text

| Material | First comparison | What to check against the scan |
|---|---|---|
| Latin scholastic print, 16th–20th centuries | [Lector 4B v2](https://huggingface.co/julioalonzom/lector-4b-v2) and [2B v1](https://huggingface.co/julioalonzom/lector-2b-v1), Apache-2.0 | 4B targets ſ, 2B writes s. Check notes, abbreviations, omitted lines and ſ/f. Split openings first. |
| Incunabula (Wiegendrucke), Gothic Latin types | Try 4B on a page and compare lat and deu_latf on individual lines | Outside Lector's stated period. Preserve signatures, catchwords, rubrication and foliation from the image separately. |
| German Fraktur or mixed German and Latin | deu_latf, deu and lat on identical line boxes | Compare competing readings. Language and typeface can change mid-line. The native LSTM does not reconstruct word spaces. |
| Medieval Latin and Old French manuscripts | Existing Medusa line profile on segmented baselines | Supply a local, separately licensed CC BY 4.0 checkpoint and retain attribution. Check tituli and superscripts. |
| Ancient Greek, Hebrew, Syriac, Arabic | grc, heb, syr or ara on printed lines | Inspect accents, points, direction and combining marks. These are exploratory baselines for handwriting. |

## Lector

Use the original snapshots. Generic llama.cpp GGUFs do not implement this format.
The exporter checks the prompt digest, revision, decoder and vision configuration,
tokenizer and complete tensor schema. With `--local-dir`, ensure that the directory
really comes from the stated revision. Shape checks cannot certify weight identity.

```sh
python models/convert-qwen35-ocr-to-gguf.py --profile lector-4b-v2 \
  --model julioalonzom/lector-4b-v2 --revision bb88fba590026c62d2c3e1f601b7028f633361bc \
  --output lector4.gguf
python models/convert-qwen35-ocr-to-gguf.py --profile lector-2b-v1 \
  --model julioalonzom/lector-2b-v1 --revision b9cae26117e5c0571820f8d9251735d1ad6cd35e \
  --output lector2.gguf
python tools/historical_ocr.py page.png --lib "$LIB" \
  --model lector-4b-v2=lector4.gguf --model lector-2b-v1=lector2.gguf
```

The client sets `CRISPEMBED_QWEN35_OCR=1` and `CRISPEMBED_LECTOR_OCR=1`.
C callers set both before init and keep them enabled. Check
`qwen35_ocr_lector_size(ctx)` for 4 or 2, pass a null prompt to
`qwen35_ocr_recognize_raw` and check `qwen35_ocr_last_stop`. Preserve the returned UTF-8 before
the next call. Format 8 is 4B and format 9 is 2B. Both use image-first prompting,
no thinking, greedy selection, EOS 248046 and a default ceiling of 3500 new tokens.
The native engine fits to 4096 unmerged patches and has 4096 total context tokens.
Dense pages may lose detail or hit the context limit. Review all non-EOS stops.

For full upstream resolution, install PyTorch and Transformers with Qwen3.5 support,
then run the separate BF16 reference. It loads a pinned snapshot and sends no images
to an inference service. Choose a device with sufficient memory.

```sh
python tools/historical_ocr.py page.png --reference lector-4b-v2 --device cuda
```

The reference uses 1600 px for 4B and 1280 px for 2B. Compare the same scan,
prompt, actual resized grid and generated IDs before attributing a difference to
weights. No native decoded-quality or quantization claim is made here.

## Compare lines

The helper fetches only requested [tessdata_best](https://github.com/tesseract-ocr/tessdata_best)
files and the Apache license at a fixed commit. It writes F16 GGUFs and source/output digests.

```sh
python tools/prepare_historical_lines.py lines deu_latf lat deu grc heb syr ara
python tools/historical_ocr.py folio.png --lib "$LIB" \
  --model tess=lines/deu_latf.gguf --model tess=lines/lat.gguf \
  --box 122 210 870 255 --box 122 264 870 311
python tools/historical_ocr.py manuscript-line.png --lib "$LIB" --model medusa=medusa.gguf
```

Supply one line per box in reading order, e.g. from BLLA after rectification.
Coordinates are left, top, exclusive right and bottom after EXIF orientation.
Without boxes the whole input is one unit. JSON Lines keeps each raw candidate,
a separate case-folded search field, coordinates, disagreements and stop flags.
Lector also returns a loop-filtered variant. Inspect every changed passage because
repetition can be genuine. No automatic substitution, abbreviation expansion or
confidence-based choice between engines is performed.

## Quantized models and stage 27

Use the same F16 export as input to each quantization. The Q4_K recipe retains Q8_0
vision blocks. Both recipes keep F16 patch and merger projections. Q4_K explicitly quantizes the tied token table to Q4_K.

```sh
for base in lector2 lector4; do
  build/crispembed-quantize "$base.gguf" "$base-q8_0.gguf" q8_0
  build/crispembed-quantize "$base.gguf" "$base-q4_k.gguf" q4_k \
    --tensor-type 'v.*=q8_0' --tensor-type 'l.embed_tokens.weight=q4_k'
done

export CRISPEMBED_QWEN35_OCR=1 CRISPEMBED_LECTOR_OCR=1 CRISPEMBED_QWEN35_QUANT=1
build/crispembed --ocr-pipeline page.png --ocr-engine lector --ocr-rec lector4-q4_k.gguf --ocr-max-tokens 3500
python tools/historical_ocr.py page.png --lib "$LIB" --trace --reference lector-2b-v1 \
  --model lector-2b-v1=lector2.gguf --model lector-2b-v1=lector2-q8_0.gguf \
  --model lector-2b-v1=lector2-q4_k.gguf > comparison.jsonl
```

The trace includes generated token IDs through the stopping token for each page
reader and the reference prompt IDs and image grid. Compare matching profiles
on a grid within the native budget before trying full pages. Keep the trace
private for restricted material. The CLI and HTTP server accept `--ocr-engine lector`
with an explicit `--ocr-rec`. In stage builders use `CRISPEMBED_OCR_ENGINE_LECTOR`
(C), `OCR_ENGINE_LECTOR` (Python or Rust) or `crispOcrEngineLector` (Dart).
Set model_a to the page GGUF, leave the prompt empty and disable scan cleanup.

The [publication workflow](../.github/workflows/lector-publish.yml) checks the source
weight hash, converts the checkpoint, checks both quantized inventories and requires
the Latin fixture to decode through EOS in all three precisions. Manual dispatch
defaults to validation only. Publication requires the repository's HF_PUBLISH_TOKEN or HF_TOKEN,
an empty public destination and anonymous SHA-256 readback at the resulting commit.
Destinations are `cstr/lector-2b-v1-GGUF` and `cstr/lector-4b-v2-GGUF`.

Only after both verified reports exist, run the following in a clean checkout.

```sh
python tools/register_lector.py 2b/verified.json 4b/verified.json
python tools/fetch_model_hashes.py --check
python tools/fetch_model_hashes.py --check-sizes
python tests/check_registry_licenses.py
```

This stages six explicit aliases named after the profile and precision, e.g.
`lector-4b-v2-q4_k`. It rechecks immutable Hub sizes and LFS digests and preserves
the existing pins. Consumer catalogs require an independently qualified runtime.

## Published checkpoints

Immutable files from [the publication run](https://github.com/CrispStrobe/CrispEmbed/actions/runs/51859321073)
are available for [2B v1](https://huggingface.co/cstr/lector-2b-v1-GGUF/tree/56f7ad470f46edc6b16382bdd7317a7f28df2129)
and [4B v2](https://huggingface.co/cstr/lector-4b-v2-GGUF/tree/581c2ec364a32b1a98cd2e459a415a77734e10cf).

| Registry alias | Bytes | SHA-256 |
|---|---:|---|
| `lector-2b-v1-f16` | 4438235072 | `5337ce713a6cf7184218077889fccd10156531a834ddf654b862039bf76fe01b` |
| `lector-2b-v1-q8_0` | 2389211104 | `d59474030c091dc5a51bf97a460f75041a99640d2aeaaf038a9cdc44dc43b1e7` |
| `lector-2b-v1-q4_k` | 1448572896 | `cf7659c1689d3b7ccdf76ad8287c1969d046b851100d749466ec023950ebc5c6` |
| `lector-4b-v2-f16` | 9091117408 | `f4fc2cf89720bf84de70df693401323c33e14e668d9cfa6905caf47fdd47af19` |
| `lector-4b-v2-q8_0` | 4863799680 | `5587d439786a56a5a9469e982324734a6def904e0822215acacee20ee2241b2f` |
| `lector-4b-v2-q4_k` | 2761404800 | `a7aa551887eb30a2e764c48b8aaa91c405f7ab4a069aa28add68d0a92d851c69` |

Use an explicit alias with the gates shown above, for example

```sh
build/crispembed --ocr-pipeline page.png --ocr-engine lector --ocr-rec lector-4b-v2-q4_k
build/crispembed --offline --ocr-pipeline page.png --ocr-engine lector --ocr-rec lector-4b-v2-q4_k
```

The first invocation can download several GB. The second requires the cached file.
The digital text is a candidate reading. Check against the page before citing it.

## Verify the registered native CLI

Keep each `page.png` next to the corresponding `verified.json`. The
[replay workflow](../.github/workflows/lector-replay.yml) accepts the publication
run ID and requires the checked-in aliases and pins to match both receipts.
To run locally with Python 3.11 or newer, from the repository root:

```sh
cmake --build build --target crispembed-cli
python tools/ci-heavy/lector_replay.py --cli build/crispembed --work /tmp/lector-check \
  2b/verified.json 4b/verified.json
```

This downloads all six models sequentially into separate temporary caches.
For each alias, it checks that missing gates and custom prompts are rejected,
an offline miss identifies the pinned URL, and the download matches the receipt
size and digest. It compares the online and offline readings of the same fixture
and tests a one-token cap. The resulting `replay.json` identifies the CLI by
SHA-256. This checks integration on a synthetic page. Historical accuracy still
requires independent scans and transcriptions.
