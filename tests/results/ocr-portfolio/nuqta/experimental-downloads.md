# Experimental Nuqta native downloads

CrispEmbed's unified OCR loader uses a combined vision and decoder GGUF
and a pinned sibling tokenizer. These four conversions were reproduced
byte for byte from the pinned original checkpoints. The paired files
published by the original author use a separate llama.cpp reader.

| Size | CrispEmbed alias | Stored recipe |
|---|---|---|
| 0.8B | `nuqta-08b-q4k-experimental` | Q4_K with Q8_0 full-attention projections and F16 layer 0 recurrent QKV |
| 0.8B | `nuqta-08b-q4k-out8-experimental` | The same recipe with the layer 0 recurrent output projection at Q8_0 |
| 4B | `nuqta-4b-q4k-experimental` | Q4_K with F16 vision position embedding |
| 4B | `nuqta-4b-q4k-mix-experimental` | Q4_K with Q8_0 full-attention projections and F16 layer 0 recurrent QKV |

## CPU CLI

```bash
export CRISPEMBED_QWEN35_OCR=1 CRISPEMBED_QWEN35_QUANT=1
crispembed -m nuqta-08b-q4k-experimental --auto-download --ocr crop.png -t 4

export CRISPEMBED_QWEN35_GDN_GROUPED_HEADS=1 CRISPEMBED_LIGHTON4B_QUANT=1
crispembed -m nuqta-4b-q4k-experimental --auto-download --ocr crop.png -t 4
```

Set `--offline` to reuse a completed download. With a direct model
path, install the same profile's tokenizer JSON next to the GGUF.
The unified OCR C ABI provides the same engine for existing bindings.

### Input and output limits

Use opaque inputs. The native path accepts a short side below 450 pixels
or a long side more than twice the short side. The original page reader
has a separate resize step for other shapes. The native processor also
limits the aspect ratio to 200, the input to 2.4 million pixels and the
resized raster to 1,024 patches of 16 × 16 pixels. For example, 416 × 608
fits the measured path. A 512 × 512 square fails the first shape check
even though it fits the patch count.

The fixed source prompt and greedy decoder return a single transcript
with a 256-token cap. Review the text and line boundaries against the
image, especially fields with numbers or diacritics. All variants
remain experimental. The [bounded page replay](4b/delivery-page/README.md)
and [crop replays](4b/full-decoder.md) describe their measured scope.

### Unified stages

Use stage 14 (`unified`) with an explicit combined GGUF. Leave the custom
prompt empty and use 0 for the model default or 1–256 for a shorter cap.
The native API reports the greedy token probabilities through EOS. These
are sequence scores, with no mapping to individual character positions.
A failed recognition clears the scores. The optional converted-weight
cache respects `CRISPEMBED_QWEN35_WEIGHT_CACHE_BYTES` for each loaded
model. It defaults to 256 MiB when enabled and accepts 0 to disable storage.

Run the [native regression](../../../test_nuqta_ocr_native.py) from the
repository root with the flags above, NumPy, Pillow and a downloaded model.

```bash
python3 tests/test_nuqta_ocr_native.py build/libcrispembed.so "$MODEL"
```

### Publication and CLI verification

The immutable [0.8B model repository](https://huggingface.co/cstr/nuqta-arabic-ocr-08b-crispembed-gguf/tree/727e469a9f6b203221a9c148e624b5101e6ee532)
and [4B model repository](https://huggingface.co/cstr/nuqta-arabic-ocr-4b-crispembed-gguf/tree/ab8df11965a6b564247cca4dea6f51e7e8546e79)
list the original checkpoint, license, sizes and file SHA-256 digests.
CrispEmbed's registry resolves the six files by exact commit and hash.

Each of the four published GGUFs reproduced the original text
`أبجدية عربية` when opened by the native CrispEmbed CLI on the
same verified printed crop. The [publication receipt](experimental-downloads.json)
records the immutable revisions, hashes and explicit-path runs.

Kaggle also rebuilt the registered CLI and started it with an empty
model cache. All four aliases downloaded the pinned files and produced
the printed reference. The two primary aliases repeated the result
offline. The CLI rejected a disabled runtime gate, a missing tokenizer,
and the other size's tokenizer. The receipt includes all nine results.

### Shared library and CLI follow-up, 29 December 2026

The [CPU regression record](native-review.json) covers the two primary
aliases on the printed crop. The Python binding used the shared library
at `27150b7c8`. Both models returned the reference text and six token
probabilities through EOS. The 0.8B mean was 0.917620 with a zero-byte
cache budget. The 4B mean was 0.988718 with a 256 MiB budget. These
values describe one decoded sequence and cannot establish comparative
accuracy or confidence calibration.

Both profiles cleared scores after an invalid grayscale read, refused
a custom stage prompt and recovered from an initial one-token limit
on the second stage. The stage scores matched the direct scores within
0.000001. Switching to a missing model at the same cap reported a load
failure. The CLI at `434e6fd3b` included the subsequent Hebrew library
registry entry. On 0.8B it returned the reference text and failed with
distinct messages for a 257-token request and truncation at one token.
The two alternate recipes retain their earlier CLI checks.

## Preserve lines on a small single-column form

Use a local combined model, its sibling tokenizer, the shared library,
Pillow and NumPy. Enable the same variables as for the CPU CLI above.
The following command reads the three-line room card.

```bash
python tools/nuqta_ocr_read_lines.py build/libcrispembed.so \
  /path/to/nuqta-08b-q4_k-mixed.gguf \
  tests/results/ocr-portfolio/nuqta/08b/pages/room.png
```

This opt-in reader loads one model, composites transparency on white
and applies the [same gap rule](../../../../tools/nuqta_ocr_lines.py)
as the [original experiment](08b/pages.md). It reads up to eight
horizontal bands in order and prints the result only when every band
returns one nonempty line. Inspect numbers and marks against the image.
The gap rule can split detached marks or join close lines. Avoid tables,
columns, ruling, tilted scans and photographs. Each strip is still subject
to the native image and token limits. The default recognizer is unchanged.
