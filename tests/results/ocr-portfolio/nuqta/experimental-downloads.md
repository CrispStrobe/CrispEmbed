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

Use opaque inputs that fit the 1,024-patch bound. The fixed source
prompt and greedy decoder return a single transcript. There is a
256-token cap. Review the text and line boundaries against the
image, especially fields with numbers or diacritics. All variants
remain experimental. The [bounded page replay](4b/delivery-page/README.md)
and [crop replays](4b/full-decoder.md) describe their measured scope.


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
