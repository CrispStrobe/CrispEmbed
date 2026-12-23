# Granite Docling V2 qualification

IBM Granite Docling V2 emits DocLang with position, reading order, table spans
and formulas. Its dedicated structural and coordinate tokens must survive
decoding. The earlier Granite Docling 258M uses Idefics3 and DocTags. The
current CrispEmbed SmolDocling engine does not cover Granite Docling V2.
Both original Granite Docling V2 checkpoints are Apache 2.0.
[IBM 500M](https://huggingface.co/ibm-granite/granite-docling-v2-500m/tree/5c755096c2bda47ca448794fb842f758dd959a58)
[IBM 2B](https://huggingface.co/ibm-granite/granite-docling-v2-2b/tree/1188de9c73d1944d15bbd03ea8691fffe9d1ac09)
[Transformers architecture](https://huggingface.co/docs/transformers/en/model_doc/granite_docling)

| Arm | Artifact | Bytes | SHA-256 |
|---|---|---:|---|
| IBM 500M BF16 | `model.safetensors` | 1,153,217,716 | `eb24074394103f012c7286c221bcc44bd90724b1d0ee7a592efb205cdeac8338` |
| IBM 2B BF16 | `model.safetensors` | 5,367,138,000 | `c2b92b0eb8d8d94b839f186d4fc6a622dca4e512ca893b5b191439db56cb86a3` |
| Third-party 2B Q4_K_M | `granite-docling-v2-2b-text-q4_k_m.gguf` | 1,105,601,728 | `d051c39c45f424daa10100d12080ad9749db41a86321935d340b6d790548422d` |
| Third-party 2B Q8_0 | `granite-docling-v2-2b-text-q8_0.gguf` | 1,846,626,880 | `1c018dd3188fd7db17db1af75515da9cdcfca3df3e420532b5011849b795da61` |
| Shared third-party 2B projector | `granite-docling-v2-2b-mmproj-f16.gguf` | 958,383,200 | `68eda8351a15f5b1a56369538920a7fe4d2f7e8024cf4c20f3d82005316bd6a9` |

The Q4_K_M and Q8_0 pairs total 2,063,984,928 and 2,805,010,080 bytes,
respectively. These totals count model files. A qualified distribution would
also include any required additional files and separately measure runtime
memory. The converter's published CPU smoke used an Ollama path that omitted
the DocLang tokens. The required llama.cpp implementation was still under
review at `0e73deee1087929ffe8f14a7a3c6cecbdb153d92` when checked. Treat both
quantized pairs as evaluation candidates.
[Pinned GGUF source](https://huggingface.co/MohammadAminDHM/granite-docling-v2-2b-llama.cpp/tree/e6726004030d9f441e2a67598e25f28bb83e718b)
[llama.cpp #33607](https://github.com/ggml-org/llama.cpp/pull/33607)

The [500M hosted source smoke](../tools/ci-heavy/granite_docling_v2_500m_smoke.py)
uses the `<doclang>` prompt, a pinned CPU F32 Transformers environment, and
the authored structure page. It runs the model's density routing and retains
the selected route, actual input hashes, generated IDs and raw DocLang.
The cap is 320 generated tokens. This tests the source pathway and does not
establish reference quality. A second upstream case should exercise the other
vision route before a native port is qualified.

The paired evaluation needs decoded DocLang, ordered content CER, cell and span
checks, figure and element geometry, and completion measured from raw IDs.
Compare the 2B quants under a reviewed runtime with their shared projector and
compare separately to the original 2B. The 500M uses 64 image tokens per tile at
its regular scale and 256 at its fine scale. The 2B uses 256. A native parity
trace must capture routing, tile geometry, deep-stack features, prefill logits
and the first changed decode decision. Apply the 3% CER gate per tested page
class before promoting a model or quant.
