# CrispEmbed

[![Build](https://github.com/CrispStrobe/CrispEmbed/actions/workflows/build.yml/badge.svg)](https://github.com/CrispStrobe/CrispEmbed/actions/workflows/build.yml)

CrispEmbed runs retrieval, language and document models locally in C++ with ggml. The command line, HTTP server and library use GGUF weights. A model can be downloaded by name or loaded from a local file.

[Build instructions](docs/guides/installation.md) · [Command examples](docs/guides/commands.md) · [Guide index](docs/guides/README.md) · [Model terms](docs/guides/model-terms.md)

## Choose a task

| Question | Starting point | Evidence to examine |
|---|---|---|
| Which passages express a similar idea? | [Dense and sparse retrieval, ColBERT and reranking](docs/guides/retrieval.md) | Rank of a known passage, query prefix and model revision |
| Which words correspond across translations? | [Word alignment](docs/word-alignment.md) | Token boundaries, omissions and many-to-one links |
| What reading might an unpointed word have? | [Diacritics](docs/diacritics.md) | Alternatives, existing marks and the surrounding clause |
| How does a model analyse a sentence? | [Sentence explorer](https://crispstrobe.github.io/CrispEmbed/nlp/) · [CrispNLP](https://github.com/CrispStrobe/CrispNLP) | Predicted tags, segments and heads |
| How well does a recognizer read a page? | [OCR in the browser](https://crispstrobe.github.io/CrispEmbed/) · [Document models and comparisons](docs/guides/documents.md) | Reading order, line coverage and transcription errors |
| Which image models can I run? | [Vision models](docs/guides/vision.md) · [Use and provenance](docs/guides/model-terms.md) | Model-specific restrictions, input type and validation set |

For a worked comparison of readings, see [CrispEmbed in digital humanities](docs/guides/humanities.md). For an edition with references, dictionaries and annotations, see the [CrispFolio reader](https://crispstrobe.github.io/CrispFolio/).

## Quick start

From a shell with Git, CMake and a C++17 compiler, build the CLI and encode a short sentence.

```sh
git clone --recursive https://github.com/CrispStrobe/CrispEmbed
cd CrispEmbed
cmake -S . -B build
cmake --build build --parallel 2
./build/crispembed -m all-MiniLM-L6-v2 "The manuscript has two columns."
```

The first invocation by model name needs access to its weights. To work offline, supply a compatible local GGUF file with `-m`. The output is a vector. To compare it with another vector, use the same encoder, dimensions and preprocessing. For models with query and passage roles follow the [retrieval guide](docs/guides/retrieval.md).

## Development

- [Installation](docs/guides/installation.md) covers CPU requirements, GPU builds, system libraries and WebAssembly.
- [Bindings and conversion](docs/guides/development.md) covers integration and model preparation.
- [Performance and platform coverage](docs/guides/performance.md) distinguishes measured configurations from experimental variants.
- [Documentation and related projects](docs/guides/reference.md) links to the technical reports, [contribution guide](docs/contributing.md), [plan](PLAN.md) and [history](HISTORY.md).

## License

The [software licence](LICENSE) is MIT. Consult the [model licence table](docs/guides/model-terms.md#model-licenses) and the original model card before distributing weights or outputs. Conversion to GGUF does not change the upstream terms.

## Credits

- [ggml](https://github.com/ggml-org/ggml) — inference engine
- [CrispASR](https://github.com/CrispStrobe/CrispASR) — shared core (gguf_loader, bpe, crisp_audio)
- [sentence-transformers](https://www.sbert.net/) — ground-truth validation
- The upstream model authors — see each model's card for architecture credit

## Reference sections

<details>
<summary>Section links from earlier versions of this page</summary>

<a id="capabilities-at-a-glance"></a>

- [Capabilities at a glance](docs/guides/commands.md#capabilities-at-a-glance)

<a id="install--build"></a>

- [Install & build](docs/guides/installation.md#install--build)

<a id="from-source"></a>

- [From source](docs/guides/installation.md#from-source)

<a id="cpu-requirements--redistributable-builds"></a>

- [CPU requirements & redistributable builds](docs/guides/installation.md#cpu-requirements--redistributable-builds)

<a id="linux-runtime-requirements"></a>

- [Linux runtime requirements](docs/guides/installation.md#linux-runtime-requirements)

<a id="mobile--browser"></a>

- [Mobile & browser](docs/guides/installation.md#mobile--browser)

<a id="as-a-system-library"></a>

- [As a system library](docs/guides/installation.md#as-a-system-library)

<a id="text-embeddings--retrieval"></a>

- [Text embeddings & retrieval](docs/guides/retrieval.md#text-embeddings--retrieval)

<a id="verified-parity-cos-vs-huggingface"></a>

- [Verified parity (cos vs HuggingFace)](docs/guides/retrieval.md#verified-parity-cos-vs-huggingface)

<a id="moederncolbert-and-josev-systemone-experimental-default-off"></a>

- [MoEdernColBERT and Josev SystemOne (experimental, default-off)](docs/guides/retrieval.md#moederncolbert-and-josev-systemone-experimental-default-off)

<a id="word-alignment"></a>

- [Word alignment](docs/guides/retrieval.md#word-alignment)

<a id="sparse-colbert--reranking-bge-m3"></a>

- [Sparse, ColBERT & reranking (BGE-M3)](docs/guides/retrieval.md#sparse-colbert--reranking-bge-m3)

<a id="diacritics"></a>

- [Diacritics](docs/guides/retrieval.md#diacritics)

<a id="ocr--document-ai"></a>

- [OCR & document AI](docs/guides/documents.md#ocr--document-ai)

<a id="ocr-engine-matrix"></a>

- [OCR engine matrix](docs/guides/documents.md#ocr-engine-matrix)

<a id="document-ocr-quality"></a>

- [Document OCR quality](docs/guides/documents.md#document-ocr-quality)

<a id="experimental-models"></a>

- [Experimental models](docs/guides/documents.md#experimental-models)

<a id="choosing-an-experimental-model"></a>

- [Choosing an experimental model](docs/guides/documents.md#choosing-an-experimental-model)

<a id="ocr-reference-and-gpu-checks"></a>

- [OCR reference and GPU checks](docs/guides/documents.md#ocr-reference-and-gpu-checks)

<a id="measured-against-the-engines-we-port"></a>

- [Measured against the engines we port](docs/guides/documents.md#measured-against-the-engines-we-port)

<a id="optical-music-recognition-omr"></a>

- [Optical Music Recognition (OMR)](docs/guides/documents.md#optical-music-recognition-omr)

<a id="layout-detection--preprocessing"></a>

- [Layout, detection & preprocessing](docs/guides/documents.md#layout-detection--preprocessing)

<a id="ner-kie--language-id"></a>

- [NER, KIE & language ID](docs/guides/retrieval.md#ner-kie--language-id)

<a id="vision--face"></a>

- [Vision & face](docs/guides/vision.md#vision--face)

<a id="language-bindings"></a>

- [Language bindings](docs/guides/development.md#language-bindings)

<a id="rust-crate"></a>

- [Rust crate](docs/guides/development.md#rust-crate)

<a id="converting--quantizing-models"></a>

- [Converting & quantizing models](docs/guides/development.md#converting--quantizing-models)

<a id="performance"></a>

- [Performance](docs/guides/performance.md#performance)

<a id="one-shot-cli-startup"></a>

- [One-shot CLI startup](docs/guides/performance.md#one-shot-cli-startup)

<a id="platform-and-backend-status"></a>

- [Platform and backend status](docs/guides/performance.md#platform-and-backend-status)

<a id="documentation"></a>

- [Documentation](docs/guides/reference.md#documentation)

<a id="where-crispembed-fits"></a>

- [Where CrispEmbed fits](docs/guides/reference.md#where-crispembed-fits)

<a id="architecture"></a>

- [Architecture](docs/guides/development.md#architecture)

<a id="quantized-and-experimental-variants"></a>

- [Quantized and experimental variants](docs/guides/performance.md#quantized-and-experimental-variants)

<a id="model-licenses"></a>

- [Model licenses](docs/guides/model-terms.md#model-licenses)

<a id="intended-purpose--acceptable-use"></a>

- [Intended purpose & acceptable use](docs/guides/model-terms.md#intended-purpose--acceptable-use)

<a id="serving-it-safely"></a>

- [Serving it safely](docs/guides/model-terms.md#serving-it-safely)

<a id="h2ovl-and-msac"></a>

- [H2OVL and MSAC](docs/guides/model-terms.md#h2ovl-and-msac)

<a id="provenance-on-image-outputs-eu-ai-act-art-502"></a>

- [Provenance on image outputs (EU AI Act Art. 50(2))](docs/guides/model-terms.md#provenance-on-image-outputs-eu-ai-act-art-502)

<a id="model-integrity"></a>

- [Model integrity](docs/guides/model-terms.md#model-integrity)

<a id="document-vlm-qualification-status-20-december-2026"></a>

- [Document VLM qualification](docs/guides/documents.md#document-vlm-qualification-status-20-december-2026)

</details>
