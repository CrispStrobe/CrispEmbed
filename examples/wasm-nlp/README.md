# CrispNLP sentence explorer

The [Arabic example](https://crispstrobe.github.io/CrispEmbed/nlp/#ar) names محمد as a person and دمشق and بغداد as places. The [entity evaluation](../../docs/validation/nlp/arabic-registers/README.md) shows where this version detects additional names and where it produces more false positives.

[Live playground](https://crispstrobe.github.io/CrispEmbed/nlp/) · [Crisp Diacritics](https://crispstrobe.github.io/crisp-diacritics/) · [OCR](https://crispstrobe.github.io/CrispEmbed/)

Open [Arabic](https://crispstrobe.github.io/CrispEmbed/nlp/#ar), [Ancient Greek](https://crispstrobe.github.io/CrispEmbed/nlp/#grc), [Hebrew](https://crispstrobe.github.io/CrispEmbed/nlp/#he), [Persian](https://crispstrobe.github.io/CrispEmbed/nlp/#fa) or [Latin](https://crispstrobe.github.io/CrispEmbed/nlp/#la). Each language has a separate draft in memory. Selecting a language loads one Q8 model. Click a word to inspect its tag, segments, relation and any entity. A dashed outline identifies the head. The table numbers words from one. JSON preserves the native zero-based indices, self-headed roots and UTF-8 byte ranges.

A dedicated Web Worker calls the C++ and ggml pipeline through the C ABI. Text stays in the browser. The links to Crisp Diacritics select the relevant script without sending the draft. The models are experimental. Read the [evaluation and limitations](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/multilingual-corpora.md) before relying on predictions.

Choose [Qurʾanic Arabic](https://crispstrobe.github.io/CrispEmbed/nlp/#ar-tafsir) for the optional pointed-text model. See its [training and accuracy limits](../../docs/validation/nlp/arabic-tafsir/README.md).

Choose [Qurʾanic Arabic (contextual)](https://crispstrobe.github.io/CrispEmbed/nlp/#ar-tafsir-encoder) for the encoder trained on the same Tafsir labels. See the [two-seed report](../../docs/validation/nlp/tafsir-encoder/README.md) for coarse agreement on pointed and unpointed text.

General [Hebrew](https://crispstrobe.github.io/CrispEmbed/nlp/#he) accepts niqqud and returns the original spelling, literal segments and byte ranges. [Pointed Hebrew benchmark](../../docs/validation/nlp/hebrew-clitics/README.md#pointed-input-in-general-hebrew)

Choose [Biblical Hebrew](https://crispstrobe.github.io/CrispEmbed/nlp/#he-biblical) for the optional pointed-text checkpoint. The [training and evaluation report](../../docs/validation/nlp/hebrew-biblical/README.md) gives the limited stem-tag inventory, the two runs and the modern Hebrew checks. The browser verifies the optional checkpoint with its own hash.

For Biblical Hebrew, select [Biblical Hebrew (31 books)](https://crispstrobe.github.io/CrispEmbed/nlp/#he-biblical-library). This runtime preserves Hebrew vowel points and omits cantillation from that model’s POS input. [Corpus, benchmark and precision notes](../../docs/validation/nlp/hebrew-library/README.md)

Choose **Biblical Hebrew (31 books, names)** to include the optional proper-name dictionary. [Try the example](https://crispstrobe.github.io/CrispEmbed/nlp/#he-biblical-library-names) · [Benchmark and data credits](../../docs/validation/nlp/hebrew-names/README.md)

Choose **Biblical Hebrew (expanded POS)** for the release with additional particle and participle supervision. [Try the example](https://crispstrobe.github.io/CrispEmbed/nlp/#he-biblical-expanded) · [Benchmark](../../docs/validation/nlp/hebrew-expanded/README.md)

Choose **Biblical Hebrew (clitics)** to inspect the POS of literal components and preserve the original cantillation. [Try the example](https://crispstrobe.github.io/CrispEmbed/nlp/#he-biblical-clitics) · [Benchmark](../../docs/validation/nlp/hebrew-clitics/README.md)

## Run all five languages offline

Download [CrispNLP-offline.zip](https://github.com/CrispStrobe/CrispEmbed/releases/download/crispnlp-wasm-v3-hebrew-pointed/CrispNLP-offline.zip) and [the SHA-256 checksum](https://github.com/CrispStrobe/CrispEmbed/releases/download/crispnlp-wasm-v3-hebrew-pointed/CrispNLP-offline.zip.sha256). With Python 3 installed, run

```sh
shasum -a 256 -c CrispNLP-offline.zip.sha256
unzip CrispNLP-offline.zip
cd CrispNLP-offline
python3 -m http.server 8100 --bind 127.0.0.1 --directory site
```

Open [the local explorer](http://127.0.0.1:8100/) in a current browser with WebAssembly SIMD and module workers. Keep the terminal open. Press Ctrl+C to stop the server. Analysis uses the local model files. External reference links and the separate Arabic vowel playground need internet access.

## Use the native library

[CrispNLP](https://github.com/CrispStrobe/CrispNLP) builds a C++17 library
and CLI around the standalone CrispEmbed target. It pins a runtime checkout
with `tools/arabic_nlp` and uses the same five model hashes as this demo.
Follow its build instructions, then run these commands from that checkout.

```sh
build/runtime/crisp-ar --language la --model inputs/la.gguf 'Marcus in horto librum legit.'
build/crispnlp analyze la --model inputs/la.gguf --format native 'Marcus in horto librum legit.'
```

The second command requests the original CrispEmbed document. Omit
`--format native` to see additional readings, entities and noun chunks.
The browser uses the published WASM release and does not load native
morphology models or CrispFolio dictionaries.

## Build from source

Use the [runtime source](https://github.com/CrispStrobe/CrispEmbed/tree/crispnlp-wasm-v3-hebrew-pointed) with Emscripten 6.0.2 activated. From its root run

```sh
git submodule update --init ggml
bash examples/wasm-nlp/build.sh
python examples/wasm-nlp/stage.py build-wasm-nlp/site
python -m http.server 8100 --bind 127.0.0.1 --directory build-wasm-nlp/site
```

Open `http://127.0.0.1:8100/` in a browser with WebAssembly SIMD and module workers. The server must serve `.mjs` as JavaScript and `.wasm` as WebAssembly. Web Crypto requires HTTPS or localhost. Heap growth is enabled. Fixed views avoid passing resizable buffers to the browser's UTF-8 decoder.

To verify the result with Python Playwright and Chromium available, run in another shell

```sh
cmake -S tools/arabic_nlp -B build-nlp -DCMAKE_BUILD_TYPE=Release
cmake --build build-nlp --target crisp-ar
python examples/wasm-nlp/smoke.py http://127.0.0.1:8100/ build-wasm-nlp/site build-nlp/crisp-ar
```

Pass `--arabic-contract` to check the Arabic fixture alone, using the same native and WebAssembly revision. It compares original written-token offsets and literal clitic POS with the desktop adapters' fixture. [Arabic output contract](../../docs/validation/nlp/arabic-joint-review/README.md#runtime-contract)

The check compares each exported document against the native helper for one and two copies of each example, exercises selection and reset, and checks narrow layouts. This measures implementation agreement. It does not measure linguistic accuracy.

Pages uses the [published runtime](https://github.com/CrispStrobe/CrispEmbed/releases/tag/crispnlp-wasm-v3-hebrew-pointed) and checks both files against `runtime.sha256`. The [model manifest](models.json) pins the same five default downloads as the desktop tools. Staging and browser loading each verify the model hash. [Model credits and licenses](https://huggingface.co/cstr/CrispNLP-GGUF) apply. The Pages workflow can reuse a previous successful main deployment's OCR artifact for an NLP-only update. Leave the input empty when the OCR runtime changes.
