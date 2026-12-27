# CrispArabic

[Arabic vowel restoration](validation/nlp/vowels/README.md) uses the separate diacritizer API. Its experimental Q8 model runs with `crispembed --diacritize crisp-tashkeel --skip-marked-words "قَال محمد"`. The linked experiments include Quranic word analyses from the Tafsir Center.

CrispArabic adds a C++17 Arabic document pipeline to CrispEmbed. The tokenizer runs without weights. Add local GGUF heads, Camel Morph, Ichkil, or a full CrispEmbed encoder independently. Python is only needed to train, download through the helper, or run the Python binding.

Start with [`nlp-ar-v3-continued`](multilingual-corpora.md) for corpus-trained POS, entity and dependency predictions. The [v2 models](https://huggingface.co/cstr/CrispArabic-GGUF/tree/1d345ce2ce33caa2e0407d26381e6e536f4e35df) use a shared contextual layer and distance-sensitive head scoring. See [training data and limitations](arabic-training.md), [held-out scores](../PERFORMANCE.md) and [the other four languages](multilingual-corpora.md). Check ambiguous analyses manually, especially for Classical Arabic. The original `ar-core-*` fixtures trained on 20 examples remain available for integration testing.

## Build and run

Fresh desktop builds include this pipeline by default. Set `-DCRISPEMBED_ARABIC_NLP=ON` once if an existing CMake cache still has it off. Use `-DCRISPEMBED_ARABIC_NLP=OFF` to omit the pipeline or `CRISPEMBED_ARABIC_NLP=0` to disable it at runtime.

From a checkout with the pinned ggml submodule, build the full integration with

```sh
git submodule update --init ggml
cmake -S . -B build-ar -DGGML_NATIVE=OFF -DCRISPEMBED_NATIVE=OFF
cmake --build build-ar --target crisp-ar crispembed-cli crispembed-server crispembed-shared
build-ar/crispembed --arabic-nlp nlp-ar-v3-continued 'سافر أحمد إلى القاهرة.'
build-ar/crispembed-server --arabic-nlp nlp-ar-v3-continued --host 127.0.0.1 --port 8080
```

The main CLI and server accept the new `ar-v2-{sm,md,lg}-{precision}` names listed in the [precision table](../PERFORMANCE.md) and all twelve [v1 fixtures](https://huggingface.co/cstr/CrispArabic-GGUF/tree/192061afe17e17893450e14dc17910299bd55737) by registry name. Q4_K applies only to the v1 series. Use `--offline` to require cached models. POST a JSON object such as `{"text":"سافر أحمد إلى القاهرة."}` to `/arabic/analyze`. The server serializes calls on its context. Check `arabic_nlp` in `/health`.

For a smaller build with the same tagger, parser, Camel Morph and Ichkil, use

```sh
cmake -S tools/arabic_nlp -B build-lite -DGGML_NATIVE=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-lite --target crisp-ar test-crisp-ar test-crisp-tree
ctest --test-dir build-lite --output-on-failure
build-lite/crisp-ar 'أَيْنَ أحمد؟ في القاهرة.'
```

The dedicated `crisp-ar` CLI reads stdin or a single text argument and accepts local paths. Download only trusted weights. The resource helper verifies the manifest and each file. Camel Morph MSA v1.0 is CC BY 4.0, © 2024 New York University Abu Dhabi. Retain the bundled NOTICE and LICENSE. The smaller proofing-bin database omits patterns and D3 segmentations. Use noprob for those fields. Ichkil uses the Q8_0 export described in the [diacritics guide](diacritics.md).

```sh
python3 tools/arabic_nlp/resources.py arabic-data --variant noprob
build-lite/crisp-ar --manifest arabic-data/manifest.json \
  --sha256 96b949981e76c0d2b4892ec7aac1f1e519813ac6d55d4e39303d94822df68050 \
  --diacritizer arabic-data/ichkil.gguf 'وَبِكُتُبِهِمْ'
```

Add `--model FILE` for context scores. In the full build, `build-ar/tools/arabic_nlp/crisp-ar` also accepts `--encoder FILE` and `--ner FILE`. External NER replaces the small entity head. These options use CrispEmbed's existing model support and licenses. No other model weights are embedded in the new GGUF files.

## C++ and bindings

```cpp
#include "nlp/arabic.h"
#include <iostream>

int main() {
    crisparabic::Options options;
    options.model = "ar_v2_md-q8_0.gguf";
    crisparabic::Arabic pipeline(options);
    auto doc = pipeline.process("سافر أحمد إلى القاهرة.");
    for (const auto & token : doc)
        std::cout << token.text << " " << token.pos << " " << token.dep << "\n";
}
```

Link the CMake target `crisparabic` in the build tree. Reuse one instance per concurrent caller. With compatible encoder vectors, call `crisparabic::similarity(a, b)` for cosine similarity. The C functions in `src/crispembed.h` return context-owned JSON. Copy the string before another call or freeing the context.

- Python exposes `from crispembed import CrispArabic`. Use `with CrispArabic("ar_core_sm-q8_0.gguf") as nlp:` and call `nlp(text)` or iterate over `nlp.pipe(texts)`.
- Rust exposes `Arabic::new(ArabicOptions { model: path, ..Default::default() }, 1)` with Cargo feature `arabic`. Call `process` for JSON. A prebuilt library must include the same module.
- Dart exposes `CrispArabic(model: path)`. Call `process(text)` and `dispose()`. These bindings require an Arabic-enabled native library and the process environment gate.

## Output contract

Token and entity start/end offsets count UTF-8 bytes from the original text, with an exclusive end. Sentence pairs index tokens. A head is a document-wide zero-based token index. Roots point to themselves. A head or selected analysis of -1 means absent. Unavailable strings and arrays are empty.

The search key applies NFC, removes Arabic combining marks and tatweel, expands lam-alef ligatures and folds alef forms, alef maqsura and Arabic digits. Sentence breaks use punctuation and newlines. Invalid UTF-8 and embedded NUL are rejected. The new GGUF heads accept at most 512 surface tokens per sentence. The implementation scores prefixes, suffixes, the word and adjacent words through a shared tanh layer. It predicts 16 POS tags, 12 relation labels and four entity classes, including outside. Attachment uses a biaffine score and greedy rooted expansion. The small entity head labels single tokens. The syntax is surface-based and differs from treebanks that split clitics.

The analyzer retains alternate string-valued morphology features. Ranking compares supplied marks, predicted POS and predicted vocalization, with database order breaking ties. This is a heuristic. The raw D3 pattern and segments come from the selected analysis. For وَبِكُتُبِهِمْ the noprob database yields كِتَاب, root ك.ت.ب, and four segments وَ, بِ, كُتُبِ, هِم. The diacritized document remains separate from the source.

## Reproduce the v1 precision check

Use Python with NumPy, PyTorch and gguf 0.17.1. The native reference run used PyTorch 2.14.1 CPU. The standalone build uses portable ggml with no architecture-specific CrispEmbed compile flags. Use one inference thread.

```sh
cmake --build build-lite --target crispembed-diff-arabic crispembed-quantize test-crisp-ar test-crisp-tree crisp-ar
mkdir -p experiments
for size in sm md lg; do
  python3 tools/arabic_nlp/train.py "experiments/ar_core_$size.gguf" --size "$size" --reference experiments/ref.npz
  python3 tools/arabic_nlp/verify.py build-lite "experiments/ar_core_$size.gguf" experiments/ref.npz
done
python3 tools/arabic_nlp/precision.py build-lite experiments experiments/variants
```

For custom training data, pass `--data` in the [seed file format](../tools/arabic_nlp/seed.txt). The reference decoder and frozen panel are specific to the three supplied models. The [precision receipt](validation/crisparabic/precision.json) includes the plain and protected alternatives, actual tensor types, strict diagnostics, norms, differences and selected trial indices. The reference dumper reconstructs the PyTorch module from F32 weights. A separate export-time check compares the original training graph with native hidden states, labels and arcs. See [measurements](../PERFORMANCE.md#crisparabic-precision) for interpretation.

## Integration checks

For the corpus-trained models, run `python3 tools/arabic_nlp/check_server.py build-ar --v2`. Training and quantization steps are in [the training guide](arabic-training.md).

Run `python3 tools/arabic_nlp/check_server.py build-ar` on a networked test worker to verify registry downloads, offline reuse and the HTTP response. Run `python3 tools/arabic_nlp/check_bindings.py LIBRARY MODEL` with the checkout's Python package on PYTHONPATH. The companion Rust and Dart examples in that folder belong in the respective crate's examples directory and Dart package for execution. The Dart check used a standalone Dart SDK with the ffi package.

The medium mixed recipe can be reproduced directly with

```sh
build-lite/crispembed-quantize experiments/ar_core_md.gguf ar_core_md-q4_k.gguf q4_k \
  --tensor-type labels.weight=f16 --tensor-type arc.weight=q8_0
```

The [publication helper](../tools/arabic_nlp/publish.py) verifies every file against the checked-in receipt by default. Upload requires an explicit flag. Refit models need new measurements and updated pins before distribution.
