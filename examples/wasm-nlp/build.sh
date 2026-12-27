#!/usr/bin/env bash
# From the repository root with emsdk activated and the ggml submodule present.
set -euo pipefail
build=${1:-build-wasm-nlp}
emcmake cmake -S tools/arabic_nlp -B "$build" -DCMAKE_BUILD_TYPE=Release \
  -DEMSCRIPTEN_SYSTEM_PROCESSOR=wasm -DBUILD_TESTING=OFF \
  -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_BLAS=OFF -DGGML_LLAMAFILE=OFF \
  -DCMAKE_C_FLAGS="-msimd128" -DCMAKE_CXX_FLAGS="-msimd128 -fexceptions"
cmake --build "$build" --parallel "${JOBS:-2}" --target crispnlp-wasm
mkdir -p "$build/site"
cp "$build"/crispnlp.{mjs,wasm} examples/wasm-nlp/*.{html,css,js,json,svg} "$build/site/"
