#!/usr/bin/env bash
# Build the isolated CPU probes against the worktree ggml pin. No runtime registration.
set -euo pipefail
out=${1:?usage: bash tools/nuqta_ocr_probe_build.sh EMPTY_BUILD_DIRECTORY [--grouped-only|--4b]}
mkdir -p "$out"
out=$(cd "$out" && pwd)
cd "$(dirname "$0")/.."
cmake -S ggml -B "$out/ggml" -DGGML_NATIVE=OFF -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF \
    -DGGML_BLAS=OFF -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$out/ggml" -j3 --target ggml
flags=(-std=c++17 -O2 -Isrc -Iggml/include -fopenmp -pthread)
mapfile -t libs < <(find "$out/ggml" -name 'libggml*.a')
link=(-Wl,--start-group "${libs[@]}" -Wl,--end-group -ldl)
build() {
    local target=$1
    shift
    "${CXX:-g++}" "${flags[@]}" "$@" "${link[@]}" -o "$out/$target"
}
if [[ ${2:-} == --grouped-only ]]; then
    build test-nuqta-ocr-grouped tests/test_nuqta_ocr_grouped.cpp src/qwen35_delta.cpp src/lighton4b_physical_gdn_source_ops.cpp
    exit 0
fi
build crispembed-quantize tools/quantize.cpp
build test-nuqta-ocr-tokenizer tests/test_nuqta_ocr_tokenizer.cpp
build test-qwen35-delta tests/test_qwen35_delta.cpp src/qwen35_delta.cpp src/lighton4b_physical_gdn_source_ops.cpp
if [[ ${2:-} == --4b ]]; then
    flags+=(-DCRISPEMBED_NUQTA_4B_PROBE)
fi
build test-nuqta-ocr-diff tests/test_nuqta_ocr_diff.cpp \
    src/qwen35_{attention,decoder,delta,linear,vision,norm,positions,profile,image}.cpp \
    src/core/gguf_loader.cpp src/lighton4b_physical_{f16_attention,gdn_source_ops,q6_tiled}.cpp
