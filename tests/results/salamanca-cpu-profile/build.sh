#!/usr/bin/env bash
set -euo pipefail
build_ggml() {
    local variant=$1
    local llamafile=$2
    local openmp=$3
    cmake -S ggml -B "build-$variant" -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF \
        -DGGML_NATIVE=OFF -DGGML_LLAMAFILE="$llamafile" -DGGML_OPENMP="$openmp" \
        -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=OFF \
        -DGGML_BLAS=OFF -DCMAKE_BUILD_TYPE=Release > "build-$variant.log" 2>&1
    cmake --build "build-$variant" --target ggml ggml-cpu -j2 >> "build-$variant.log" 2>&1
}
link_canine() {
    local library=$1
    local output=$2
    local source=$3
    local dir="$PWD/build-$library/src"
    g++ -std=c++17 -O3 -Wno-unused-result -pthread -Irepo/src -Iggml/include \
        repo/tools/salamanca_canine_main.cpp "repo/src/$source" repo/src/core/gguf_loader.cpp \
        -L"$dir" -Wl,-rpath,"$dir" -lggml -lggml-base -lggml-cpu -o "$output"
}
case "$1" in
old) build_ggml old OFF ON; link_canine old canine-old salamanca_canine.cpp ;;
release) build_ggml release ON OFF; link_canine release canine-release salamanca_canine.cpp ;;
llamafile) build_ggml llamafile ON ON; link_canine llamafile canine-llamafile salamanca_canine.cpp ;;
repacked) link_canine release canine-repacked test_repacked_canine.cpp ;;
profile) build_ggml profile ON OFF; link_canine profile canine-profile profile_canine.cpp ;;
esac
