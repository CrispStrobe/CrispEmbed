#!/bin/sh
# Usage: sh tools/nuqta_ocr_build.sh LLAMA_CPP_B13729_SOURCE B13729_BINARY_DIRECTORY
set -eu
src=$1
lib=$2
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -I"$src/include" -I"$src/ggml/include" \
    -I"$src/tools/mtmd" "$root/src/nuqta_ocr.cpp" -L"$lib" -Wl,-rpath,'$ORIGIN' \
    -lmtmd -lllama -lggml -lggml-base -o "$lib/nuqta-ocr"
