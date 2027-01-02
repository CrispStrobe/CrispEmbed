#!/bin/sh
# Usage: sh tools/greco_roman_build.sh LLAMA_CPP_B13729_SOURCE B13729_BINARY_DIRECTORY
set -eu
src=$1
lib=$2
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -I"$src/include" -I"$src/ggml/include" \
    "$root/src/greco_roman.cpp" -L"$lib" -Wl,-rpath,'$ORIGIN' \
    -lllama -lggml -lggml-base -o "$lib/greco-roman"
