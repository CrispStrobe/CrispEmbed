#!/usr/bin/env bash
# From the repository root, with the ggml submodule and emsdk installed.
set -euo pipefail
out=${1:-build-wasm-diacritizer}
emcmake cmake -S tools/diacritics -B "$out" -DCMAKE_BUILD_TYPE=Release \
  -DEMSCRIPTEN_SYSTEM_PROCESSOR=wasm -DCRISPEMBED_DIACRITIZER_STATIC=ON \
  -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_BLAS=OFF -DGGML_LLAMAFILE=OFF \
  -DCMAKE_C_FLAGS="-msimd128" -DCMAKE_CXX_FLAGS="-msimd128 -fexceptions"
cmake --build "$out" --parallel "${JOBS:-2}" --target diacritizer-wasm
# Omit the whitespace-only lines' indentation emitted by emsdk.
python3 - "$out/vowel.mjs" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
p.write_text("\n".join(line.rstrip(" \t") for line in p.read_text().split("\n")).rstrip() + "\n")
PY
