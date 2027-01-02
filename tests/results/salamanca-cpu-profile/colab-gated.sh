#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
trap 'rc=$?; printf "%s\n" "$rc" > gated.status' EXIT
for ((i=0;i<180;i++)); do
    if [[ -s run.status ]]; then break; fi
    sleep 2
done
[[ -s evidence/matched.json && -s canine-f32.gguf && -x canine-release ]]
curl -fsSL --retry 2 --max-time 180 'https://huggingface.co/cstr/canine-salamanca-boundary-GGUF/resolve/a621f799ee21871350a775666eac6e54e84235ae/canine-salamanca-boundary-Q8_0.gguf' -o canine.gguf
dir="$PWD/build-release/src"
g++ -std=c++17 -O3 -Wno-unused-result -pthread -Irepo/src -Iggml/include \
    repo/tools/salamanca_canine_main.cpp gated-canine.cpp repo/src/core/gguf_loader.cpp \
    -L"$dir" -Wl,-rpath,"$dir" -lggml -lggml-base -lggml-cpu -o canine-gated
python3 -u colab-gated.py
