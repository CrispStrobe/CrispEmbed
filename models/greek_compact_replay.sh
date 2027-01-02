#!/usr/bin/env bash
# Run in the pinned toolkit root after downloading the x1 codec and weights under assets/.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
build=${BUILD_DIR:-$repo/build}
export LD_LIBRARY_PATH="$build/ggml/src:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD:${PYTHONPATH:-}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset CRISPEMBED_DIFF_COS_THRESHOLD
python "$repo/models/greek_compact_reference.py" assets out --font "${FONT:-DejaVuSerif.ttf}"
"${CXX:-c++}" -std=c++17 -DGREEK_COMPACT_DIFF -O1 -I "$repo/src" -I "$repo/ggml/include" \
    "$repo/src/greek_compact.cpp" "$repo/src/core/gguf_loader.cpp" \
    -L "$build/ggml/src" -lggml -lggml-cpu -lggml-base -pthread -ldl -o out/greek-compact
check_model() {
    for i in 0 1 2 3; do
        out/greek-compact "out/$1.gguf" --ref "out/line$i.gguf" > "out/$1-$i.expected"
        out/greek-compact "out/$1.gguf" --gray "out/line$i.gray" > "out/$1-$i.txt"
        diff -u "out/$1-$i.expected" "out/$1-$i.txt"
        diff -u "out/line$i.txt" "out/$1-$i.txt"
    done
}
check_model compact
"$build/crispembed-quantize" out/compact.gguf out/q8.gguf q8_0 \
    --tensor-type '*conv.weight=f32' --tensor-type 'head.weight=f32'
check_model q8
