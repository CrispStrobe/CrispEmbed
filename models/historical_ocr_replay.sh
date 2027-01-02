#!/usr/bin/env bash
# Run in a scratch directory with the pinned inputs and a CPU build of crispembed-quantize.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
build=${BUILD_DIR:-$repo/build}
export LD_LIBRARY_PATH="$build/ggml/src:${LD_LIBRARY_PATH:-}"
export CRISPEMBED_PPOCRV6_GRAPH=1 CRISPEMBED_PPOCRV6_GRAPH_ACCEPT=1
export CRISPEMBED_PPOCRV6_GRAPH_DEBUG=1 CRISPEMBED_PPOCRV6_WIDTH_BUCKET=0
unset CRISPEMBED_DIFF_COS_THRESHOLD
pp=(greek fraktur antiqua)
python "$repo/models/historical_ocr_reference.py" "${pp[@]}" pg --font "${FONT:-DejaVuSerif.ttf}"
python "$repo/models/convert_historical_ocr.py" --fp32 "${pp[@]}"
python "$repo/models/convert_historical_ocr.py" pg
for kind in pg pp; do
    extra=()
    if [[ $kind == pp ]]; then extra+=("$repo/src/ppocrv6_ocr.cpp"); fi
    "${CXX:-c++}" -std=c++17 -O1 -I "$repo/src" -I "$repo/ggml/include" \
        "$repo/models/historical_ocr_$kind.cpp" "$repo/src/core/gguf_loader.cpp" "${extra[@]}" \
        -L "$build/ggml/src" -lggml -lggml-cpu -lggml-base -pthread -ldl -o "$kind-run"
done
check_pp() {
    PPOCRV6_REF=$1-ref.gguf ./pp-run "$1-$2.gguf" "$1.raw" > "$1-$2.txt" 2> "$1-$2.log"
    grep -E 'cos=' "$1-$2.log"
    [[ $(grep -c 'cos=.*PASS' "$1-$2.log") == 13 ]]
    ! grep -q 'FAIL' "$1-$2.log" || return 1
    diff -u "$1.expected" "$1-$2.txt"
}
check_pg() {
    ./pg-run "pg-$1.gguf" pg.raw pg-ref.gguf > "pg-$1.txt"
    diff -u pg.expected "pg-$1.txt"
}
for m in "${pp[@]}"; do check_pp "$m" f32; done
check_pg f16
for m in "${pp[@]}"; do
    "$build/crispembed-quantize" "$m-f32.gguf" "$m-q8.gguf" q8_0 --ppocrv6-q8-head
    check_pp "$m" q8
done
"$build/crispembed-quantize" pg-f16.gguf pg-q8.gguf q8_0 --tensor-type 'head.weight=f32' \
    --tensor-type 'pos.*=f16' --tensor-type 'cnn.*=f16' --tensor-type 'collapse.weight=f16' \
    --tensor-type 'blk.*.dw.weight=f16'
check_pg q8
