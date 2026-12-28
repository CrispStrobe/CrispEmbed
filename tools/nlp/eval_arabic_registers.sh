#!/usr/bin/env bash
# Export the POS continuation with the unchanged splitter and v2 syntax and entity heads.
set -euo pipefail
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=1
for d in "$@"; do
    case "$d" in control|entities|modern|joint|split-control|split-distill) ;; *) exit 2 ;; esac
    python tools/nlp/export_v3.py ar ar_v2_md-f32.gguf "$d/ar-f32.gguf" \
        --compact "$d/final.pt" --split ar.split.pt
    build/crispembed-quantize "$d/ar-f32.gguf" "$d/ar-q8.gguf" q8_0 \
        --tensor-type arc.weight=f16 >"$d/quant.log" 2>&1
    python tools/nlp/pos_parity.py build/eval-crisp-ar ar "$d/parity.json" \
        "$d"/ar-{f32,q8}.gguf --compact "$d/final.pt" --split ar.split.pt \
        --diff build/crispembed-diff-arabic
    python tools/nlp/precision_v3.py build "$d" --repair-q8
    sha256sum "$d"/ar-{f32,q8}.gguf >"$d/sha256.txt"
done
