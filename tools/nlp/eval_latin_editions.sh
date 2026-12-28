#!/usr/bin/env bash
# Export the fixed-budget Latin checkpoints. Keep the same Q8_0 settings as the release.
set -euo pipefail
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=1
for d in "$@"; do
    case "$d" in control|editions|names) ;; *) exit 2 ;; esac
    python tools/nlp/export_v3.py la la_v2_md-f32.gguf "$d/la-f32.gguf" --compact "$d/final.pt"
    build/crispembed-quantize "$d/la-f32.gguf" "$d/la-q8.gguf" q8_0 >"$d/quant.log" 2>&1
    python tools/nlp/pos_parity.py build/eval-crisp-ar la "$d/parity.json" \
        "$d"/la-{f32,q8}.gguf --compact "$d/final.pt" --diff build/crispembed-diff-arabic
    python tools/nlp/precision_v3.py build "$d" --repair-q8
    sha256sum "$d"/la-{f32,q8}.gguf >"$d/sha256.txt"
done
