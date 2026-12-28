#!/usr/bin/env bash
# Export and check both Hebrew library endpoints.
set -euo pipefail
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=1
for d in 291229 291230; do
    python tools/nlp/export_v3.py he he_v2_md-f32.gguf "$d/he-f32.gguf" \
        --compact "$d/final.pt" --split he.split.pt
    build/crispembed-quantize "$d/he-f32.gguf" "$d/he-q8.gguf" q8_0 >"$d/quant.log" 2>&1
    python tools/nlp/pos_parity.py build/eval-crisp-ar he "$d/parity.json" \
        "$d"/he-{f32,q8}.gguf --compact "$d/final.pt" --split he.split.pt \
        --diff build/crispembed-diff-arabic
    python tools/nlp/precision_v3.py build "$d" --repair-q8
done
python tools/nlp/hebrew_library_check.py
python tools/nlp/hebrew_library_precision.py
