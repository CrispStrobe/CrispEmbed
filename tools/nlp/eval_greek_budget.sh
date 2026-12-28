#!/usr/bin/env bash
# Evaluate the last update in each arm, without picking an epoch on test.
set -euo pipefail
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=1
for arm in "$@"; do
    case "$arm" in capped|full|edition|focused|focal) ;; *) exit 2 ;; esac
    checkpoint=$arm/grc.final.pt
    python tools/nlp/export_v3.py grc grc_v2_md-f32.gguf "$arm/grc-f32.gguf" --compact "$checkpoint"
    build/crispembed-quantize "$arm/grc-f32.gguf" "$arm/grc-q8.gguf" q8_0 --tensor-type arc.weight=f16 >"$arm/quant.log" 2>&1
    python tools/nlp/pos_parity.py build/eval-crisp-ar grc "$arm/parity.json" \
        "$arm"/grc-{f32,q8}.gguf --compact "$checkpoint" --diff build/crispembed-diff-arabic
    python tools/nlp/precision_v3.py build "$arm" --repair-q8
done
