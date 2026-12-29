#!/usr/bin/env bash
# Export the learned heads and measure Q8 on the sealed historical and modern panels.
set -euo pipefail
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for checkpoint in context-vowel-*/final.pt; do
    arm=${checkpoint%/final.pt}
    python tools/nlp/export_v3.py he he_v2_md-f32.gguf "$arm/he-f32.gguf" \
      --compact "$checkpoint" --split he.split.pt
    build/crispembed-quantize "$arm/he-f32.gguf" "$arm/he-q8.gguf" q8_0 \
      --tensor-type mixer.weight=f32 --tensor-type arc.weight=f32 --tensor-type labels.weight=f32 \
      >"$arm/quant.log" 2>&1
    python tools/nlp/pos_parity.py build/eval-crisp-ar he "$arm/parity.json" \
      "$arm"/he-{f32,q8}.gguf --compact "$checkpoint" --split he.split.pt \
      --diff build/crispembed-diff-arabic
done
python tools/nlp/hebrew_context_vowel_eval.py
