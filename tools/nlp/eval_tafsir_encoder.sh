#!/usr/bin/env bash
# Run from a prepared CrispEmbed continuation workspace after fitting.
set -euo pipefail
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
overrides=(--tensor-type arc.weight=f16)
for name in trans chars l0_0 l0_1 gate0 highway0 l1_0 l1_1 gate1 highway1 upos_hid upos_clf; do
  overrides+=(--tensor-type "pos.$name.weight=f16")
done
for arm in head characters encoder;do
  python tools/nlp/export_v3.py ar ar_v2_md-f32.gguf "$arm/ar-f32.gguf" --compact "$arm/final.pt" --split ar.split.pt
  build/crispembed-quantize "$arm/ar-f32.gguf" "$arm/ar-mixed.gguf" q8_0 "${overrides[@]}" >"$arm/quant.log" 2>&1
  python tools/nlp/pos_parity.py build/eval-crisp-ar ar "$arm/precision.json" "$arm/ar-f32.gguf" "$arm/ar-mixed.gguf" \
      --compact "$arm/final.pt" --split ar.split.pt --diff build/crispembed-diff-arabic
done
python -u tools/nlp/tafsir_encoder_check.py tafsir-aligned.jsonl encoder-comparison.json
echo PASS
