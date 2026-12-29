#!/usr/bin/env bash
# Export the trained historical specialist experiments for the native evaluator.
set -euo pipefail
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
arms=(specialist-control specialist-gold specialist-lexical)
if test -s specialist-silver/training.json; then
    arms+=(specialist-silver)
fi
for arm in "${arms[@]}"; do
    python tools/nlp/export_v3.py he he_v2_md-f32.gguf "$arm/he-f32.gguf" \
      --compact "$arm/final.pt" --split he.specialist-split.pt
    build/crispembed-quantize "$arm/he-f32.gguf" "$arm/he-q8.gguf" q8_0 \
      --tensor-type mixer.weight=f32 --tensor-type arc.weight=f32 --tensor-type labels.weight=f32 \
      >"$arm/quant.log" 2>&1
    python tools/nlp/pos_parity.py build/eval-crisp-ar he "$arm/parity.json" \
      "$arm"/he-{f32,q8}.gguf --compact "$arm/final.pt" --split he.specialist-split.pt \
      --diff build/crispembed-diff-arabic
done
python tools/nlp/hebrew_specialist_eval.py
selected=$(python -c 'import json; print(json.load(open("he.specialist-native.json"))["selected_on_hachinuch"])')
python tools/nlp/hebrew_clitic_eval.py "$selected/he-q8.gguf" he.specialist-biblical.json
python tools/nlp/hebrew_specialist_ablation.py
python - "${arms[@]}" <<'PY'
import json
from pathlib import Path
import sys

import gguf

required = {"mixer.weight", "arc.weight", "labels.weight", "split.table", "split.head", "split.bias"}
precision = {}
for arm in sys.argv[1:]:
    model = gguf.GGUFReader(Path(arm, "he-q8.gguf"))
    types = {t.name: t.tensor_type.name for t in model.tensors if t.name in required}
    assert types == dict.fromkeys(required, "F32"), (arm, types)
    precision[arm] = types
Path("he.specialist-precision.json").write_text(json.dumps(precision, indent=2) + "\n")
PY
