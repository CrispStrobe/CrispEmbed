#!/usr/bin/env bash
set -euo pipefail
mkdir wider
cd wider
export PYTHONPATH=../tools/nlp:../tools/arabic_nlp OMP_NUM_THREADS=1 CRISPEMBED_ARABIC_NLP=1
python ../tools/nlp/greek_source.py --all-training
python - <<'PY'
import json
from pathlib import Path


def held(path):
    return [line for line in Path(path).read_bytes().splitlines() if json.loads(line)[0] != "train"]


if held("grc.raw") != held("../grc.raw"):
    raise ValueError("Greek holdout changed")
PY
python ../tools/nlp/classical_pos.py grc --exclude ../perseus.jsonl
python ../tools/nlp/train_pos.py grc --epochs 14
python ../tools/nlp/export_v3.py grc ../grc_v2_md-f32.gguf grc-f32.gguf --compact grc.pos.pt
../build/crispembed-quantize grc-f32.gguf grc-q8.gguf q8_0 --tensor-type arc.weight=f16 >quant.log 2>&1
sha256sum grc-*.gguf >sha256.txt
python ../tools/nlp/pos_parity.py ../build/eval-crisp-ar grc parity.json grc-{f32,q8}.gguf --compact grc.pos.pt --diff ../build/crispembed-diff-arabic
python ../tools/nlp/eval_v3.py ../build/eval-crisp-ar grc ../perseus.jsonl test.json grc-q8.gguf
python ../tools/nlp/eval_spans.py ../build/eval-crisp-ar grc ../data spans.json grc-q8.gguf

python ../tools/nlp/precision_v3.py ../build . --repair-q8
mixed=grc_v3_md-mixed.gguf
if test -f "$mixed";then
    python ../tools/nlp/pos_parity.py ../build/eval-crisp-ar grc mixed-parity.json "$mixed" --compact grc.pos.pt --diff ../build/crispembed-diff-arabic
    python ../tools/nlp/eval_v3.py ../build/eval-crisp-ar grc ../perseus.jsonl mixed-test.json "$mixed"
    python ../tools/nlp/eval_spans.py ../build/eval-crisp-ar grc ../data mixed-spans.json "$mixed"
fi
