#!/usr/bin/env bash
# Hold seed, epochs and evaluation constant while restoring the v3 sample caps.
set -euo pipefail
export PYTHONPATH=../tools/nlp:../tools/arabic_nlp OMP_NUM_THREADS=1 CRISPEMBED_ARABIC_NLP=1
mkdir control
cd control
ln -s ../grc.expand.jsonl ../grc.expand.jsonl.receipt.json .
python - <<'PY'
import hashlib
import json
from pathlib import Path

pin = json.loads(Path("../docs/validation/nlp/v3/grc.expand.jsonl.receipt.json").read_text())
if hashlib.sha256(Path("grc.expand.jsonl").read_bytes()).hexdigest() != pin["output_sha256"]:
    raise ValueError("the control requires the original training sample")
PY
python ../tools/nlp/train_pos.py grc --epochs 14
python ../tools/nlp/export_v3.py grc ../grc_v2_md-f32.gguf grc-f32.gguf --compact grc.pos.pt
../build/crispembed-quantize grc-f32.gguf grc-q8.gguf q8_0 --tensor-type arc.weight=f16 >quant.log 2>&1
sha256sum grc-*.gguf >sha256.txt
python ../tools/nlp/pos_parity.py ../build/eval-crisp-ar grc parity.json grc-{f32,q8}.gguf --compact grc.pos.pt --diff ../build/crispembed-diff-arabic
python ../tools/nlp/eval_v3.py ../build/eval-crisp-ar grc ../perseus.jsonl test.json grc-q8.gguf
python ../tools/nlp/eval_spans.py ../build/eval-crisp-ar grc ../data spans.json grc-q8.gguf
python ../tools/nlp/paired_pos.py grc ../build/eval-crisp-ar ../perseus.jsonl ../baseline/grc_v3_md-q8_0.gguf grc-q8.gguf paired.json
python ../tools/nlp/paired_pos.py grc ../build/eval-crisp-ar ../perseus.jsonl grc-q8.gguf ../wider/grc-q8.gguf coverage.json
