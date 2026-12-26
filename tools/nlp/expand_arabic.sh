#!/usr/bin/env bash
set -euo pipefail
mkdir plain
cd plain
export PYTHONPATH=../tools/nlp:../tools/arabic_nlp OMP_NUM_THREADS=1 CRISPEMBED_ARABIC_NLP=1
python ../tools/nlp/arabic_components.py
python ../tools/nlp/train_pos.py ar --epochs 14
python ../tools/nlp/export_v3.py ar ../ar_v2_md-f32.gguf ar-f32.gguf --compact ar.pos.pt --split ../ar.split.pt
../build/crispembed-quantize ar-f32.gguf ar-q8.gguf q8_0 --tensor-type arc.weight=f16 >quant.log 2>&1
sha256sum ar-*.gguf >sha256.txt
python ../tools/nlp/pos_parity.py ../build/eval-crisp-ar ar parity.json ar-{f32,q8}.gguf --compact ar.pos.pt --split ../ar.split.pt --diff ../build/crispembed-diff-arabic
python ../tools/nlp/eval_v3.py ../build/eval-crisp-ar ar ../padt.jsonl test.json ar-q8.gguf
python ../tools/nlp/eval_spans.py ../build/eval-crisp-ar ar ../data spans.json ar-q8.gguf
python ../tools/nlp/paired_pos.py ar ../build/eval-crisp-ar ../padt.jsonl ../baseline/ar_v3_md-q8_0.gguf ar-q8.gguf paired.json
