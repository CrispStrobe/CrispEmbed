#!/usr/bin/env bash
# Run from the checkout root after preparing source texts, models and exclusions.
set -euo pipefail
export OMP_NUM_THREADS=1 PYTHONPATH=tools/nlp:tools/arabic_nlp
lang=${1:?language}
split=()
keep=()
gold=()
case "$lang" in
    ar) test_set=padt; keep=(--tensor-type arc.weight=f16) ;;
    he) test_set=iahlt-knesset; gold=(--gold-he data) ;;
    fa) test_set=perdt; keep=(--tensor-type labels.weight=f16) ;;
    grc) test_set=perseus; keep=(--tensor-type arc.weight=f16) ;;
    la) test_set=ittb ;;
    *) exit 2 ;;
esac
test -s "$test_set.jsonl"
case "$lang" in
    ar|he|fa)
        split=(--split "$lang.split.pt")
        python tools/nlp/expand_train.py "$lang" --components --out "$lang.components.jsonl" "${gold[@]}" --exclude "$test_set.jsonl" ;;
    grc|la)
        python tools/nlp/classical_pos.py "$lang" --exclude "$test_set.jsonl" ;;
esac
python tools/nlp/refine_pos.py "$lang"
dir="refined/$lang"
mkdir -p "$dir"
cp "$lang.refined.json" "$dir/"
if ! python -c 'import json,sys;sys.exit(not json.load(open(sys.argv[1]))["selected"])' "$lang.refined.json";then
    echo "Retain v3 on development results"
    exit 0
fi
model="$dir/$lang"
python tools/nlp/export_v3.py "$lang" "${lang}_v2_md-f32.gguf" "$model-f32.gguf" "${split[@]}" --compact "$lang.refined.pt"
build/crispembed-quantize "$model-f32.gguf" "$model-q8.gguf" q8_0 "${keep[@]}" >"$dir/quant.log" 2>&1
sha256sum "$model"-*.gguf > "$dir/sha256.txt"
python tools/nlp/pos_parity.py build/eval-crisp-ar "$lang" "$dir/parity.json" "$model"-{f32,q8}.gguf "${split[@]}" --compact "$lang.refined.pt" --diff build/crispembed-diff-arabic
python tools/nlp/eval_v3.py build/eval-crisp-ar "$lang" "$test_set.jsonl" "$dir/test.json" "$model-q8.gguf"
python tools/nlp/eval_spans.py build/eval-crisp-ar "$lang" data "$dir/spans.json" "$model-q8.gguf"
