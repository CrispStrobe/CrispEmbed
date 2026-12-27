#!/usr/bin/env bash
# Run from a hosted checkout with build/ and the model inputs at its root.
set -euo pipefail
export OMP_NUM_THREADS=1
lang=${1:?language}
split=()
keep=()
case "$lang" in
    ar) test_set=padt; keep=(--tensor-type arc.weight=f16) ;;
    he) test_set=iahlt-knesset ;;
    fa) test_set=perdt; keep=(--tensor-type labels.weight=f16) ;;
    grc) test_set=perseus; keep=(--tensor-type arc.weight=f16) ;;
    la) test_set=ittb ;;
    *) exit 2 ;;
esac
case "$lang" in
    ar|he|fa) split=(--split "$lang.split.pt") ;;
esac
out="v3/$lang"
if [[ "${2:-}" == compact ]];then
    out="compact/$lang"
    split+=(--compact "$lang.pos.pt")
fi
mkdir -p "$out"
base="$out/${lang}_v3_md"
python tools/nlp/export_v3.py "$lang" "${lang}_v2_md-f32.gguf" "$base-f32.gguf" "${split[@]}"
for format in f16 q8_0 q4_0; do
    build/crispembed-quantize "$base-f32.gguf" "$base-$format.gguf" "$format" "${keep[@]}" > "$out/$format.log" 2>&1
done
sha256sum "$base"-*.gguf > "$out/sha256.txt"
python tools/nlp/pos_parity.py build/eval-crisp-ar "$lang" "$out/parity.json" "$base"-{f32,f16,q8_0,q4_0}.gguf "${split[@]}" --diff build/crispembed-diff-arabic
python tools/nlp/eval_v3.py build/eval-crisp-ar "$lang" "$test_set.jsonl" "$out/test.json" "$base-q8_0.gguf"
