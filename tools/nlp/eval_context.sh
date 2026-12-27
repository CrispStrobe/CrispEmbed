#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=1 CRISPEMBED_ARABIC_NLP=1
lang=$1
split=()
keep=()
case "$lang" in
    ar) test_set=padt; keep=(--tensor-type arc.weight=f16) ;;
    he) test_set=iahlt-knesset ;;
    grc) test_set=perseus; keep=(--tensor-type arc.weight=f16) ;;
    fa) test_set=perdt; keep=(--tensor-type labels.weight=f16) ;;
    la) test_set=ittb ;;
    *) exit 2 ;;
esac
dir=context/$lang
model="$dir/$lang"
case "$lang" in
    ar|he|fa)
        splitter="$lang.split.pt"
        if [[ -f "$dir/split.pt" ]]; then splitter="$dir/split.pt"; fi
        split=(--split "$splitter")
        ;;
esac
python - "$dir" "$test_set.jsonl" <<'PYTHON'
import sys
from pathlib import Path
from report_context import baseline, check, digest, read
folder = Path(sys.argv[1])
run = read(folder / "dev.json")
check(run["selected"] > 0 and run["weights"] == digest(folder/"best.pt"), "no selected checkpoint")
splitter = folder / "split.pt"
if not splitter.exists():
    splitter = Path(folder.name + ".split.pt")
if folder.name in ("ar", "fa", "he"):
    check(run["splitter"] == digest(splitter), "wrong splitter for selected checkpoint")
original = baseline(folder.name)
check(digest(Path(sys.argv[2])) == original["paired"]["sha256"]["data"], "wrong test set")
PYTHON
python tools/nlp/export_v3.py "$lang" "${lang}_v2_md-f32.gguf" "$model-f32.gguf" "${split[@]}" --compact "$dir/best.pt"
build/crispembed-quantize "$model-f32.gguf" "$model-q8.gguf" q8_0 "${keep[@]}" >"$dir/quant.log" 2>&1
sha256sum "$model"-*.gguf > "$dir/sha256.txt"
python tools/nlp/pos_parity.py build/eval-crisp-ar "$lang" "$dir/parity.json" "$model"-{f32,q8}.gguf "${split[@]}" --compact "$dir/best.pt" --diff build/crispembed-diff-arabic
python tools/nlp/precision_v3.py build "$dir" --repair-q8
python tools/nlp/eval_v3.py build/eval-crisp-ar "$lang" "$test_set.jsonl" "$dir/test.json" "$model-q8.gguf"
python tools/nlp/eval_spans.py build/eval-crisp-ar "$lang" data "$dir/spans.json" "$model-q8.gguf"
python tools/nlp/paired_pos.py "$lang" build/eval-crisp-ar "$test_set.jsonl" "baseline/$lang.gguf" "$model-q8.gguf" "$dir/paired.json"
