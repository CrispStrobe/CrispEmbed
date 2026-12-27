#!/usr/bin/env bash
# Evaluate the continuation or the matched hard-label control against distilled Q8.
set -euo pipefail
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=1
lang=${1:?language}
trial=${2:-refined}
case "$lang" in
    ar) test_set=padt; keep=arc.weight ;;
    fa) test_set=perdt; keep=labels.weight ;;
    *) exit 2 ;;
esac
case "$trial" in refined|hard) ;; *) exit 2 ;; esac
dir="followup/$trial/$lang"
mkdir -p "$dir"
python - "$lang" "$trial" <<'PY'
import json
from pathlib import Path
import sys
from refine_pos import digest

lang, trial = sys.argv[1:]
base = json.loads(Path("docs/validation/nlp/distilled/distillation.json").read_text())[lang]
record = json.loads(Path(f"{lang}.{trial}.json").read_text())
if record["parent"] != base["weights"] or record["input"] != base["input"] or record["splitter"] != base["splitter"]:
    raise ValueError("unexpected data, splitter or development reference")
if trial == "refined":
    dev = [item["correct"] for item in record["dev"]]
    if dev[0] != max(base["dev"]) or dev.index(max(dev)) != record["selected"] or record["selected"] == 0:
        raise ValueError("continuation failed development comparison")
elif record["baseline"] != max(base["dev"]) or record["dev"].index(max(record["dev"])) + 1 != record["selected"]:
    raise ValueError("control does not reproduce reference or selection")
if digest(Path(f"baseline/{lang}.gguf")) != base["evaluation"]["paired"]["sha256"]["candidate"]:
    raise ValueError("wrong release baseline")
PY
model="$dir/$lang"
weights="$lang.$trial.pt"
python tools/nlp/export_v3.py "$lang" "${lang}_v2_md-f32.gguf" "$model-f32.gguf" --split "$lang.split.pt" --compact "$weights"
build/crispembed-quantize "$model-f32.gguf" "$model-q8.gguf" q8_0 --tensor-type "$keep=f16" >"$dir/quant.log" 2>&1
sha256sum "$model"-*.gguf > "$dir/sha256.txt"
python tools/nlp/pos_parity.py build/eval-crisp-ar "$lang" "$dir/parity.json" "$model"-{f32,q8}.gguf --split "$lang.split.pt" --compact "$weights" --diff build/crispembed-diff-arabic
python tools/nlp/precision_v3.py build "$dir" --repair-q8
python tools/nlp/eval_v3.py build/eval-crisp-ar "$lang" "$test_set.jsonl" "$dir/test.json" "$model-q8.gguf"
python tools/nlp/eval_spans.py build/eval-crisp-ar "$lang" data "$dir/spans.json" "$model-q8.gguf"
python tools/nlp/paired_pos.py "$lang" build/eval-crisp-ar "$test_set.jsonl" "baseline/$lang.gguf" "$model-q8.gguf" "$dir/paired.json"
