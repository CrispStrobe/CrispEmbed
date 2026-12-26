#!/usr/bin/env bash
# Evaluate one fresh run against the strongest published compact Q8 for this language.
set -euo pipefail
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=1 CRISPEMBED_ARABIC_NLP=1
lang=${1:?language}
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
case "$lang" in ar|he|fa) split=(--split "$lang.split.pt");; esac
dir=distilled/$lang
mkdir -p "$dir"
cp "$lang.soft.json" "$dir/"
python - "$lang" <<'PY'
import json
from pathlib import Path
import sys
from refine_pos import digest

lang = sys.argv[1]
record = json.loads(Path(f"{lang}.soft.json").read_text())
if record["dev"][record["selected"]-1] != max(record["dev"]):
    raise ValueError("unexpected epoch")
if max(record["dev"]) <= record["baseline"]:
    raise SystemExit("No development gain. Retain the published baseline.")
reports = Path("docs/validation/nlp")
if lang in ("he", "grc"):
    hashes = json.loads((reports / "refinement/candidates.json").read_text())
    pin = hashes[lang]["paired"]["sha256"]["candidate"]
else:
    scores = json.loads((reports / "v3/scorecard.json").read_text())
    pin = scores[lang]["compact"]["panel"][f"compact/{lang}/{lang}_v3_md-q8_0.gguf"]["sha256"]
if digest(Path(f"baseline/{lang}.gguf")) != pin:
    raise ValueError("wrong release baseline")
PY
model="$dir/$lang"
python tools/nlp/export_v3.py "$lang" "${lang}_v2_md-f32.gguf" "$model-f32.gguf" "${split[@]}" --compact "$lang.soft.pt"
build/crispembed-quantize "$model-f32.gguf" "$model-q8.gguf" q8_0 "${keep[@]}" >"$dir/quant.log" 2>&1
sha256sum "$model"-*.gguf > "$dir/sha256.txt"
python tools/nlp/pos_parity.py build/eval-crisp-ar "$lang" "$dir/parity.json" "$model"-{f32,q8}.gguf "${split[@]}" --compact "$lang.soft.pt" --diff build/crispembed-diff-arabic
python tools/nlp/precision_v3.py build "$dir" --repair-q8
python tools/nlp/eval_v3.py build/eval-crisp-ar "$lang" "$test_set.jsonl" "$dir/test.json" "$model-q8.gguf"
python tools/nlp/eval_spans.py build/eval-crisp-ar "$lang" data "$dir/spans.json" "$model-q8.gguf"
python tools/nlp/paired_pos.py "$lang" build/eval-crisp-ar "$test_set.jsonl" "baseline/$lang.gguf" "$model-q8.gguf" "$dir/paired.json"
