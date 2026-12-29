#!/usr/bin/env bash
# Train the second seed and compare its Q8 predictions.
set -euo pipefail
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=1
python -u tools/nlp/hebrew_expanded_fit.py --seed 291233 --output repeat expanded
d=repeat/expanded
python tools/nlp/export_v3.py he he_v2_md-f32.gguf "$d/he-f32.gguf" --compact "$d/final.pt" --split he.split.pt
build/crispembed-quantize "$d/he-f32.gguf" "$d/he-q8.gguf" q8_0 >"$d/quant.log" 2>&1
python tools/nlp/pos_parity.py build/eval-crisp-ar he "$d/parity.json" "$d"/he-{f32,q8}.gguf \
  --compact "$d/final.pt" --split he.split.pt --diff build/crispembed-diff-arabic
python tools/nlp/precision_v3.py build "$d" --repair-q8
python - <<'PY'
import json
from pathlib import Path
from hebrew_expanded_eval import audit_panels, modern_panels
from hebrew_oov_check import retained
from report_refinement import check, digest, read
d=Path("repeat/expanded")
training=read(d/"training.json")
check(digest(d/"final.pt")==training["weights"] and training["seed"]==291233,"wrong repeat weights")
f32=d/"he-f32.gguf"
q8=d/"he-q8.gguf"
p=read(d/"parity.json")["models"]
check(p[str(f32)]["exact_tokens"]==p[str(f32)]["total_tokens"],"F32 parity failure")
precision=p[str(q8)]
if precision["exact_tokens"]!=precision["total_tokens"]:
    valid=[r for r in read(d/"q8-sweep.json").values() if r["exact_tokens"]==r["total_tokens"]]
    check(valid,"no matching Q8")
    precision = min(valid,key=lambda x:x["bytes"])
    q8=d/"he_v3_md-mixed.gguf"
    check(precision["bytes"]==q8.stat().st_size,"wrong precision")
repeat=dict(sha256=digest(q8),file=str(q8),**precision)
full=read(Path("hebrew-expanded-pos.json"))
first=Path(full["training"]["expanded"]["precision"]["file"])
check(digest(first)==full["training"]["expanded"]["precision"]["sha256"],"wrong original release candidate")
models={"names":Path("baseline/names.gguf"),"first":first,"repeat":q8}
panels={key: retained(Path(f"he.expanded-{key}.jsonl"),spec["sha256"])
        for key,spec in training["partitions"].items() if key!="train"}
result=dict(training=training,precision=repeat,books=audit_panels(panels,models),modern=modern_panels(models))
Path("hebrew-expanded-repeat.json").write_text(json.dumps(result,indent=2)+"\n")
PY
