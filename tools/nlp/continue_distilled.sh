#!/usr/bin/env bash
# Optional development comparison with the previous six-epoch training recipe.
set -euo pipefail
export OMP_NUM_THREADS=1
lang=${1:?language}
case "$lang" in
    he) test_set=iahlt-knesset; rows=components ;;
    grc) test_set=perseus; rows=expand ;;
    la) test_set=ittb; rows=expand ;;
    *) exit 2 ;;
esac
mkdir -p replay
cd replay
export PYTHONPATH=../tools/nlp:../tools/arabic_nlp
for item in tools docs build data baseline "${lang}_v2_md-f32.gguf" "$test_set.jsonl";do
    if ! test -e "$item";then ln -s "../$item" .;fi
done
if test "$lang" = he;then ln -s ../he.split.pt .;fi
ln -s "../$lang.soft.pt" "$lang.pos.pt"
for ext in jsonl jsonl.receipt.json;do
    ln -s "../$lang.soft.$ext" "$lang.$rows.$ext"
done
python ../tools/nlp/refine_pos.py "$lang"
python - "$lang" <<'PY'
import json
from pathlib import Path
import sys
lang = sys.argv[1]
record = json.loads(Path(f"{lang}.refined.json").read_text())
prior = json.loads(Path(f"../{lang}.soft.json").read_text())
record["dev"] = [step["correct"] for step in record["dev"][1:]]
record["baseline"] = max(prior["baseline"], max(prior["dev"]))
if max(record["dev"]) <= record["baseline"]:
    raise SystemExit("No development gain after continuation")
Path(f"{lang}.soft.json").write_text(json.dumps(record, indent=2) + "\n")
PY
ln -s "$lang.refined.pt" "$lang.soft.pt"
bash tools/nlp/eval_distilled.sh "$lang"
