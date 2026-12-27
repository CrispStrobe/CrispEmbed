#!/usr/bin/env bash
# Run in a new directory on a CUDA training worker. Keep the receipts with the results.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
nlp=$(cd "$here/../arabic_nlp" && pwd)
build=$(cd "${2:?supply a standalone build directory}" && pwd)
lang=$1
export PYTHONPATH="$nlp${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=1 CRISPEMBED_ARABIC_NLP=1
rate=0.0025
case "$lang" in
    he) source_id=iahlt-knesset; rate=0.004 ;;
    la) source_id=ittb; adapter=latin ;;
    grc) source_id=perseus; adapter=greek ;;
    fa) source_id=perdt; adapter=persian ;;
    *) echo "Expected he, la, grc or fa" >&2; exit 2 ;;
esac
out="$lang-out"
if [[ -e "$out" ]]; then echo "Use a fresh output directory" >&2; exit 1; fi
if [[ "$lang" == he ]]; then
    python "$here/fetch_ud.py" "$source_id" ud-he
    python "$here/prepare_ud.py" train "$source_id" ud-he he.jsonl
else
    python "$here/${adapter}_source.py"
    python "$here/annotate.py" "$lang"
fi
for lr in "$rate" 0.0015; do
    python "$nlp/fit.py" "$lang.jsonl" "$lang-$lr" --language "$lang" --lr "$lr"
done
python "$here/select_checkpoints.py" "$lang-fit" "$lang-$rate" "$lang-0.0015"
python "$nlp/sweep.py" "$build" "$lang-fit" "$out" --language "$lang"
python "$here/check_models.py" "$build/crisp-ar" "$out" "$out/smoke.json" --languages "$lang"
if [[ "$lang" != he ]]; then
    python "$nlp/eval_ar.py" "$build/eval-crisp-ar" "$lang.jsonl" "$out/held.json" "$out"/*.gguf --language "$lang"
fi
if [[ "${EVALUATE_UD:-0}" == 1 ]]; then
    if [[ "$lang" != he ]]; then
        python "$here/fetch_ud.py" "$source_id" "ud-$lang"
    fi
    python "$here/prepare_ud.py" eval "$source_id" "ud-$lang" "$lang-eval.jsonl"
    python "$here/compare_decodes.py" "$build/eval-crisp-ar" "$out" "$lang-eval.jsonl" "$lang" >"$out/changes.json"
    python "$here/audit_splits.py" "$lang" "$lang.jsonl" "$lang-eval.jsonl" --unseen "$lang-clean.jsonl" >"$out/overlap.json"
    python "$nlp/eval_ar.py" "$build/eval-crisp-ar" "$lang-eval.jsonl" "$out/gold.json" "$out"/*.gguf --language "$lang"
    if ! cmp -s "$lang-eval.jsonl" "$lang-clean.jsonl"; then
        python "$nlp/eval_ar.py" "$build/eval-crisp-ar" "$lang-clean.jsonl" "$out/unseen.json" "$out"/*.gguf --language "$lang"
    fi
fi
