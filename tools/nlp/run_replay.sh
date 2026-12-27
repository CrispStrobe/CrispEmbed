#!/usr/bin/env bash
# From the prepared continuation workspace on a hosted CUDA worker.
set -euo pipefail
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=1
root=$PWD
command -v python >/dev/null

# Isolate selected checkpoints. The input files and native tools remain read-only.
for dir in adapted control bare benyehuda12 benyehuda7; do
    mkdir "$dir"
    for file in build tools docs baseline examples data *.pt *.jsonl *-f32.gguf; do
        ln -s "../$file" "$dir/$file"
    done
done
evaluate() {
    if [[ -s "context/$1/best.pt" ]]; then
        bash tools/nlp/eval_context.sh "$1"
    fi
}
python tools/nlp/refresh_split.py ar
evaluate ar
(
    cd bare
    python tools/nlp/bare_alias.py ../context/ar
    evaluate ar
)
(
    cd adapted
    python tools/nlp/replay_pos.py ar --selection ../context/ar
    evaluate ar
    python tools/nlp/replay_pos.py fa
    evaluate fa
)
(
    cd control
    python tools/nlp/replay_pos.py he
    evaluate he
)
supplement() {
    local workspace=$1 corpus=$2 expected=$3
    shift 3
    local pinned
    pinned=$(python -c 'from report_refinement import V3, read; print(read(V3.parent / "distilled/distillation.json")["he"]["input"])')
    python tools/nlp/hebrew_classics.py --out "$corpus/he.raw" --hq-raw he.raw \
        --knesset iahlt-knesset.jsonl --exclude "$pinned=he.soft.jsonl" "$@"
    echo "$expected  $corpus/he.raw" | sha256sum -c -
    python tools/nlp/expand_train.py he --data "$corpus" --components --out "$corpus/he.components.jsonl"
    (
        cd "$workspace"
        python tools/nlp/replay_pos.py he --classics "$root/$corpus/he.components.jsonl" --raw-sha256 "$expected"
        evaluate he
    )
}
supplement benyehuda12 verified 010bbb6b9d48f7e32c2e59f44f78e9a5fe9639c63184a381880beb7c15f09fa1 --max-works 12
supplement benyehuda7 thought 14c14abec33443909666ec5aa45d4a755fa3335c0b3744d45c434f123016c1ca \
    --work pby-16404 --work pby-15100 --work pby-17467 --work pby-46106 \
    --work pby-31623 --work pby-52900 --work pby-50385
python tools/nlp/report_replay.py replay.json context/ar bare/context/ar adapted/context/ar \
    adapted/context/fa control/context/he benyehuda12/context/he benyehuda7/context/he
if [[ -f context/ar/best.pt ]]; then
    python tools/nlp/analyze_split_change.py split-effect.json
fi
for corpus in benyehuda12 benyehuda7; do
    if [[ -s control/context/he/he-q8.gguf && -s $corpus/context/he/he-q8.gguf ]]; then
        python tools/nlp/paired_pos.py he build/eval-crisp-ar iahlt-knesset.jsonl \
            control/context/he/he-q8.gguf "$corpus/context/he/he-q8.gguf" "$corpus-paired.json"
    fi
done
cp verified/he.sources.json science.sources.json
cp verified/he.components.jsonl.receipt.json science.labels.json
cp thought/he.sources.json thought.sources.json
cp thought/he.components.jsonl.receipt.json thought.labels.json
