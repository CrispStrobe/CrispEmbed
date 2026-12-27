#!/usr/bin/env bash
# From the same hosted workspace after run_replay.sh, reusing verified teacher rows.
set -euo pipefail
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=1
thought=14c14abec33443909666ec5aa45d4a755fa3335c0b3744d45c434f123016c1ca
science=010bbb6b9d48f7e32c2e59f44f78e9a5fe9639c63184a381880beb7c15f09fa1
folders=()
for seed in 271230 271231; do
    for arm in control benyehuda7 benyehuda12; do
        dir=$arm-$seed
        mkdir "$dir"
        for file in build tools docs baseline examples data *.pt *.jsonl *-f32.gguf; do
            ln -s "../$file" "$dir/$file"
        done
        folders+=("$dir/context/he")
        extra=()
        if [[ $arm == benyehuda7 ]]; then
            extra=(--classics ../thought/he.components.jsonl --raw-sha256 "$thought")
        elif [[ $arm == benyehuda12 ]]; then
            extra=(--classics ../verified/he.components.jsonl --raw-sha256 "$science")
        fi
        (
            cd "$dir"
            python tools/nlp/replay_pos.py he --seed "$seed" "${extra[@]}"
            if [[ -s context/he/best.pt ]]; then
                bash tools/nlp/eval_context.sh he
            fi
        )
        if [[ $arm != control && -s control-$seed/context/he/he-q8.gguf && -s $dir/context/he/he-q8.gguf ]]; then
            python tools/nlp/paired_pos.py he build/eval-crisp-ar iahlt-knesset.jsonl \
                "control-$seed/context/he/he-q8.gguf" "$dir/context/he/he-q8.gguf" "$dir-paired.json"
        fi
    done
done
python tools/nlp/report_replay.py repeats.json "${folders[@]}"
python tools/nlp/hebrew_stability.py stability.json
