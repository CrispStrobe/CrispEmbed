#!/usr/bin/env bash
# Prepared paid-job recipe: print command unless --submit explicitly supplied.
set -euo pipefail
submit=0
if [[ ${1:-} == --submit ]]; then submit=1; shift; fi
if [[ $# -lt 7 ]]; then
    echo "Usage: $0 [--submit] IMAGE@sha256:DIGEST INPUT_VOLUME MODEL_VOLUME OUTPUT_BUCKET RUN_ID MODEL_FILE SOURCE_REVISION [benchmark options...]" >&2
    exit 2
fi
image=$1; input=$2; model=$3; bucket=$4; run=$5; file=$6; source=$7; shift 7
[[ $image =~ @sha256:[a-f0-9]{64}$ ]] || { echo "Image digest required" >&2; exit 2; }
[[ $run =~ ^[a-zA-Z0-9_.-]+$ && $run != "." && $run != ".." ]] || exit 2
[[ $file =~ ^[a-zA-Z0-9_.-]+\.gguf$ ]] || exit 2
[[ $source =~ ^[a-f0-9]{40}$ ]] || { echo "Source commit required" >&2; exit 2; }
# Input volume provides manifest.jsonl + pre-rendered page images; model volume
# provides an immutable verified GGUF. Use ONLY authorized, private output.
cmd=(hf jobs run --flavor rtx-pro-6000 --timeout 1h --name "ce-ocr-$run"
    -v "$input:/input:ro" -v "$model:/model:ro" -v "$bucket:/output:rw"
    "$image" -- python /opt/benchmark/benchmark.py /input/manifest.jsonl "/output/$run"
    --unit page --model "$file" --source-revision "$source"
    --backend crispembed-ggml-cuda --hardware RTX-PRO-6000 --gpu-device 0
    --server-command "crispembed-server --host 127.0.0.1 --port 8080 --ocr /model/$file"
    "$@")
printf '%q ' "${cmd[@]}"; printf '\n'
if (( submit )); then exec "${cmd[@]}"; fi
