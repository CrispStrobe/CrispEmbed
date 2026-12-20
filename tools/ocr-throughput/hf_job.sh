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
# Only benchmark tuning knobs can follow the positional args. Never allow
# the caller to override managed paths, endpoint/model ID, or server command.
# Separate key/value pairs avoid ambiguous parsing or duplicate overrides.
declare -A opt
args=()
while (( $# )); do
    key=$1; shift
    (( $# )) || { echo "Missing value for $key" >&2; exit 2; }
    value=$1; shift
    case "$key" in
      --model-revision|--model-file|--model-sha256|--limit|--mode|--concurrency|--max-concurrency|--prompt|--max-tokens|--warmup|--timeout|--startup-timeout|--profile|--max-image-bytes|--paddle-batch-slots) ;;
      *) echo "Unsupported or managed option: $key" >&2; exit 2 ;;
    esac
    [[ ! -v 'opt[$key]' ]] || { echo "Duplicate option: $key" >&2; exit 2; }
    [[ "$value" != --* ]] || { echo "Invalid option value: $key" >&2; exit 2; }
    opt[$key]=$value
    args+=("$key" "$value")
done
[[ ! -v 'opt[--model-file]' || ${opt[--model-file]} == "/model/$file" ]] || {
    echo "Model path must be /model/$file" >&2; exit 2; }
[[ ! -v 'opt[--model-sha256]' || ${opt[--model-sha256]} =~ ^[a-f0-9]{64}$ ]] || {
    echo "Model SHA256 must be 64 lowercase hex characters" >&2; exit 2; }
[[ ! -v 'opt[--limit]' || ${opt[--limit]} =~ ^[1-9][0-9]{0,6}$ ]] || {
    echo "Explicit positive page cap required" >&2; exit 2; }
[[ ! -v 'opt[--paddle-batch-slots]' || ${opt[--paddle-batch-slots]} =~ ^([1-9]|1[0-6])$ ]] || {
    echo "Paddle slots must be in [1,16]" >&2; exit 2; }
if (( submit )); then
    [[ -n ${opt[--model-revision]:-} && -n ${opt[--model-file]:-} &&
       -n ${opt[--model-sha256]:-} && -n ${opt[--limit]:-} ]] || {
        echo "For paid submission supply --model-revision, --model-file, --model-sha256 and --limit; Job timeout is 1h" >&2
        exit 2
    }
fi
# Input volume provides manifest.jsonl + pre-rendered page images; model volume
# provides an immutable verified GGUF. Use ONLY authorized, private output.
cmd=(hf jobs run --flavor rtx-pro-6000 --timeout 1h --name "ce-ocr-$run"
    -v "$input:/input:ro" -v "$model:/model:ro" -v "$bucket:/output:rw"
    "$image" -- python /opt/benchmark/benchmark.py /input/manifest.jsonl "/output/$run"
    --unit page --model "$file" --source-revision "$source"
    --backend crispembed-ggml-cuda --hardware RTX-PRO-6000 --gpu-device 0
    --server-command "crispembed-server --host 127.0.0.1 --port 8080 --ocr /model/$file"
    "${args[@]}")
printf '%q ' "${cmd[@]}"; printf '\n'
if (( submit )); then exec "${cmd[@]}"; fi
