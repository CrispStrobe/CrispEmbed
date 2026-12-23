#!/usr/bin/env bash
# CPU runner with Mesa. Physical GPU parity requires a separate worker.
set -euo pipefail

bash tools/ci-heavy/vlm_kv_vulkan.sh --verify-mesa-fallback
build=$HEAVY_SCRATCH/vlm-kv-vulkan
cmake --build "$build" --parallel 3 --target test-granite-anyres test-ocr-orchestrator test-ocr-pipeline-pool
for target in test-granite-anyres test-ocr-orchestrator test-ocr-pipeline-pool; do
    "$build/$target" 2>&1 | tee "$HEAVY_OUT/$target.log"
done
probe_failure() {
    local case_name=$1 det=$2 rec=$3 expected=$4
    if "$build/crispembed" --ocr-pipeline tests/regression/images/fox.png --ocr-engine dbnet_trocr \
        --ocr-det "$det" --ocr-rec "$rec" --json \
        > "$HEAVY_OUT/$case_name.stdout" 2> "$HEAVY_OUT/$case_name.log"; then
        echo "expected nonzero status on $case_name" >&2
        exit 1
    fi
    grep -F "$expected" "$HEAVY_OUT/$case_name.log"
    test ! -s "$HEAVY_OUT/$case_name.stdout"
}
probe_failure unresolved missing-detector.gguf missing-recognizer.gguf 'could not resolve detector or recognizer'
fixtures=$(mktemp -d "$HEAVY_SCRATCH/blocked.XXXXXXXX")
# The CLI resolves only nonempty files. Refusal must precede GGUF parsing.
printf 'stub' > "$fixtures/det.gguf"
printf 'stub' > "$fixtures/trocr-small-printed-q4_k.gguf"
probe_failure refusal "$fixtures/det.gguf" "$fixtures/trocr-small-printed-q4_k.gguf" 'TrOCR Q4_K recognizer refused'
