#!/usr/bin/env bash
# CPU runner with Mesa. Physical GPU parity requires a separate worker.
set -euo pipefail

bash tools/ci-heavy/vlm_kv_vulkan.sh --verify-mesa-fallback
build=$HEAVY_SCRATCH/vlm-kv-vulkan
cmake --build "$build" --parallel 3 --target test-granite-anyres test-ocr-orchestrator test-ocr-pipeline-pool
for target in test-granite-anyres test-ocr-orchestrator test-ocr-pipeline-pool; do
    "$build/$target" 2>&1 | tee "$HEAVY_OUT/$target.log"
done
if "$build/crispembed" --ocr-pipeline tests/regression/images/fox.png --ocr-engine dbnet_trocr \
    --ocr-det missing-detector.gguf --ocr-rec trocr-small-printed-q4_k.gguf --json \
    > "$HEAVY_OUT/refusal.stdout" 2> "$HEAVY_OUT/refusal.log"; then
    echo "expected nonzero status on Q4_K refusal" >&2
    exit 1
fi
grep -F 'TrOCR Q4_K recognizer refused' "$HEAVY_OUT/refusal.log"
test ! -s "$HEAVY_OUT/refusal.stdout"
