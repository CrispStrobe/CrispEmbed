#!/usr/bin/env bash
# Hosted build and model-free checks for the VLM allocation and decode paths.
set -euo pipefail

out=${HEAVY_OUT:?}
build=${HEAVY_SCRATCH:?}/vlm-runtime-build
tests=(test-generation-bounds test-sched-fit test-sched-alloc-failure test-pil-resize
       test-qwen35-profile test-ocr-orchestrator test-backend-smoke)

git rev-parse HEAD > "$out/source.txt"
git ls-tree HEAD ggml >> "$out/source.txt"
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF \
    -DCRISPEMBED_NATIVE=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF \
    > "$out/configure.log" 2>&1 || { tail -60 "$out/configure.log"; exit 1; }
cmake --build "$build" --parallel 3 --target crispembed-cli "${tests[@]}" \
    > "$out/build.log" 2>&1 || { tail -60 "$out/build.log"; exit 1; }

for test in "${tests[@]}"; do
    timeout 90 "$build/$test" 2>&1 | tee "$out/$test.log"
done
