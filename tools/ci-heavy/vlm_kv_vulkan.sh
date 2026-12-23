#!/usr/bin/env bash
# Replay the Qwen3-VL KV cache modes on the Vulkan device visible to this worker.
set -euo pipefail

out=${HEAVY_OUT:?}
scratch=${HEAVY_SCRATCH:?}
build=$scratch/vlm-kv-vulkan
revision=acb20ce2bc93007925ef5369e69b36441ca551b2
filename=qwen3-vl-2b-q4_k.gguf
model=$scratch/$filename
expected_backend=Vulkan
types=(f16 q8_0 q4_0)
if [[ ${1:-} == --verify-mesa-fallback ]]; then
    sudo apt-get update -qq
    sudo apt-get install -y --no-install-recommends glslc glslang-tools libvulkan-dev \
        mesa-vulkan-drivers spirv-headers vulkan-tools
    export GGML_VK_VISIBLE_DEVICES=0
    export GGML_VK_ALLOW_GRAPHICS_QUEUE=1
    export CRISPEMBED_QWEN2VL_SKIP_SOFTWARE_VULKAN=1
    expected_backend=CPU
    types=(f16)
    shift
fi
page=${1:-tests/regression/images/cc0/simple_table.jpg}

git rev-parse HEAD > "$out/source.txt"
git ls-tree HEAD ggml >> "$out/source.txt"
sha256sum "$page" > "$out/input.sha256"
vulkaninfo --summary > "$out/vulkaninfo.txt" 2>&1
if [[ $expected_backend == Vulkan ]] && ! grep -Eq 'PHYSICAL_DEVICE_TYPE_(DISCRETE_GPU|INTEGRATED_GPU)' "$out/vulkaninfo.txt"; then
    echo "No physical Vulkan GPU was reported" >&2
    exit 1
fi

cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF \
    -DCRISPEMBED_NATIVE=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=ON \
    > "$out/configure.log" 2>&1 || { tail -60 "$out/configure.log"; exit 1; }
cmake --build "$build" --parallel 3 --target crispembed-cli \
    > "$out/build.log" 2>&1 || { tail -60 "$out/build.log"; exit 1; }

url="https://huggingface.co/cstr/qwen3-vl-2b-crispembed-gguf/resolve/$revision/$filename"
curl --fail --location --silent --show-error --retry 2 --max-time 600 "$url" -o "$model"
echo "3651e80aa17d973fe2b12e234eba0f5e3735e2dfc9983448b9a8c4badf3c7de7  $model" | sha256sum --check
sha256sum "$model" > "$out/model.sha256"

for dtype in "${types[@]}"; do
    CRISPEMBED_KV_QUANT_QWEN2VL="$dtype" CRISPEMBED_QWEN2VL_MAX_PIXELS=400000 \
    CRISPEMBED_QWEN2VL_BENCH=1 CRISPEMBED_VLM_MEM_REPORT=1 \
        timeout 650 "$build/crispembed" -m "$model" --gpu-backend vulkan --ocr "$page" \
        --ocr-max-tokens 64 -t 4 > "$out/$dtype.txt" 2> "$out/$dtype.stderr"
    grep -Ei "backend KV cache:.*\($dtype on $expected_backend" "$out/$dtype.stderr"
    grep -E 'decode_total: [0-9]+ms \([1-9][0-9]* steps\)' "$out/$dtype.stderr"
    test -s "$out/$dtype.txt"
done
if [[ $expected_backend == CPU ]]; then
    grep -E "(Vulkan[0-9]+ cannot use model tensor|software Vulkan device) '.+'; loading on CPU" "$out/f16.stderr"
    QWEN2VL_OCR_FORCE_CPU=1 CRISPEMBED_KV_QUANT_QWEN2VL=f16 CRISPEMBED_QWEN2VL_MAX_PIXELS=400000 \
        timeout 650 "$build/crispembed" -m "$model" --ocr "$page" --ocr-max-tokens 64 -t 4 \
        > "$out/forced.txt" 2> "$out/forced.stderr"
    cmp "$out/forced.txt" "$out/f16.txt"
fi
