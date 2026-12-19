#!/usr/bin/env bash
# Explicit live opt-in. The only inputs downloaded are public model files.
# Run from the repository root with CPU, or add --require-gpu for a GPU build.
set -euo pipefail
build=${1:?expected build directory}
dir=${2:?expected new working directory}
mode=()
if [[ $# == 3 && $3 == --require-gpu ]]; then
    mode=(--require-gpu)
elif [[ $# != 2 ]]; then
    exit 2
fi
mkdir "$dir"
mkdir "$dir/source" "$dir/results"
base=https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_safetensors/resolve/129c3f7aa406953441d56d443ac6883733d69f24
for file in model.safetensors config.json preprocessor_config.json; do
    curl -fsSL --retry 3 "$base/$file" -o "$dir/source/$file"
done
python models/convert-pp-doclayout-v4-to-gguf.py --source-dir "$dir/source" --runtime --output-dir "$dir/layout"
python tools/fetch_paddle_batch_model.py "$dir/paddle.gguf"
export CRISPEMBED_PADDLE_BATCH=1 CRISPEMBED_PP_DOCLAYOUT_V4=1
git rev-parse HEAD > "$dir/results/source.txt"
"$build/test-paddle-batch-live" "$dir/paddle.gguf" 4 "${mode[@]}" > "$dir/results/batch.json"
for width in 1 2; do
    "$build/test-paddle-document-run" --layout "$dir/layout/pp-doclayout-v4-f32.gguf" \
        --model "$dir/paddle.gguf" --image tests/regression/images/cc0/simple_table.jpg \
        --threads 4 --batch-size "$width" --max-tokens 256 > "$dir/results/page-$width.json"
done
python tools/paddle_document_validate.py --page "$dir/results/page-2.json" --serial "$dir/results/page-1.json" \
    --structure-json tests/fixtures/paddleocr-vl/simple-table.structure.json --require-shared "${mode[@]}" \
    --output "$dir/results/comparison.json"
