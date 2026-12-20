#!/usr/bin/env bash
# From the checkout root. Supply both local paths for an offline run.
# tools/check_paddle_document.sh BUILD NEW_DIR [--require-gpu] [--snapshot DIR --model F16.gguf]
set -euo pipefail
build=${1:?expected build directory}
dir=${2:?expected new working directory}
shift 2
batch_runner="$build/test-paddle-batch-live"
document_runner="$build/test-paddle-document-run"
if [[ -f "$batch_runner.exe" && -f "$document_runner.exe" ]]; then
    batch_runner+=.exe
    document_runner+=.exe
fi
if [[ ! -x "$batch_runner" || ! -x "$document_runner" ]]; then
    echo "Expected executable Paddle batch and document runners in $build" >&2
    exit 2
fi
mode=()
snapshot=''
model=''
while (( $# )); do
    case "$1" in
        --require-gpu) mode=(--require-gpu); shift ;;
        --snapshot) snapshot=${2:?missing source directory}; shift 2 ;;
        --model) model=${2:?missing model path}; shift 2 ;;
        *) echo "Unexpected option $1" >&2; exit 2 ;;
    esac
done
if [[ -n "$snapshot" || -n "$model" ]]; then
    if [[ ! -d "$snapshot" || ! -f "$model" ]]; then
        echo 'Offline mode requires both an existing --snapshot directory and --model file' >&2
        exit 2
    fi
fi
mkdir "$dir"
mkdir "$dir/results"
if [[ -z "$snapshot" ]]; then
    snapshot="$dir/source"
    mkdir "$snapshot"
    base=https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_safetensors/resolve/129c3f7aa406953441d56d443ac6883733d69f24
    for file in model.safetensors config.json preprocessor_config.json; do
        curl -fsSL --retry 3 "$base/$file" -o "$snapshot/$file"
    done
    model="$dir/paddle.gguf"
fi
python models/convert-pp-doclayout-v4-to-gguf.py --source-dir "$snapshot" --runtime --output-dir "$dir/layout"
python tools/fetch_paddle_batch_model.py "$model"
export CRISPEMBED_PADDLE_BATCH=1 CRISPEMBED_PP_DOCLAYOUT_V4=1
git rev-parse HEAD > "$dir/results/source.txt"
# Force a true scalar and continuous CPU control, even on a GPU build.
QWEN2VL_OCR_FORCE_CPU=1 CRISPEMBED_PADDLEOCR_VL_MMAP=1 \
    "$batch_runner" "$model" 4 > "$dir/results/batch-cpu.json"
compare=(--cpu "$dir/results/batch-cpu.json")
if (( ${#mode[@]} )); then
    unset QWEN2VL_OCR_FORCE_CPU
    "$batch_runner" "$model" 4 --require-gpu > "$dir/results/batch.json"
    compare+=(--gpu "$dir/results/batch.json")
else
    export QWEN2VL_OCR_FORCE_CPU=1 CRISPEMBED_PADDLEOCR_VL_MMAP=1
    cp "$dir/results/batch-cpu.json" "$dir/results/batch.json"
fi
python tools/paddle_batch_validate.py "${compare[@]}" --output "$dir/results/batch-comparison.json"
for width in 1 2; do
    "$document_runner" --layout "$dir/layout/pp-doclayout-v4-f32.gguf" \
        --model "$model" --image tests/regression/images/cc0/simple_table.jpg \
        --threads 4 --batch-size "$width" --max-tokens 256 > "$dir/results/page-$width.json"
done
python tools/paddle_document_validate.py --page "$dir/results/page-2.json" --serial "$dir/results/page-1.json" \
    --structure-json tests/fixtures/paddleocr-vl/simple-table.structure.json --require-shared "${mode[@]}" \
    --output "$dir/results/comparison.json"
# The title role and raw RGB hash differ from the unrotated page. Keep
# annotations separate so the gate cannot silently accept a lost caption.
python - "$dir" <<'PY'
from pathlib import Path
import sys
from PIL import Image
page = Image.open("tests/regression/images/cc0/simple_table.jpg").convert("RGB")
for angle, case in ((-5, "tilt"), (90, "turn")):
    page.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True,
                fillcolor="white").save(Path(sys.argv[1]) / (case + ".png"))
PY
for name in tilt turn; do
    correction=homography
    if [[ "$name" == turn ]]; then correction=quarter_turn; fi
    CRISPEMBED_PADDLE_RECTIFY=1 "$document_runner" \
        --layout "$dir/layout/pp-doclayout-v4-f32.gguf" --model "$model" --image "$dir/$name.png" \
        --threads 4 --batch-size 2 --max-tokens 256 --rectify 1 > "$dir/results/$name.json"
    python tools/paddle_document_validate.py --page "$dir/results/$name.json" --require-shared "${mode[@]}" \
        --expect-correction "$correction" --structure-json "tests/fixtures/paddleocr-vl/simple-table-$name.structure.json" \
        --output "$dir/results/$name-comparison.json"
done
