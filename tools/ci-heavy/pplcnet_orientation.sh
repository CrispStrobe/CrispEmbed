#!/usr/bin/env bash
# PP-LCNet x1.0 text-line orientation (0/180): convert, reference, diff, optional publish.
#
#   gh workflow run heavy-cpu.yml --ref <branch> -f script=tools/ci-heavy/pplcnet_orientation.sh \
#       -f pip="paddlepaddle==3.2.0 opencv-python-headless pillow numpy gguf huggingface_hub" \
#       [-f args=publish]
#
# 1. Download PaddlePaddle/PP-LCNet_x1_0_textline_ori at a pinned revision and
#    check the parameter stream's SHA-256.
# 2. Convert with models/convert-pplcnet-orientation-to-gguf.py: the default
#    policy (F16 pointwise convolutions, F32 BatchNorm/depthwise/head) and --fp32.
# 3. Reference: tools/dump_pplcnet_orientation_reference.py runs the original
#    Paddle inference program on rendered upright and 180-degree text lines.
# 4. test-pplcnet-orientation-diff on both GGUFs, scalar CPU path and ggml graph:
#    preprocessed input vs the blueprint, softmax vs Paddle, angle vs Paddle and
#    vs the rendered orientation.
# 5. With args=publish and every check green: upload the F16 GGUF and a model
#    card to cstr/PP-LCNet_x1_0_textline_ori-GGUF using HF_TOKEN_2.
set -uo pipefail
OUT=${HEAVY_OUT:?}
S=${HEAVY_SCRATCH:?}
MODE=${1:-verify}
REPO=PaddlePaddle/PP-LCNet_x1_0_textline_ori
REV=cd237a44b0e359d4fe38310a416203cf7403faa5
PARAMS_SHA=0de2bcf996cf553e2b848dd7b1769dafffc6917b1ccdf55c1d8efe7909fbf743
DEST=cstr/PP-LCNet_x1_0_textline_ori-GGUF
failed=0
step() { local name=$1; shift; echo "::group::$name"
    if "$@" > "$OUT/$name.log" 2>&1; then echo "$name=pass" >> "$OUT/results.txt"; else
        echo "$name=fail($?)" >> "$OUT/results.txt"; failed=1; fi
    tail -40 "$OUT/$name.log"; echo "::endgroup::"; }
echo "source=$(git rev-parse HEAD) model=$REPO@$REV runner=$(uname -m) cpus=$(nproc)" > "$OUT/provenance.txt"
python -m pip list 2>/dev/null | grep -i -E '^(paddlepaddle|opencv|numpy|gguf|pillow) ' >> "$OUT/provenance.txt"

M=$S/model
mkdir -p "$M"
fetch() {
    for f in inference.json inference.pdiparams inference.yml; do
        curl -sfL --retry 3 -o "$M/$f" "https://huggingface.co/$REPO/resolve/$REV/$f" || return 1
    done
    echo "$PARAMS_SHA  $M/inference.pdiparams" | sha256sum -c -
}
step fetch fetch

F16=$OUT/PP-LCNet_x1_0_textline_ori-f16.gguf
F32=$S/PP-LCNet_x1_0_textline_ori-f32.gguf
step convert-f16 python models/convert-pplcnet-orientation-to-gguf.py --model-dir "$M" --output "$F16" --revision "$REV"
step convert-f32 python models/convert-pplcnet-orientation-to-gguf.py --model-dir "$M" --output "$F32" --revision "$REV" --fp32
REF=$OUT/pplcnet-orientation-ref.gguf
step reference python tools/dump_pplcnet_orientation_reference.py --model-dir "$M" --output "$REF" --images-dir "$OUT/lines"

B=$S/build
step configure cmake -S . -B "$B" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DCRISPEMBED_NATIVE=OFF \
    -DBUILD_SHARED_LIBS=OFF -DGGML_BLAS=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_OPENMP=OFF \
    -DCRISPEMBED_BUILD_SHARED=OFF
step build cmake --build "$B" --parallel 4 --target test-pplcnet-orientation-diff test-pplcnet-orientation
T=$B/test-pplcnet-orientation-diff
[ -x "$T" ] || T=$B/bin/test-pplcnet-orientation-diff
P=$B/test-pplcnet-orientation
[ -x "$P" ] || P=$B/bin/test-pplcnet-orientation
step diff-f16-cpu "$T" "$F16" "$REF"
step diff-f32-cpu "$T" "$F32" "$REF"
step diff-f16-graph env PPLCNET_ORIENTATION_GRAPH=1 PPLCNET_ORIENTATION_GRAPH_PIPELINE=1 \
    PPLCNET_ORIENTATION_GRAPH_ACCEPT=1 "$T" "$F16" "$REF"
step parity-f16 env PPLCNET_ORIENTATION_GRAPH_PARITY=1 PPLCNET_ORIENTATION_GRAPH_REPEAT=1 \
    "$P" "$F16" "$OUT/lines/pplcnet-line-1.png"

(cd "$OUT" && sha256sum ./*.gguf && stat -c '%n %s' ./*.gguf) > "$OUT/artifacts.txt"
{
    echo "## PP-LCNet text-line orientation ($MODE)"
    echo '```'; cat "$OUT/provenance.txt" "$OUT/results.txt" "$OUT/artifacts.txt"
    grep -h 'pplcnet-diff' "$OUT"/diff-*.log; echo '```'
} > "$OUT/summary.md"

if [ "$MODE" = publish ]; then
    if [ "$failed" -ne 0 ]; then
        echo "publish skipped: a check failed" | tee -a "$OUT/summary.md"
    elif [ -z "${HF_TOKEN_2:-}" ]; then
        echo "publish skipped: no write credential" | tee -a "$OUT/summary.md"; failed=1
    else
        cat > "$S/README.md" <<EOF
---
license: apache-2.0
base_model: $REPO
tags: [gguf, ocr, orientation, crispembed]
---
# PP-LCNet x1.0 text-line orientation (GGUF)

GGUF of [$REPO](https://huggingface.co/$REPO) at revision \`$REV\`, converted by
CrispEmbed's \`models/convert-pplcnet-orientation-to-gguf.py\`: F16 pointwise
convolutions, F32 BatchNorm, depthwise convolutions and classifier head. It classifies
a cropped text line as upright (0) or upside down (180).

Checked against the original Paddle predictor with \`tools/dump_pplcnet_orientation_reference.py\`
and \`test-pplcnet-orientation-diff\` (input, softmax and angle on rendered lines).

Licence: Apache-2.0, as the original model.
EOF
        step publish python - "$F16" "$S/README.md" "$DEST" <<'PYEOF'
import os, sys
from huggingface_hub import HfApi
gguf_path, readme, dest = sys.argv[1:4]
api = HfApi(token=os.environ["HF_TOKEN_2"])
api.create_repo(dest, private=False, exist_ok=True)
api.upload_file(path_or_fileobj=gguf_path, path_in_repo=os.path.basename(gguf_path), repo_id=dest)
api.upload_file(path_or_fileobj=readme, path_in_repo="README.md", repo_id=dest)
print("uploaded", dest)
PYEOF
    fi
fi
exit $failed
