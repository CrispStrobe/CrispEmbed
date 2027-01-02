#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120
trap 'rc=$?; printf "%s\n" "$rc" > run.status' EXIT
mkdir -p evidence
git init -q repo
git -C repo fetch -q --depth=1 https://github.com/CrispStrobe/CrispEmbed.git 87f41403e29dc3689561235922f53eed854480b7
git -C repo checkout -q --detach FETCH_HEAD
curl -fsSL --retry 2 --max-time 120 'https://codeload.github.com/CrispStrobe/ggml/tar.gz/1954f130d2ba20a40cd026b321edb61603b67906' -o ggml.tar.gz
mkdir -p ggml
tar -xf ggml.tar.gz --strip-components=1 -C ggml
bash build.sh release &
compile=$!
python3 -m pip install -q --disable-pip-version-check gguf==0.19.0 'transformers==4.57.6' 'huggingface_hub==0.36.2' 'onnx==1.20.1' 'onnxruntime==1.23.2'
python3 -u repo/tools/salamanca_canine.py export onnx --pairs canine-native-pairs.json
python3 -u repo/models/convert-salamanca-canine-to-gguf.py --weights canine-f32.gguf
wait "$compile"
python3 -u colab-matched.py
