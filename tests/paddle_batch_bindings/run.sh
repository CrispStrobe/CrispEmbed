#!/usr/bin/env bash
# Linux, from the checkout root. Requires Rust, Dart and a shared native build.
# tests/paddle_batch_bindings/run.sh build/test-paddle-sequence build/libcrispembed.so
set -euo pipefail
generator=$(realpath "${1:?expected test-paddle-sequence executable}")
libdir=$(dirname "$(realpath -s "${2:?expected libcrispembed.so path}")")
test -x "$generator"
test -f "$libdir/libcrispembed.so"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
export CRISPEMBED_PADDLE_BATCH=1 QWEN2VL_OCR_FORCE_CPU=1
export CRISPEMBED_SYS_LIB_DIR="$libdir" CARGO_TARGET_DIR="$scratch/target"
export LD_LIBRARY_PATH="$libdir:$libdir/ggml/src${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$generator" --write-fixture "$scratch/tiny.gguf"

cargo build --locked --package crispembed --lib
rustc --edition 2021 tests/paddle_batch_bindings/check.rs \
    --extern crispembed="$scratch/target/debug/libcrispembed.rlib" \
    -L dependency="$scratch/target/debug/deps" -L native="$libdir" -o "$scratch/check"
"$scratch/check" "$scratch/tiny.gguf"

mkdir "$scratch/lib"
cp flutter/crispembed/lib/src/paddle_batch.dart "$scratch/lib/"
cp tests/paddle_batch_bindings/check.dart "$scratch/"
cd "$scratch"
printf 'name: paddle_batch_audit\nenvironment:\n  sdk: ">=3.0.0 <4.0.0"\ndependencies:\n  ffi: 2.1.4\n' > pubspec.yaml
dart pub get --offline 2>pub-offline.log || dart pub get
dart analyze --fatal-infos
dart check.dart "$libdir/libcrispembed.so" "$scratch/tiny.gguf"
