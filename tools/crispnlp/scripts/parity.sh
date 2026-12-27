#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p out
while IFS=$'\t' read -r lang sample; do
    text="$sample $sample"
    build/runtime/crisp-ar --language "$lang" --model "inputs/$lang.gguf" "$text" > "out/$lang.reference"
    build/crispnlp analyze "$lang" --model "inputs/$lang.gguf" --format native "$text" > "out/$lang.native"
    cmp "out/$lang.reference" "out/$lang.native"
    echo "$lang identical"
done < data/samples.tsv
