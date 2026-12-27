#!/usr/bin/env bash
set -euo pipefail
mkdir -p pages
export OMP_THREAD_LIMIT=1
for book in 141230 193574 188001; do
    first=16
    if [[ "$book" == 141230 ]]; then first=26; fi
    for page in $(seq "$first" 115); do
        pdftoppm -scale-to 2100 -gray -singlefile -f "$page" -l "$page" "$book.pdf" |
            tesseract stdin "pages/${book}_$page" -l ara --psm 6 tsv
    done
done
