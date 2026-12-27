#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p inputs
download() {
    local url=$1 file=$2 digest=$3
    if [[ ! -f $file ]]; then
        curl --fail --location --retry 3 "$url" -o "$file.part"
        printf '%s  %s\n' "$digest" "$file.part" | shasum -a 256 -c -
        mv "$file.part" "$file"
    fi
    printf '%s  %s\n' "$digest" "$file" | shasum -a 256 -c -
}
case ${1:-} in
models)
    while IFS=$'\t' read -r lang url sha; do
        download "$url" "inputs/$lang.gguf" "$sha"
    done < data/models.tsv ;;
folio)
    while read -r lang sha; do
        file=inflection-$lang.folio.gz
        download "https://huggingface.co/datasets/cstr/crispfolio-sources/resolve/b19dc9ccff504b28c79f89829f382187a2774fc9/packs/$file" "inputs/$file" "$sha"
        gzip -dc "inputs/$file" > "inputs/$lang.folio"
    done < data/folio.tsv ;;
training)
    he=https://raw.githubusercontent.com/IAHLT/UD_Hebrew-IAHLTKnesset/604cb05eacc95e2fc83a5b7b888815f22953b829
    download "$he/he_iahltknesset-ne-ud-train.conllu" inputs/he-train.conllu bf081634dbefb2eca1cb4ed5e576f8274de923ffaa07b8e15aae33545bfb4f40
    download "$he/he_iahltknesset-ne-ud-dev.conllu" inputs/he-dev.conllu f07b403c446f98f229246147fa79255f9f7e66aa3ae8e927e98c4d749104910b
    download https://raw.githubusercontent.com/Clear-Bible/macula-greek/8423afe47b9e8f24b7772e808af45c7159a6fe7e/SBLGNT/tsv/macula-greek-SBLGNT.tsv inputs/grc.tsv 7f71504fdee8659bdd9f85342e4103d645864c2851b8205915bb298f0c004cc5 ;;
*) echo "usage: $0 models|training|folio" >&2; exit 1 ;;
esac
