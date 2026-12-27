#!/usr/bin/env bash
# Package compiled Linux x64 apps alongside a verified native pipeline and scanner.
set -euo pipefail
if [[ $# != 7 ]]; then
    echo "Usage: $0 folio|office app-source flutter-bundle cli crisp-ar diacritics-source output" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/../.." && pwd)
case "$1" in
    folio) gui=crispfolio; cli=folio ;;
    office) gui=crispoffice; cli=crispoffice ;;
    *) exit 2 ;;
esac
for f in "$3/$gui" "$4" "$5" "$6/build/arud/crisp-arud"; do
    test -x "$f" || { echo "Missing executable $f" >&2; exit 1; }
done
mkdir -p "$7"
out=$(realpath "$7")
name="$gui-nlp-linux-x64"
dest="$out/$name"
mkdir "$dest"
mkdir "$dest"/{bin,licenses,libexec}
cp -a "$3" "$dest/desktop"
install -m 755 "$4" "$dest/libexec/$cli"
install -m 755 "$5" "$dest/libexec/crisp-ar"
install -m 755 "$6/build/arud/crisp-arud" "$dest/libexec/crisp-arud"
cp "$root/LICENSE" "$dest/licenses/CrispEmbed"
cp "$root/NOTICE.latincy" "$dest/licenses/"
cp "$root/ggml/LICENSE" "$dest/licenses/ggml"
cp "$6/LICENSE" "$dest/licenses/crisp-diacritics"
cp "$6/third_party/poetry-kitab/LICENSE" "$dest/licenses/poetry-kitab"
cp "$2/LICENSE" "$dest/licenses/$gui"
if test -f "$2/NOTICE"; then cp "$2/NOTICE" "$dest/licenses/"; fi
# Use fixed relative paths. No PATH lookup or unquoted shell input.
launcher() {
    local file=$1 target=$2
    cat >"$file" <<'SH'
#!/bin/sh
set -eu
base=$(dirname "$(dirname "$(readlink -f "$0")")")
export CRISP_ARUD_EXECUTABLE="${CRISP_ARUD_EXECUTABLE-$base/libexec/crisp-arud}"
SH
    if [[ $cli = folio ]]; then
        echo 'export CRISPNLP_EXECUTABLE="${CRISPNLP_EXECUTABLE-$base/libexec/crisp-ar}"' >>"$file"
    else
        echo 'export CRISPOFFICE_CRISP_AR="${CRISPOFFICE_CRISP_AR-$base/libexec/crisp-ar}"' >>"$file"
    fi
    printf 'exec "$base/%s" "$@"\n' "$target" >>"$file"
    chmod 755 "$file"
}
launcher "$dest/bin/$cli" "libexec/$cli"
launcher "$dest/bin/$gui-desktop" "desktop/$gui"
cat >"$dest/README.txt" <<TXT
Run bin/$gui-desktop for the graphical app or bin/$cli for the command line.
Keep this directory together. The launchers locate the language
helpers relative to their installation directory. The package includes
the CrispNLP executable and Crisp Arud scanner. Download language models
from the app or CLI before offline analysis. No weights are bundled.

Linux x86-64 with AVX2, GTK 3 and libsecret. This is an unsigned preview.
See licenses/ and the Flutter asset notices for third-party terms.
Run sha256sum -c SHA256SUMS here to verify the unpacked files.
TXT
(cd "$dest"; LC_ALL=C find . -type f ! -path './SHA256SUMS' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >SHA256SUMS)
tar czf "$dest.tar.gz" -C "$out" "$name"
(cd "$out"; sha256sum "$name.tar.gz" >"$name.tar.gz.sha256")
