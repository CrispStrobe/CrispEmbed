#!/usr/bin/env bash
# Evaluate the local checkpoints from the Hebrew POS continuation experiments.
set -euo pipefail
case "${1:-morphology}" in
    morphology) prefix=morph; arms=(morph-control morph-aux);;
    vowels) prefix=vowels; arms=(vowels-control vowels-macula vowels-mishnah);;
    historical) prefix=historical; arms=(historical-control historical-biblical historical-postrab);;
    *) echo "Usage: $0 [morphology|vowels|historical]" >&2; exit 2;;
esac
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p baseline
python - <<'PY'
from pathlib import Path
import hashlib,json
from urllib.request import urlretrieve
card=json.loads(Path("examples/wasm-nlp/variants.json").read_text())["he-biblical-library-names"]
p=Path("baseline/names.gguf")
urlretrieve(card["url"],p)
assert hashlib.sha256(p.read_bytes()).hexdigest()==card["sha256"]
PY
for arm in "${arms[@]}";do
    python tools/nlp/export_v3.py he he_v2_md-f32.gguf "$arm/he-f32.gguf" \
        --compact "$arm/final.pt" --split he.partial.pt
    build/crispembed-quantize "$arm/he-f32.gguf" "$arm/he-q8.gguf" q8_0 \
        --tensor-type mixer.weight=f32 --tensor-type arc.weight=f32 --tensor-type labels.weight=f32 \
        >"$arm/quant.log" 2>&1
    python tools/nlp/pos_parity.py build/eval-crisp-ar he "$arm/parity.json" \
        "$arm"/he-{f32,q8}.gguf --compact "$arm/final.pt" \
        --split he.partial.pt --diff build/crispembed-diff-arabic
    python tools/nlp/hebrew_expanded_pack.py "$arm/he-q8.gguf" baseline/names.gguf \
        "$arm/release.gguf" "$arm/pack.json"
done
python - "${arms[@]}" <<'PY'
from pathlib import Path
import json,re,sys
parts=[json.loads(Path(arm,"pack.json").read_text()) for arm in sys.argv[1:]]
hashes=[row["pos_sha256"] for row in parts]
assert all(re.fullmatch(r"[a-f0-9]{64}", digest) for digest in hashes)
path=Path("src/nlp/context.cpp")
text=path.read_text()
old='matches("pos.sha256", "b0adcfa359da2841dc387c80d1d5d122cf65962cd132a14ec2fa7c9206687a52")'
assert text.count(old)==1
supplement="".join(f' ||\n                     matches("pos.sha256", "{digest}")' for digest in hashes)
path.write_text(text.replace(old,old+supplement))
PY
cmake --build build --parallel 2 --target eval-crisp-ar >"$prefix-eval-build.log" 2>&1
for arm in "${arms[@]}";do
    python tools/nlp/hebrew_clitic_eval.py "$arm/release.gguf" "$arm/native.json"
    python tools/nlp/hebrew_clitic_accents.py build/eval-crisp-ar "$arm/release.gguf" "$arm/accents.json"
done
python - "$prefix" "${arms[@]}" <<'PY'
from pathlib import Path
import json,sys
from hebrew_expanded_eval import modern_panels
prefix, *arms = sys.argv[1:]
models = {"names": Path("released.gguf")}
models.update({arm.removeprefix(prefix + "-"): Path(arm, "release.gguf") for arm in arms})
Path(f"{prefix}-modern.json").write_text(json.dumps(modern_panels(models), indent=2) + "\n")
PY
