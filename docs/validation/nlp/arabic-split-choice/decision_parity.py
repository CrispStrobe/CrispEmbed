"""Measure F32-to-Q8 change in the sealed chooser on permissive development."""
from pathlib import Path
import json
import subprocess

import numpy as np

from arabic_split_choice import (
    MODELS, SEALED, development, load_panel, outputs, validate, vocabulary,
)
from report_refinement import check, digest, read

validate()
columns = vocabulary()
seal = read(SEALED)
check(all(digest(v) == seal["model_sha256"][k] for k, v in MODELS.items()), "Q8 inputs changed")
rows = list(development())
q8 = load_panel(rows, columns)
base = Path("ar.original-f32.gguf")
subprocess.run(
    ["python", "tools/nlp/export_v3.py", "ar", "ar_v2_md-f32.gguf", base,
     "--compact", "ar.refined.pt", "--split", "ar.split.pt"],
    check=True,
)
MODELS.update(released=base, ordinary=Path("ar.ordinary-f32.gguf"), affix=Path("ar.affix-f32.gguf"))
f32 = load_panel(rows, columns)
valid = np.fromiter((tag is not None for tag in q8.gold), bool)
check(q8.positions == f32.positions, "native POS alignment changed")
disputed = np.zeros(len(valid), dtype=bool)
for panel in (q8, f32):
    for name in ("ordinary", "affix"):
        disputed |= panel.tags[name] != panel.tags["released"]
report = {}
for (name, a), b in zip(outputs(q8, seal).items(), outputs(f32, seal).values(), strict=True):
    report[name] = dict(
        tokens=int(valid.sum()),
        changed=int(((a != b) & valid).sum()),
        disputed=int((disputed & valid).sum()),
        changed_disputed=int(((a != b) & disputed & valid).sum()),
        q8_correct=int((a == q8.gold).sum()),
        f32_correct=int((b == q8.gold).sum()),
    )
result = dict(fit=digest(SEALED), original_f32=digest(base), metrics=report)
Path("ar.split-choice-decision-parity.json").write_text(json.dumps(result, indent=2) + "\n")
print(result)
