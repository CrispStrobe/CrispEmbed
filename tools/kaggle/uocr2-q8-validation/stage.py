#!/usr/bin/env python3
"""Stage the Unlimited-OCR-2 Q8 validation Kaggle kernel at a pushed commit.

usage: python3 stage.py NEW_DIRECTORY --device cpu|cuda|vulkan [--commit <40-hex>]

Requires KAGGLE_ACCOUNT in the environment; the account name is not stored in
the tracked template.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, text=True, capture_output=True).stdout.strip()


def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    target = Path(argv[1]).resolve()
    device = argv[argv.index("--device") + 1] if "--device" in argv else "cpu"
    if device not in ("cpu", "cuda", "vulkan"):
        raise SystemExit("stage: --device must be cpu, cuda or vulkan")
    account = os.environ.get("KAGGLE_ACCOUNT")
    if not account:
        raise SystemExit("stage: KAGGLE_ACCOUNT is required")
    commit = argv[argv.index("--commit") + 1] if "--commit" in argv else git("rev-parse", "HEAD")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise SystemExit(f"stage: not a 40-hex commit: {commit!r}")
    if not git("branch", "-r", "--contains", commit):
        raise SystemExit("stage: commit is not on any pushed branch; the kernel clones from GitHub")
    if target.exists():
        raise SystemExit("stage: staging directory already exists")
    rendered = (HERE / "kernel.py").read_text().replace("@COMMIT@", commit).replace("@DEVICE@", device)
    if "@COMMIT@" in rendered or "@DEVICE@" in rendered:
        raise SystemExit("stage: unrendered placeholder")
    compile(rendered, "staged-kernel.py", "exec")
    target.mkdir(parents=True)
    (target / "kernel.py").write_text(rendered)
    metadata = HERE / "kernel-metadata.json"
    if not metadata.exists():
        metadata = HERE / "kernel-metadata.example.json"
    rendered_metadata = metadata.read_text().replace("@DEVICE@", device).replace(
        "@GPU@", "true" if device in ("cuda", "vulkan") else "false").replace("${KAGGLE_ACCOUNT}", account)
    if "${KAGGLE_ACCOUNT}" in rendered_metadata:
        raise SystemExit("stage: unrendered account placeholder")
    json.loads(rendered_metadata)
    (target / "kernel-metadata.json").write_text(rendered_metadata)
    manifest = {"script_version": "uocr2-q8-validation-v1", "device": device, "commit": commit,
                "run_py_sha256": hashlib.sha256((HERE / "run.py").read_bytes()).hexdigest(),
                "files_sha256": {n: hashlib.sha256((target / n).read_bytes()).hexdigest()
                                 for n in ("kernel.py", "kernel-metadata.json")}}
    (target / "source-closure.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
