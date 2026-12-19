#!/usr/bin/env python3
"""Stage the OXR-1.0 F32-source confirmation Kaggle kernel at a pushed commit.

usage: python3 stage.py NEW_DIRECTORY [--commit <40-hex>]
"""
import hashlib
import json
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
    commit = argv[argv.index("--commit") + 1] if "--commit" in argv else git("rev-parse", "HEAD")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise SystemExit(f"stage: not a 40-hex commit: {commit!r}")
    if not git("branch", "-r", "--contains", commit):
        raise SystemExit("stage: commit is not on any pushed branch; the kernel clones from GitHub")
    if target.exists():
        raise SystemExit("stage: staging directory already exists")
    rendered = (HERE / "kernel.py").read_text().replace("@COMMIT@", commit)
    if "@" + "COMMIT@" in rendered:
        raise SystemExit("stage: unrendered placeholder")
    compile(rendered, "staged-kernel.py", "exec")
    target.mkdir(parents=True)
    (target / "kernel.py").write_text(rendered)
    metadata = HERE / "kernel-metadata.json"
    if not metadata.exists():
        metadata = HERE / "kernel-metadata.example.json"
    (target / "kernel-metadata.json").write_bytes(metadata.read_bytes())
    manifest = {"script_version": "oxr-kaggle-f32source-v1", "commit": commit,
                "run_py_sha256": hashlib.sha256((HERE / "run.py").read_bytes()).hexdigest(),
                "files_sha256": {n: hashlib.sha256((target / n).read_bytes()).hexdigest()
                                 for n in ("kernel.py", "kernel-metadata.json")}}
    (target / "source-closure.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
