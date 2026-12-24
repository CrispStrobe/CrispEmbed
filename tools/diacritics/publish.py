#!/usr/bin/env python3
"""Convert a published diacritizer and put the GGUF files on Hugging Face.

  python tools/diacritics/publish.py nakdimon WORK            # convert and check only
  HF_TOKEN=... python tools/diacritics/publish.py nakdimon WORK --upload

tools/diacritics/publication.json names the sources and the files, each with
its SHA-256. The files are those that were measured for docs/diacritics.md: if
one comes out differently, nothing is uploaded. After the upload every file is
fetched again without the token and compared.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(url: str, path: Path, expected: str) -> None:
    for wait in (2, 8, 30, 0):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                path.write_bytes(r.read())
            break
        except OSError:
            if not wait:
                raise
            time.sleep(wait)
    if sha256(path) != expected:
        sys.exit(f"{url} has another hash: {sha256(path)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    spec = json.loads(Path(__file__).with_name("publication.json").read_text(encoding="utf-8"))
    p.add_argument("model", choices=sorted(spec))
    p.add_argument("work", type=Path)
    p.add_argument("--upload", action="store_true")
    a = p.parse_args()
    spec = spec[a.model]
    sources, out = a.work / "sources", a.work / "files"
    sources.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=True)
    for name, (url, expected) in spec["sources"].items():
        fetch(url, sources / name, expected)
    for name, expected in spec["files"].items():
        kind = name.removesuffix(".gguf").rsplit("-", 1)[1]
        command = [sys.executable, str(ROOT / "models/convert-diacritizer-to-gguf.py"), a.model]
        command += [str(sources / spec["model"]), str(sources / spec["config"]), str(out / name), "--type", kind]
        subprocess.run(command, check=True)
        if sha256(out / name) != expected:
            sys.exit(f"{name} is not the file that was measured")
    (out / "README.md").write_bytes((ROOT / spec["card"]).read_bytes())
    (out / "LICENSE").write_bytes((sources / "LICENSE").read_bytes())
    if not a.upload:
        print("all files are as measured; nothing uploaded")
        return

    from huggingface_hub import HfApi

    commit = HfApi(token=os.environ["HF_TOKEN"]).upload_folder(
        repo_id=spec["repo"], folder_path=str(out), commit_message="Add files converted for CrispEmbed")
    print("commit", commit.oid)
    back = a.work / "back"
    back.mkdir(exist_ok=True)
    for f in sorted(out.iterdir()):
        url = f"https://huggingface.co/{spec['repo']}/resolve/{commit.oid}/{f.name}"
        fetch(url, back / f.name, sha256(f))
        print(sha256(f), url)


if __name__ == "__main__":
    main()
