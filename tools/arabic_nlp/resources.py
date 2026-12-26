"""Explicit, digest-pinned download of optional resources. Never called by the runtime."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen

BUNDLES = {
    "proofing-bin": "357540af897af5dd2a0f7fc84518cc875c4481e3e566c30ca0a5043a52290f71",
    "noprob": "96b949981e76c0d2b4892ec7aac1f1e519813ac6d55d4e39303d94822df68050",
}
ICHKIL = "58512cdcb82777174786fee001cf03a6c81e527369ae2a4328e32a01070f19fd"


def fetch(url, path, digest):
    if path.exists():
        if sha256(path.read_bytes()).hexdigest() == digest:
            return
        raise ValueError(f"{path} exists with different content")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / path.name
        h = sha256()
        with urlopen(url, timeout=90) as src, target.open("wb") as out:
            while chunk := src.read(1024 * 1024):
                h.update(chunk)
                out.write(chunk)
        if h.hexdigest() != digest:
            raise ValueError(f"Digest mismatch for {path.name}")
        target.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--variant", choices=BUNDLES, default="proofing-bin")
    args = parser.parse_args()
    base = f"https://huggingface.co/cstr/camel-morph-msa-v1.0/resolve/d5364e04/{args.variant}/"
    path = args.directory
    path.mkdir(exist_ok=True, parents=True)
    fetch(base + "manifest.json", path / "manifest.json", BUNDLES[args.variant])
    for f in json.loads((path / "manifest.json").read_text())["files"]:
        fetch(base + f["path"], path / f["path"], f["sha256"])
    fetch(
        "https://huggingface.co/cstr/ichkil-GGUF/resolve/main/ichkil-q8_0.gguf",
        path / "ichkil.gguf",
        ICHKIL,
    )
    print(
        "--manifest",
        path / "manifest.json",
        "--sha256",
        BUNDLES[args.variant],
        "--diacritizer",
        path / "ichkil.gguf",
    )
