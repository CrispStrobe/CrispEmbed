#!/usr/bin/env python3
"""Explicit download of one pinned Nuqta model pair. Never called by the app."""
import argparse
import hashlib
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
import qwen35_nuqta_profile as profile


def fetch(directory, variant):
    model, revision, files = profile.pins(variant)
    directory.mkdir(parents=True, exist_ok=True)
    for name, size, digest in files:
        dest = directory / name
        if dest.exists():
            with dest.open("rb") as stream:
                if dest.stat().st_size != size or hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Existing file differs from pin: {dest}")
            continue
        if shutil.disk_usage(directory).free < size:
            raise OSError(f"Need {size} bytes for {name}")
        url = f"https://huggingface.co/{model}/resolve/{revision}/{name}"
        print(f"Downloading {name} ({size} bytes)", flush=True)
        with tempfile.TemporaryDirectory(dir=directory) as work:
            part = Path(work) / name
            h = hashlib.sha256()
            with urllib.request.urlopen(url, timeout=120) as response, part.open("xb") as out:
                while chunk := response.read(1024 * 1024):
                    if out.tell() + len(chunk) > size:
                        raise ValueError(f"Unexpected size: {name}")
                    out.write(chunk)
                    h.update(chunk)
            if part.stat().st_size != size or h.hexdigest() != digest:
                raise ValueError(f"Integrity check failed: {name}")
            dest.hardlink_to(part)  # Atomic, and never overwrite an existing file.
    print(f"Verified Nuqta {variant} in {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("08b", "4b"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    fetch(args.directory, args.variant)
