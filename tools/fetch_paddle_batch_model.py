"""Download the pinned PaddleOCR-VL-1.8 F16 model for native integration tests."""

import argparse
import hashlib
from pathlib import Path
import tempfile
import urllib.request

URL = ("https://huggingface.co/cstr/paddleocr-vl-1.8-GGUF/resolve/"
       "b922e8c1af97c449479d30786096c5d1362b0c13/paddleocr-vl-1.8-f16.gguf")
SIZE = 2392875328
SHA256 = "fc6093699582feb01ee68851e8710a5ebc29423fe781fe50011fac70e38671b3"


def verify(path):
    if path.stat().st_size != SIZE:
        raise ValueError(f"{path}: expected {SIZE} bytes")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        raise ValueError(f"{path}: expected SHA-256 {SHA256}, got {digest.hexdigest()}")


def fetch(path):
    if path.exists():
        verify(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        partial = Path(temp) / "paddle.gguf"
        with urllib.request.urlopen(URL, timeout=180) as source, partial.open("xb") as dest:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                if dest.tell() + len(chunk) > SIZE:
                    raise ValueError("download exceeded the pinned model size")
                dest.write(chunk)
        verify(partial)
        # A concurrent worker may have finished first. Never replace its file.
        try:
            path.hardlink_to(partial)
        except FileExistsError:
            verify(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fetch(args.output)
    print(f"{SHA256}  {args.output}")
