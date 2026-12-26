"""Fetch selected Apache-2.0 tessdata_best recognizers at a fixed revision and convert to GGUF."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import urlopen

REVISION = "e12c65a915945e4c28e237a9b52bc4a8f39a0cec"
ROOT = f"https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/{REVISION}/"
LANGS = ("deu_latf", "lat", "deu", "grc", "heb", "syr", "ara")
CONVERT = Path(__file__).resolve().parents[1] / "models/convert-tesseract-to-gguf.py"


def prepare(dest, lang):
    name = lang + ".traineddata"
    output = dest / (lang + ".gguf")
    with tempfile.TemporaryDirectory(dir=dest) as work:
        source = Path(work) / name
        with urlopen(ROOT + name, timeout=90) as response:
            data = response.read(64 * 1024 * 1024 + 1)
        if not 1024 <= len(data) <= 64 * 1024 * 1024:
            raise ValueError("Invalid traineddata size")
        source.write_bytes(data)
        tmp = Path(work) / output.name
        subprocess.run([sys.executable, str(CONVERT), "--model", str(source), "--fp16", "--output", str(tmp)],
                       check=True)
        record = dict(url=ROOT + name, license="Apache-2.0", sha256=hashlib.sha256(data).hexdigest(),
                      gguf_sha256=hashlib.sha256(tmp.read_bytes()).hexdigest())
        tmp.replace(output)
        output.with_suffix(".gguf.json").write_text(json.dumps(record, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("languages", nargs="+", choices=LANGS)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    with urlopen(ROOT + "LICENSE", timeout=30) as response:
        (args.dest / "LICENSE.tessdata_best").write_bytes(response.read())
    for lang in args.languages:
        prepare(args.dest, lang)


if __name__ == "__main__":
    main()
