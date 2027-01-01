#!/usr/bin/env python3
"""Compare whole PNG and horizontal strip reads without reference tensors."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import time

from nuqta_ocr_dump import SOURCE, STOPS, check, digest
from nuqta_ocr_lines import bands


def invoke(probe, weights, tokenizer, path):
    start = time.monotonic()
    proc = subprocess.run([probe, weights, "--read", tokenizer, path],
                          capture_output=True, check=True, timeout=360)
    elapsed = round(time.monotonic() - start, 3)
    text = proc.stdout.decode("utf-8")
    (prompt, count, stop), = re.findall(r"^prompt=(\d+) generated=(\d+) eos=(\d+)$",
                                       proc.stderr.decode("utf-8"), flags=re.M)
    if not text or int(stop) not in STOPS or not 1 <= int(count) <= 256:
        raise ValueError(f"Incomplete read for {path.name}")
    return dict(text=text, seconds=elapsed, prompt_tokens=int(prompt), generated=int(count), stop=int(stop))


def run(probe, weights, tokenizer, output, images):
    from PIL import Image

    check(tokenizer.parent, {tokenizer.name: SOURCE["tokenizer.json"]})
    output.mkdir()
    pins = dict(probe=digest(probe), weights=digest(weights), reader=digest(Path(__file__)),
                splitter=digest(Path(__file__).with_name("nuqta_ocr_lines.py")))
    for path in images:
        print(path.name, flush=True)
        page = invoke(probe, weights, tokenizer, path)
        lines = []
        with Image.open(path) as image, TemporaryDirectory() as work:
            if image.mode != "RGB":
                raise ValueError("Expected frozen RGB input")
            for top, bottom in bands(image):
                strip = image.crop((0, top, image.width, bottom))
                part = Path(work) / "strip.png"
                strip.save(part)
                lines.append(dict(interval=[top, bottom], rgb_sha256=sha256(strip.tobytes()).hexdigest(),
                                  **invoke(probe, weights, tokenizer, part)))
        record = dict(**pins, image=digest(path), page=page, lines=lines)
        with (output / (path.stem + ".json")).open("x") as stream:
            json.dump(record, stream, indent=2, ensure_ascii=False)
            stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("probe", "weights", "tokenizer", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("images", type=Path, nargs="+")
    run(**vars(parser.parse_args()))
