#!/usr/bin/env python3
"""Source-only BF16 line-break diagnostics on the synthetic PDFium controls."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time
from unittest.mock import patch

from nuqta_ocr_dump import SOURCE, STOPS, check, digest, profile, upstream, validate_ids

EXPLICIT = profile.PROMPT + " Preserve each line break in the image."


def bands(image):
    """Split clean horizontal text only. Keep the page width and split gaps at their midpoint."""
    gray = image.convert("L")
    active = [y for y in range(gray.height) if gray.crop((0, y, gray.width, y + 1)).getextrema()[0] < 192]
    if not active:
        raise ValueError("Blank input")
    gap = max(8, image.height // 20)
    cuts = [(a + b + 1) // 2 for a, b in zip(active, active[1:]) if b - a - 1 >= gap]
    if len(cuts) > 7:
        raise ValueError("Outside short control bounds")
    return list(zip([0] + cuts, cuts + [image.height]))


def run(model, source, pages, output):
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(0)
    check(model, SOURCE)
    prep = upstream(source, "preprocess.py")
    backend = upstream(source, "backends.py").TransformersBackend(str(model), device_map="cpu")
    if set(backend.eos) != STOPS:
        raise ValueError("Unexpected stops")
    generate = backend.model.generate

    def read(rgb, prompt):
        image = prep.prepare(rgb)
        calls = []

        def observe(**kwargs):
            result = generate(**kwargs)
            n = kwargs["input_ids"].shape[1]
            ids = result[0, n:].tolist()
            validate_ids(ids, len(ids))
            calls.append(dict(prompt_tokens=n, ids=ids))
            return result

        start = time.monotonic()
        with patch.object(backend.model, "generate", observe):
            text, = backend.generate([(image, prompt)], max_new_tokens=96)
        call, = calls
        return dict(text=text, seconds=round(time.monotonic() - start, 3), size=list(image.size),
                    rgb_sha256=sha256(image.tobytes()).hexdigest(), **call)

    output.mkdir()
    for name in ("dues", "order", "room", "visit"):
        path = pages / (name + ".png")
        print(name, flush=True)
        page = prep.load_image(path)
        intervals = bands(page)
        baseline = read(page, profile.PROMPT)
        explicit = read(page, EXPLICIT)
        lines = [read(page.crop((0, top, page.width, bottom)), profile.PROMPT) for top, bottom in intervals]
        record = dict(revision=profile.SOURCE_REVISION, upstream=profile.PREPROCESS_REVISION,
                      script=digest(Path(__file__)), image=digest(path), explicit_prompt=EXPLICIT,
                      baseline=baseline, explicit=explicit, intervals=intervals, lines=lines)
        (output / (name + ".json")).write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "source", "pages", "output"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
