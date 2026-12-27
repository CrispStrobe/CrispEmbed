"""Compare the Arabic pilot with the frozen font on the same words, including endings."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from arabic import SOURCES, EXTENSION, prepare, words, IDS, LABELS, Tagger
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import Diacritizer


def compare(row, predicted, counts):
    for (a, gold), (b, guess) in zip(row, predicted, strict=True):
        if a != b:
            raise ValueError("letter alignment changed")
        if not any(x > 0 for x in gold) or min(gold) < 0:
            continue
        counts["words"] += 1
        counts["exact"] += gold == guess
        counts["internal"] += gold[:-1] == guess[:-1]
        if gold[-1] > 0:
            counts["supplied_endings"] += 1
            counts["endings_matched"] += gold[-1] == guess[-1]
        for x, y in zip(gold, guess, strict=True):
            if x > 0:
                counts["marked_letters"] += 1
                counts["letters_matched"] += x == y


def run(args):
    meta = json.loads((args.out / "train.json").read_text())
    for name, file in (("source_manifest", SOURCES), ("extension", EXTENSION)):
        if name == "extension" and name not in meta:
            continue
        if hashlib.sha256(file.read_bytes()).hexdigest() != meta[name]:
            raise ValueError(f"{name} changed")
    groups, counts = prepare(args.folder, "extension" in meta)
    if counts != meta["counts"]:
        raise ValueError("training sources or split changed")
    sys.path.insert(0, str(args.fonts / "scripts"))
    from compare_arabic import load, tashkeel
    fontfile = args.fonts / "dist/CrispTashkeelProse.ttf"
    font = load(fontfile)
    report = {"font_sha256": hashlib.sha256(fontfile.read_bytes()).hexdigest()}
    width = meta["width"]
    model = Tagger(len(IDS)+1, width, [len(LABELS)], 0)
    model.load_state_dict(torch.load(args.out / "arabic.pt", map_location="cpu", weights_only=True))
    model.eval()
    torch.set_num_threads(1)
    probe = "إنما الأعمال بالنيات وإنما لكل امرئ ما نوى"
    ids = np.array([IDS[c] for c in probe], dtype=np.int32)
    expected = model(torch.tensor(ids).unsqueeze(0))[0][0].detach().numpy()
    for kind in ("font", "f32", "f16", "q8_0"):
        if args.q8_only and kind == "font":
            continue
        results = report[kind] = {"works": {}}
        if kind != "font":
            path = args.out / f"arabic-{kind}.gguf"
            native = Diacritizer(str(args.library), str(path))
            logits = native.scores(ids)
            err = np.abs(logits - expected)
            results.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           bytes=path.stat().st_size, max_absolute_error=float(err.max()),
                           letters=len(ids), same_decision=int((logits.argmax(-1)==expected.argmax(-1)).sum()))
            if kind == "f32" and not np.allclose(logits, expected, rtol=0.001, atol=0.001):
                raise ValueError(results)
        for name, (role, rows) in groups.items():
            if role != "test" or (args.q8_only and kind != "q8_0"):
                continue
            counts = Counter()
            for row in rows:
                text = " ".join(w for w, _ in row)
                result = (tashkeel.shape_to_diacritized(*font, text) if kind == "font"
                          else native.restore(text))
                compare(row, words(result), counts)
            results["works"][name] = counts
            print(kind, name, counts, flush=True)
        if kind != "font":
            native.close()
        (args.out/"native.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "out", "fonts", "library"):
        p.add_argument(name, type=Path)
    p.add_argument("--q8-only", action="store_true", help="probe all weights and score full works only with Q8")
    run(p.parse_args())
