"""Measure v2 conversion fidelity. CPU backend with ggml's row-aligned types."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import subprocess as sp
import tempfile

import torch
from gguf import GGUFReader
from precision import HERE, compare, dump, examples


def sweep(build, src, out, language="ar", sizes=("sm", "md", "lg")):
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True, parents=True)
    panel = [e[0] for e in examples(HERE / "seed.txt")] + [
        line.split() for line in (HERE / "panel.txt").read_text().splitlines()
    ]
    if language != "ar":
        panel = [
            line.split()
            for line in (HERE / f"panel-{language}.txt").read_text().splitlines()
            if line.strip()
        ]
    report = dict(
        sentences=len(panel), tokens=sum(map(len, panel)), trials={}, published={}
    )
    with tempfile.TemporaryDirectory() as tmp:
        ref = Path(tmp) / "ref.gguf"
        for size in sizes:
            model = src / (size + ".gguf")
            gold = dump(ref, model, panel, language)
            for kind, threshold in [
                ("f32", 0.99),
                ("f16", 0.98),
                ("q8_0", 0.97),
                ("q4_0", 0.94),
            ]:
                stem = f"{language}_v2_{size}-{kind}"
                trials = report["trials"][stem] = []
                best = None
                for flags in itertools.product(
                    [False, True], repeat=3 if kind.startswith("q") else 0
                ):
                    keep = [
                        key + ".weight"
                        for key, flag in zip(["mixer", "labels", "arc"], flags)
                        if flag
                    ]
                    path = Path(tmp) / "test.gguf"
                    if kind == "f32":
                        shutil.copyfile(model, path)
                    else:
                        cmd = [build / "crispembed-quantize", model, path, kind]
                        for key in keep:
                            cmd.extend(["--tensor-type", key + "=f16"])
                        sp.run(cmd, check=True, stdout=sp.DEVNULL)
                    types = {
                        p.name: p.tensor_type.name
                        for p in GGUFReader(str(path)).tensors
                    }
                    r = compare(build, path, ref, panel, gold, language)
                    r.update(
                        types=types,
                        keep=keep,
                        bytes=path.stat().st_size,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    )
                    trials.append(r)
                    if kind == "f32" and not r["strict"]:
                        raise ValueError(r)
                    if (
                        r["minimum"] < threshold
                        or types["encoder.weight"] != kind.upper()
                    ):
                        continue
                    rank = (r["exact_tokens"], -r["bytes"], r["minimum"])
                    if best is None or rank > best:
                        best = rank
                        report["published"][stem] = len(trials) - 1
                        shutil.copyfile(path, out / (stem + ".gguf"))
                print(stem, best, trials[0]["minimum"], flush=True)
                (out / "precision.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--language", choices=("ar", "he", "grc", "la", "fa"), default="ar"
    )
    args = parser.parse_args()
    sweep(args.build, args.src, args.out, args.language)
