"""Evaluate the Ancient Greek transformer comparison on Perseus only."""

from pos_audit import inputs, score, predict, MANIFEST
import json
from pathlib import Path
import argparse
import stanza

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    proc = {"pos": "perseus_grc-pranaydeeps", "tokenize": "perseus"}
    stanza.download("grc", package=None, processors=proc, verbose=False)
    pipe = stanza.Pipeline(
        "grc",
        package=None,
        processors=proc,
        tokenize_pretokenized=True,
        download_method="reuse_resources",
    )
    words, labels, _ = zip(
        *inputs(json.loads(MANIFEST.read_text())["perseus"], args.data)
    )
    r = score(labels, predict(pipe, words))
    print(r["accuracy"])
    args.output.write_text(
        json.dumps(
            dict(processors=proc, version=stanza.__version__, surface=r),
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
