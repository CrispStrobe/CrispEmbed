"""Reassemble an eligible private FireRed output. Never contacts a hub.

Run on the staging host with gguf and numpy installed:
python tests/firered_ocr_reassemble.py OUTPUT_DIRECTORY q8_0
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import firered_ocr_precision as precision
from firered_ocr_hosted import LANE


def assemble(folder, kind, report, old):
    precision.require(kind in precision.verify_report(report, old), "ineligible candidate")
    model = old["models"][kind]
    dest = folder / f"firered-ocr-{kind}-{model['sha256'][:12]}.gguf"
    parts = report["precision"][kind]["private_parts"]
    whole = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        path = Path(temp) / "candidate.gguf"
        with path.open("xb") as out:
            for name, size, digest in parts:
                source = folder / name
                precision.require(not source.is_symlink() and source.is_file()
                                  and source.stat().st_size == size, f"invalid part {name}")
                part = hashlib.sha256()
                with source.open("rb") as stream:
                    while block := stream.read(1024 * 1024):
                        part.update(block)
                        whole.update(block)
                        out.write(block)
                precision.require(part.hexdigest() == digest, f"corrupt part {name}")
        precision.require(path.stat().st_size == model["bytes"] and whole.hexdigest() == model["sha256"],
                          "file differs from decoded control")
        expected = json.loads((folder / f"{kind}-inventory.json").read_text(encoding="utf-8"))
        precision.require(precision.inventory(path) == expected, "inventory mismatch")
        # Expose only a complete file, without replacing an earlier candidate.
        os.link(path, dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("kind", choices=list(precision.BARS))
    args = parser.parse_args()
    control = Path(__file__).resolve().parents[1] / LANE / "hosted-ngram.json"
    print(assemble(args.folder, args.kind,
                   json.loads((args.folder / "report.json").read_text(encoding="utf-8")),
                   json.loads(control.read_text(encoding="utf-8"))))
