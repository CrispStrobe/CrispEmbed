"""Index selected original-model GGUF dumps without exporting binaries or private paths."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import zipfile

RUNS = {
    "flova-smt": 50771856674,
    "smoldocling-455": 50772226826,
    "ppocrv6": 50773536837,
    "smoldocling-451": 50774799960,
    "glm": 50776972841,
    "qwen3vl": 50777316035,
    "firered": 50780365718,
    "granite": 50831339188,
    "trocr": 50832459743,
}


def inventory(root):
    records = {}
    for family, run in RUNS.items():
        files = {}
        with zipfile.ZipFile(root / str(run) / "refs.zip") as archive:
            for info in archive.infolist():
                if not info.filename.endswith(".gguf"):
                    continue
                if info.filename in files:
                    raise ValueError(f"duplicate {family} reference")
                with archive.open(info) as stream:
                    header = stream.read(24)
                    magic, version, tensors, _ = struct.unpack("<4sIQQ", header)
                    if magic != b"GGUF" or version not in (2, 3) or not tensors:
                        raise ValueError(f"invalid {family} reference")
                    digest = hashlib.sha256(header)
                    for block in iter(lambda: stream.read(1048576), b""):
                        digest.update(block)
                files[info.filename] = dict(bytes=info.file_size, tensors=tensors, sha256=digest.hexdigest())
        if not files:
            raise ValueError(f"missing {family} reference")
        records[family] = dict(run=run, files=files)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    result = inventory(args.root)
    if args.check:
        if result != json.loads(args.check.read_bytes()):
            raise SystemExit("Reference index mismatch")
    else:
        print(json.dumps(result, indent=1, sort_keys=True))
