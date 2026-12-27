#!/usr/bin/env python3
"""Download and verify the pinned files for one UD source."""

import argparse
import json
from pathlib import Path
from urllib.request import urlopen

from prepare_ud import MANIFEST, verify_pin, write_atomic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = json.loads(MANIFEST.read_text(encoding="utf-8"))
    # Cross-checks stay outside the manifest used by the training readers.
    extra = json.loads(MANIFEST.with_name("transfer_sources.json").read_text(encoding="utf-8"))
    if sources.keys() & extra.keys() or any(set(row["splits"]) != {"test"} for row in extra.values()):
        parser.error("transfer corpora must be distinct and test-only")
    sources.update(extra)
    parser.add_argument("source", choices=sources)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    source = sources[args.source]
    base = (
        f"https://raw.githubusercontent.com/{source['repository']}/{source['revision']}"
    )
    files = {}
    try:
        for split in source["splits"].values():
            for name, expected in split.items():
                with urlopen(f"{base}/{name}", timeout=60) as response:
                    data = response.read()
                verify_pin(name, data, expected)
                files[name] = data
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            write_atomic(args.output_dir / name, data)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
