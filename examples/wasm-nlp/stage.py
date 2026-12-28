"""Stage pinned GGUFs under the same origin as the playground."""

import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.request import urlopen


def main():
    site = Path(sys.argv[1])
    site.mkdir(parents=True, exist_ok=True)
    models = json.loads(Path(__file__).with_name("models.json").read_text())
    models.update(json.loads(Path(__file__).with_name("variants.json").read_text()))
    for lang, model in models.items():
        name = model["sha256"] + ".gguf"
        target = site / name
        if (
            target.exists()
            and hashlib.sha256(target.read_bytes()).hexdigest() == model["sha256"]
        ):
            continue
        for attempt in range(4):
            try:
                with urlopen(model["url"], timeout=90) as response:
                    data = response.read(32 << 20)
                if hashlib.sha256(data).hexdigest() != model["sha256"]:
                    raise ValueError(f"{lang} checksum mismatch")
                target.write_bytes(data)
                print(lang, len(data), flush=True)
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)


if __name__ == "__main__":
    main()
