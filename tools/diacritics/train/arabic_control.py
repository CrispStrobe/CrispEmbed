"""Small paired comparison with the existing Ichkil model on held-out reports."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from eval_arabic import compare, Diacritizer, prepare, words


def main():
    folder, out, library, control = map(Path, sys.argv[1:])
    groups, _ = prepare(folder)
    results = {}
    for path in (control, out / "arabic-q8_0.gguf"):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if path == control and digest != "58512cdcb82777174786fee001cf03a6c81e527369ae2a4328e32a01070f19fd":
            raise ValueError("unexpected Ichkil weights")
        native = Diacritizer(str(library), str(path))
        stats = results[path.name] = {"sha256": digest, "works": {}}
        try:
            for name, (role, rows) in groups.items():
                if role != "test":
                    continue
                counts = Counter()
                for row in rows[::20]:
                    text = " ".join(w for w, _ in row)
                    compare(row, words(native.restore(text)), counts)
                stats["works"][name] = counts
                print(path.name, name, counts, flush=True)
        finally:
            native.close()
    (out / "control.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
