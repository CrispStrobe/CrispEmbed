"""Frozen post-release comparison on the four devotional readers in CrispFolio PR 103."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import requests

from arabic import BASE, keys, prepare, words
from eval_arabic import compare, Diacritizer

PINS = Path(__file__).with_name("devotional_sources.json")
EXPECTED = {
    "font": "b0235c5b60907f04afdc2a130c74d477d67f47c68f67e83a4ed8939ed16ca561",
    "pilot": "9f4d5564611149d8f062fb1580c5e6bda22ef7e105ae34f1e5c9408c1c4b73ae",
    "ichkil": "58512cdcb82777174786fee001cf03a6c81e527369ae2a4328e32a01070f19fd",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "fonts", "pilot", "ichkil", "library", "report"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.fonts / "scripts"))
    from compare_arabic import load, tashkeel
    files = dict(font=args.fonts / "dist/CrispTashkeelProse.ttf", pilot=args.pilot, ichkil=args.ichkil)
    for name, file in files.items():
        if hashlib.sha256(file.read_bytes()).hexdigest() != EXPECTED[name]:
            raise ValueError(f"{name} changed")
    groups, _ = prepare(args.folder)
    seen = set()
    for _, rows in groups.values():
        for row in rows:
            seen.update(keys(row))
    font = load(files["font"])
    engines = {name: Diacritizer(str(args.library), str(files[name])) for name in ("pilot", "ichkil")}
    report = dict(sha256=EXPECTED, stride=5, works={})
    try:
        for record in json.loads(PINS.read_text()):
            if record["licence"] != "CC-BY-4.0" or record["source"] != "thaqalayn":
                raise ValueError("unexpected source")
            response = requests.get(BASE + record["revision"] + "/" + record["path"], timeout=90)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != record["sha256"]:
                raise ValueError("source changed")
            rows = list(csv.reader(io.StringIO(response.content.decode("utf-8-sig"))))
            if len(rows) != record["passages"]:
                raise ValueError("passage count changed")
            pool, exact = [], set()
            for ref, text in rows:
                row = list(words(text))
                plain = " ".join(w for w, _ in row)
                if not row or plain in exact or keys(row) & seen:
                    continue
                pool.append(row)
                exact.add(plain)
            for row in pool:
                seen.update(keys(row))
            if not pool:
                raise ValueError("no eligible reports")
            scores = {name: Counter() for name in files}
            for row in pool[::5]:
                text = " ".join(w for w, _ in row)
                compare(row, words(tashkeel.shape_to_diacritized(*font, text)), scores["font"])
                for name, model in engines.items():
                    compare(row, words(model.restore(text)), scores[name])
            result = dict(available=len(rows), eligible=len(pool), sampled=len(pool[::5]), scores=scores)
            report["works"][record["id"]] = result
            print(record["id"], len(pool), scores["pilot"]["words"], flush=True)
    finally:
        for model in engines.values():
            model.close()
    report["total"] = {name: sum((v["scores"][name] for v in report["works"].values()), Counter())
                       for name in files}
    for scores in report["total"].values():
        if scores["words"] != report["total"]["pilot"]["words"]:
            raise ValueError("misaligned reports")
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(report["total"])


if __name__ == "__main__":
    main()
