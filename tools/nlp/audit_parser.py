"""Evaluate fixed-root attachment and Hebrew token entity calibration on pinned Q8s."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

from prepare_ud import prepare, REL

ROOT = Path(__file__).resolve().parents[2]
SOURCES = dict(he="iahlt-knesset", ar="padt", fa="perdt", grc="perseus", la="ittb")
CLASSES = ("O", "PER", "LOC", "ORG")


def evaluate(binary, model, lang, rows):
    text = "".join(" ".join(words) + "\n" for _, _, words, _ in rows)
    out = subprocess.run([binary, model, lang, "--audit"], input=text.encode(),
                         check=True, stdout=subprocess.PIPE).stdout.decode("ascii")
    for (_, _, words, labels), line in zip(rows, out.splitlines(), strict=True):
        tokens = []
        for i, (gold, pred) in enumerate(zip(labels, line.split(), strict=True)):
            pos, rel, ent, old, new, cls, margin = pred.split("/")
            if len(words) != len(labels) or not (0 <= int(old) < len(words) and 0 <= int(new) < len(words)):
                raise ValueError("invalid alignment")
            if (int(old) == i) != (int(new) == i):
                raise ValueError("root changed")
            tokens.append((gold, pos, rel, CLASSES.index(ent), int(old), int(new), int(cls), float(margin)))
        yield tokens


def entities(sentences, threshold):
    c = Counter(gold=0, predicted=0, hits=0, tokens=0)
    for tokens in sentences:
        for (_, _, tag, _), pos, _, default, _, _, label, margin in tokens:
            if tag < 0:
                continue
            guess = default if threshold is None else (label if pos != "PUNCT" and margin > threshold else 0)
            c["tokens"] += 1
            c["gold"] += tag != 0
            c["predicted"] += guess != 0
            c["hits"] += guess == tag != 0
    return dict(c, f1=2 * c["hits"] / max(1, c["gold"] + c["predicted"]))


def attachment(sentences):
    c = Counter(sentences=len(sentences), fixed=0, broken=0, changed=0)
    for tokens in sentences:
        for i, ((_, rel, _, head), _, relation, _, old, new, _, _) in enumerate(tokens):
            if head < 0 and rel < 0:
                continue
            gold = head if head >= 0 else i
            c["changed"] += old != new
            c["fixed"] += old != gold == new
            c["broken"] += old == gold != new
            c["uas_tokens"] += 1
            c["las_tokens"] += rel >= 0
            for key, guess in (("greedy", old), ("tree", new)):
                c[key + "_uas"] += guess == gold
                c[key + "_las"] += guess == gold and rel >= 0 and REL[rel] == relation
    return dict(c)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "models", "data", "report"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    models = json.loads((ROOT / "examples/wasm-nlp/models.json").read_text())
    report = {}
    for lang, source in SOURCES.items():
        path = args.models / (lang + ".gguf")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha != models[lang]["sha256"]:
            raise ValueError("model changed")
        record = report[lang] = dict(source=source, sha256=sha)
        if lang == "he":
            data, _ = prepare("train", source, args.data)
            rows = [r for r in map(json.loads, data.splitlines()) if r[0] == "dev"]
            dev = list(evaluate(args.binary, path, lang, rows))
            sweep = [dict(threshold=t, **entities(dev, t)) for t in (None, -0.5, 0.5, -1, 1, -2, 2, -3, 3)]
            threshold = max(sweep, key=lambda x: x["f1"])["threshold"]
            record.update(dev=sweep, threshold=threshold)
        data, _ = prepare("eval", source, args.data)
        record["data"] = hashlib.sha256(data).hexdigest()
        test = list(evaluate(args.binary, path, lang, list(map(json.loads, data.splitlines()))))
        record.update(attachment(test))
        if lang == "he":
            record.update(default=entities(test, None), calibrated=entities(test, threshold))
        print(lang, record["fixed"], record["broken"], flush=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
