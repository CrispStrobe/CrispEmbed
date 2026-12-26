"""Generate a small scorecard without redistributing test text or PyTorch logits."""

import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(root):
    test = load(root / "test.json")
    scores = next(iter(test["models"].values()))
    span = next(iter(load(root / "spans.json")["models"].values()))
    parity = load(root / "parity.json")
    panel = parity["models"]
    q8 = next(p for p in panel if p.endswith("q8_0.gguf"))
    hashes = {
        p: h
        for h, p in (
            line.split() for line in (root / "sha256.txt").read_text().splitlines()
        )
    }
    assert set(panel) == set(hashes) == set(parity["diff"])
    assert list(test["models"]) == [q8]
    for path, stats in panel.items():
        stats["sha256"] = hashes[path]
        stats["bytes"] = Path(path).stat().st_size
    return dict(
        accuracy=scores["pos_accuracy"],
        hits=scores["pos_correct"],
        scored=scores["pos_tokens"],
        pretokenized=span["pretokenized"],
        span_pos=span["span_pos"],
        panel=panel,
        q4_variants=load(root / "precision.json"),
    )


def main():
    report = {}
    for lang in ("ar", "grc", "he", "fa", "la"):
        compact = Path("compact") / lang
        reference = Path("v3") / lang
        brief = {"compact": summarize(compact), "reference": summarize(reference)}
        for family in brief.values():
            assert family["hits"] / family["scored"] == family["accuracy"]
        brief["reference_without_split"] = next(
            iter(load(Path(lang + ".surface.json"))["models"].values())
        )["pos_accuracy"]
        brief["domains"] = load(compact / "domains.json")["domains"]
        brief["train"] = load(Path(lang + ".expand.jsonl.receipt.json"))["counts"][
            "train"
        ]
        report[lang] = brief
        print(
            lang,
            *[round(100 * brief[k]["accuracy"], 3) for k in ("compact", "reference")],
            flush=True,
        )
    Path("scorecard.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
