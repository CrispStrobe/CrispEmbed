"""Generate Arabic component training rows with optional vowel marks removed.

The training group is expanded to individual components. Development uses
the deployed splitter and only the predicted representative gets a target.
No test tokens are emitted.
"""

import json
from pathlib import Path

from augment_ar import plain
from expand_train import signature
from refine_pos import component_row, digest
from train_split import load


def main():
    source = Path("../ar.components.jsonl")
    receipt = json.loads(Path(str(source) + ".receipt.json").read_text())
    if receipt["language"] != "ar" or digest(source) != receipt["output_sha256"]:
        raise ValueError("invalid source")
    rows = [json.loads(row) for row in source.read_text().splitlines()]
    denied = {signature(row[2], "ar") for row in rows if row[0] != "train"}
    external = Path("../padt.jsonl")
    if [digest(external)] != [
        item["sha256"] for item in receipt["external_exclusions"]
    ]:
        raise ValueError("unexpected external exclusion")
    for line in external.read_text().splitlines():
        split, _, words, _ = json.loads(line)
        if split != "test":
            raise ValueError("expected external test data")
        denied.add(signature(words, "ar"))
    expand = load(Path("../ar.split.pt"))
    target = Path("ar.expand.jsonl")
    seen = set()
    counts = dict(original=0, plain=0, dev=0)
    with target.open("x", encoding="utf-8") as out:
        for split, domain, forms, groups, indices, tags, *extra in rows:
            if split == "test":
                continue
            if split == "dev":
                words, reps = expand(forms)
                # Reconstruct groups that preserve the absolute representative
                # positions used by train_pos.read, including intervening words.
                boundaries = [0, *reps[1:], len(words)]
                parts = [words[a:b] for a, b in zip(boundaries, boundaries[1:])]
                offsets = [i - b for i, b in zip(reps, boundaries)]
                print(
                    json.dumps(
                        [split, domain, forms, parts, offsets, tags], ensure_ascii=False
                    ),
                    file=out,
                )
                counts["dev"] += 1
                continue
            if split != "train":
                raise ValueError("unexpected split")
            words, labels = component_row(groups, indices, tags, extra[0])
            for kind, change in [("original", str), ("plain", plain)]:
                surfaces = tuple(map(change, forms))
                if surfaces in seen or signature(surfaces, "ar") in denied:
                    continue
                seen.add(surfaces)
                tokens = list(map(change, words))
                print(
                    json.dumps(
                        [
                            "train",
                            domain,
                            tokens,
                            [[w] for w in tokens],
                            [0] * len(tokens),
                            labels,
                        ],
                        ensure_ascii=False,
                    ),
                    file=out,
                )
                counts[kind] += 1
    Path(str(target) + ".receipt.json").write_text(
        json.dumps(
            dict(
                language="ar",
                source=digest(source),
                counts=counts,
                output_sha256=digest(target),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
