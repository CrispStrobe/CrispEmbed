"""Prepare a blind POS review panel from the untouched Persian MultiCoNER dev text."""

import hashlib
import json
from pathlib import Path

from eval_spans import dataset
from persian_names import PINS, conll
from prepare_ud import MANIFEST, read_pinned
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES, inputs, keys

SOURCE = (
    "https://huggingface.co/datasets/MultiCoNER/multiconer_v2/resolve/"
    "4be2d62c912977ee26ed14d2553a4fe17ca3d980/FA-Farsi/fa_dev.conll"
)


def main():
    train, dev, pos = Path("fa_train.conll"), Path("fa_dev.conll"), Path("fa.soft.jsonl")
    check(digest(train) == PINS["train"] and digest(dev) == PINS["dev"],
          "wrong Persian MultiCoNER inputs")
    check(digest(pos) == read(V3.parent / "distilled/distillation.json")["fa"]["input"],
          "wrong Persian POS input")
    pool = []
    for index, (words, _) in enumerate(conll(dev), 1):
        if not 6 <= len(words) <= 35:
            continue
        text = " ".join(words)
        ref = f"dev:{index}"
        uid = hashlib.sha256(f"{SOURCE}#{ref}:0 {text}".encode()).hexdigest()
        pool.append((set(keys(words)), dict(id=uid, ref=ref, segment=0, text=text,
                                            source=SOURCE, genre="persian-multiconer")))
    wanted = {k for signature, _ in pool for k in signature}
    seen = set()

    def screen(words):
        seen.update(key for key in keys(words) if key in wanted)

    for words, _ in conll(train):
        screen(words)
    with pos.open(encoding="utf-8") as lines:
        for line in lines:
            screen(json.loads(line)[2])
    perdt = read_pinned(Path("data"), read(MANIFEST)["perdt"]["splits"]["test"])[".conllu"]
    for panel in (dataset(perdt)[0], inputs(read(SOURCES)["fa_seraji"], Path("data"))[0]):
        for row in panel:
            screen(row.forms)

    survivors = [(signature, row) for signature, row in pool if signature.isdisjoint(seen)]
    selected = []
    for signature, row in sorted(survivors, key=lambda x: x[1]["id"]):
        if signature.isdisjoint(seen):
            selected.append(row)
            seen.update(signature)
        if len(selected) == 48:
            break
    check(len(selected) == 48, "review quota not met")
    result = dict(use="evaluation_only", status="needs_review", language="fa",
                  source=dict(url=SOURCE, sha256=PINS["dev"], license="CC BY 4.0",
                              credit="Besnik Fetahu, Sudipta Kar, Zhiyu Chen, Oleg Rokhlenko and Shervin Malmasi"),
                  exclusions=dict(multiconer_train=PINS["train"], pos=digest(pos),
                                  perdt=digest(Path("data/fa_perdt-ud-test.conllu")),
                                  seraji=digest(Path("data/fa_seraji-ud-test.conllu"))),
                  candidates=len(pool), retained=len(survivors),
                  panels={"persian-multiconer": selected})
    Path("persian.review.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(len(pool), len(survivors), len(selected), flush=True)


if __name__ == "__main__":
    main()
