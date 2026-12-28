"""Build a blind modern Arabic POS panel from pinned IAHLT documents."""

import hashlib
import json
from pathlib import Path

from hq_arabic import IAHLT, NER_PINS, sentences
from prepare_ud import MANIFEST
from report_refinement import V3, check, digest, read
from screen_arabic_entities import signature
from transfer_pos import SOURCES, inputs, keys


def records(path, split):
    check(digest(path) == NER_PINS[split], "wrong IAHLT file")
    with path.open(encoding="utf-8") as lines:
        for index, line in enumerate(lines, 1):
            row = json.loads(line)
            yield index, row["doc_id"], row["text"]


def candidates(files):
    blocked_docs = {doc for part in ("train", "val") for _, doc, _ in records(files[part], part)}
    for index, doc, text in records(files["test"], "test"):
        if doc in blocked_docs:
            continue
        encoded = text.encode("utf-8")
        for segment, (words, spans) in enumerate(sentences(text), 1):
            if not 8 <= len(words) <= 64:
                continue
            left, right = spans[0][0], spans[-1][1]
            passage = encoded[left:right].decode("utf-8")
            check([p for p, _ in sentences(passage)] == [words], "unstable source offsets")
            source, ref = IAHLT + "test.jsonl", f"test:{index}"
            uid = hashlib.sha256(f"{source}#{ref}:{segment} {passage}".encode()).hexdigest()
            yield words, dict(id=uid, ref=ref, doc_id=doc, segment=segment,
                              text=passage, source=source, genre="modern-iahlt")


def training_words(files, pos):
    for part in ("train", "val"):
        for _, _, text in records(files[part], part):
            for words, _ in sentences(text):
                yield words
    with pos.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)[2]
    specs = [read(MANIFEST)["padt"], read(SOURCES)["ar_pud"]]
    for spec in specs:
        rows, _ = inputs(spec, Path("data"))
        for row in rows:
            yield row.forms


def main():
    files = {"train": Path("train.ner"), "val": Path("val.ner"), "test": Path("test.ner")}
    pos = Path("ar.soft.jsonl")
    check(digest(pos) == read(V3.parent / "distilled/distillation.json")["ar"]["input"],
          "wrong Arabic POS source")
    pool = [(set(keys(words)), signature(words), row) for words, row in candidates(files)]
    wanted = {key for fingerprints, _, _ in pool for key in fingerprints}
    signatures = {sig for _, sig, _ in pool}
    blocked, seen = set(), set()
    for words in training_words(files, pos):
        sig = signature(words)
        if sig in signatures:
            seen.add(sig)
        blocked.update(key for key in keys(words) if key in wanted)
    retained = [row for row in pool if row[1] not in seen and row[0].isdisjoint(blocked)]
    docs, selected = set(), []
    for fingerprints, sig, row in sorted(retained, key=lambda x: x[2]["id"]):
        doc = row["doc_id"]
        if doc in docs or sig in seen or not fingerprints.isdisjoint(blocked):
            continue
        docs.add(doc)
        seen.add(sig)
        blocked.update(fingerprints)
        selected.append(row)
        if len(selected) == 48:
            break
    check(len(selected) == 48, "review quota not met")
    result = dict(use="evaluation_only", status="needs_review", language="ar", licenses=["CC BY 4.0"],
                  sources=[dict(url=IAHLT + "test.jsonl", sha256=NER_PINS["test"],
                                license="CC BY 4.0", credit="Israeli Association of Human Language Technologies")],
                  exclusions=dict(iahlt_train=NER_PINS["train"], iahlt_val=NER_PINS["val"],
                                  pos=digest(pos), padt=digest(Path("data/ar_padt-ud-test.conllu")),
                                  pud=digest(Path("data/ar_pud-ud-test.conllu"))),
                  candidates=len(pool), retained=len(retained), panels={"modern-iahlt": selected})
    Path("modern-iahlt.review.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(len(pool), len(retained), len(selected), flush=True)


if __name__ == "__main__":
    main()
