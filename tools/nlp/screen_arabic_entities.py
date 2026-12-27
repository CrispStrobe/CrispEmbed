"""Cross-check Arabic entity calibration after excluding shared text and documents."""

from collections import Counter
import json
from pathlib import Path

import numpy as np

from arabic_entity_margin import examples
from calibrate_arabic_entities import decisions, metrics, paired, predict
from hq_arabic import NER_PINS, normalized, sentences
from report_refinement import check, digest, read
from transfer_pos import keys


def signature(words):
    return "".join(c for w in words for c in normalized(w) if c.isalnum())


def main():
    report = read(Path("calibration.json"))
    name = report["selected"]
    _, ids, gold, x, best, margins = decisions("test")
    old = predict("unchanged", [0.0], x, best, margins)
    new = predict(name, report["candidates"][name]["thresholds"], x, best, margins)
    _, test_rows = examples("test")
    documents = set()
    seen = set()
    phrases = {key for _, words, _ in test_rows for kind, key in keys(words) if kind == "phrase"}
    shared = set()

    def retain(words):
        seen.add(signature(words))
        for kind, key in keys(words):
            if kind == "phrase" and key in phrases:
                shared.add(key)

    for part, file in (("train", "ar.ner"), ("val", "val.ner")):
        path = Path(file)
        check(digest(path) == NER_PINS[part], "unexpected IAHLT inputs")
        with path.open() as stream:
            for line in stream:
                doc = json.loads(line)
                documents.add(doc["doc_id"])
                for words, _ in sentences(doc["text"]):
                    retain(words)
    source = Path("ar.soft.jsonl")
    check(digest(source) == read(Path("alignment.json"))["pos"], "wrong POS input")
    with source.open() as stream:
        for line in stream:
            split, domain, words, *_ = json.loads(line)
            if split == "train" and domain != "iahlt-ar":
                retain(words)
    counts = Counter()
    flags = []
    for doc, words, _ in test_rows:
        exact = signature(words) in seen
        phrase = any(k in shared for kind, k in keys(words) if kind == "phrase")
        shared_doc = doc in documents
        counts.update(exact=int(exact), phrase=int(phrase), shared_doc=int(shared_doc))
        flags.extend([(not exact and not phrase, not exact and not phrase and not shared_doc)] * len(words))
    check(len(flags) == len(gold), "test size changed")
    result = dict(excluded_sentences=counts, rows=len(test_rows), pins=NER_PINS)
    for field, keep in zip(("text", "text_and_document"), np.asarray(flags).T, strict=True):
        if not keep.any():
            result[field] = None
            continue
        _, groups = np.unique(ids[keep], return_inverse=True)
        result[field] = dict(tokens=int(keep.sum()), documents=int(groups.max() + 1),
                             original=metrics(gold[keep], old[keep]), calibrated=metrics(gold[keep], new[keep]),
                             paired=paired(groups, gold[keep], old[keep], new[keep]))
        print(field, result[field]["tokens"], result[field]["calibrated"]["f1"], flush=True)
    Path("screened.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
