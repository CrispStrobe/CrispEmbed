"""Prepare the screened Wiki audit and project pinned Knesset entity spans."""

from collections import Counter
import hashlib
from pathlib import Path

from eval_spans import dataset
from hebrew_clitic_prior import prepare
from hebrew_expanded_source import write_partition
from hebrew_government_rerank import DOCS, save
from hebrew_historical_source import bare, exclusions, fingerprints
from hebrew_historical_transfer import original
from hebrew_neural_rerank import replay_exclusions
from hebrew_sequence_rerank import SEAL as WEB_SEAL
from prepare_ud import IGNORE, MANIFEST, TRAIN_LICENSES, blocks, read_pinned, surface
from report_refinement import check, digest, read

AUDIT = Path("he.entity-wiki-test.jsonl")
SEAL = Path("he.entity-wiki-seal.json")
SAMPLE = 16


def seal():
    pin = read(DOCS / "wiki-entity-source.json")
    check(pin["usage"] == "evaluation-only", "wrong evaluation source")
    source = dataset(
        read_pinned(Path("."), {pin["file"]: "git-blob:" + pin["git_blob"]})[".conllu"]
    )[0]
    web = read(WEB_SEAL)
    check(web == read(DOCS / "web-seal.json"), "unexpected government audit")
    blocked = {k for forms in exclusions() for k in fingerprints(forms)}
    for _, _, keys in original():
        blocked.update(keys)
    for forms in replay_exclusions():
        blocked.update(fingerprints(forms))
    for name, sha in web["projections"].items():
        for row in prepare(Path(name), {"sha256": sha}):
            blocked.update(fingerprints(row[1]))

    other_docs, other_inputs = set(), {}
    for filename in ("wiki-source.json", "wiki-name-source.json"):
        other = read(DOCS / filename)
        path = Path(other["file"])
        check(digest(path) == other["sha256"], "earlier Wiki source changed")
        other_inputs[path.name] = other["sha256"]
        for sentence in dataset(path.read_text(encoding="utf-8"))[0]:
            other_docs.add(sentence.work)
            blocked.update(fingerprints(sentence.forms))

    candidates = {r.work for r in source if r.work is not None} - other_docs
    selected = sorted(
        candidates,
        key=lambda work: hashlib.sha256(
            f"entity-audit/301234/{work}".encode()
        ).digest(),
    )[:SAMPLE]
    check(len(selected) == SAMPLE, "too few Wiki articles")
    accepted, kept, seen = set(selected), [], set()
    for i, sentence in enumerate(source):
        if sentence.work not in accepted:
            continue
        words = [bare(word) for word in sentence.forms]
        if len(words) > 512 or any(word.split() != [word] for word in words):
            continue
        keys = tuple(fingerprints(words))
        if keys and keys[0] not in seen and blocked.isdisjoint(keys):
            seen.add(keys[0])
            kept.append(
                (
                    sentence.work,
                    [
                        str(i),
                        words,
                        words,
                        sentence.tags,
                        sentence.tags,
                        [None] * len(words),
                    ],
                )
            )
    rows = [r for _, r in kept]
    used = {work for work, _ in kept}
    check(len(rows) >= 240 and len(used) >= 12, "too few screened Wiki passages")
    receipt = dict(
        source=pin,
        source_sha256=digest(Path(pin["file"])),
        earlier_wiki=other_inputs,
        government_projections=web["projections"],
        sample_articles=selected,
        documents=len(used),
        sentences=len(rows),
        words=sum(len(r[1]) for r in rows),
        tags=sum(t is not None for r in rows for t in r[4]),
        sha256=write_partition(AUDIT, rows),
    )
    save(SEAL, receipt)
    print("sealed entity Wiki audit", receipt, flush=True)


def knesset_entities(rows, split, id_prefix=""):
    spec = read(MANIFEST)["iahlt-knesset"]
    check(spec["license"] in TRAIN_LICENSES, "Knesset entity license is not permissive")
    pins = spec["splits"][split]
    source = read_pinned(Path("data"), pins)
    syntax, annotations = [list(blocks(source[s])) for s in (".conllu", ".biose")]
    check(len(syntax) == len(annotations), "unpaired CoNLL-U and BIOSE sentences")
    projected, counts, tags = [], Counter(), Counter()
    for row in rows:
        index = int(row[0].removeprefix(id_prefix))
        sent = annotations[index]
        check(all(len(x) == 2 for x in sent), "invalid BIOSE row")
        words, labels = surface(syntax[index], sent, counts)
        check(list(map(bare, words)) == row[1], "projected entity words changed")
        entities = [c[2] for c in labels]
        projected.append(entities)
        tags.update(entities)
    check(
        sum(n for tag, n in tags.items() if tag > 0) >= 30,
        "too few aligned name targets",
    )
    return projected, dict(
        source=pins,
        license=spec["license"],
        revision=spec["revision"],
        aligned=counts["ner_aligned"],
        unaligned=counts["ner_unaligned"],
        unknown=tags[IGNORE],
        type_counts={k: tags[i] for i, k in enumerate(("O", "PER", "LOC", "ORG"))},
    )
