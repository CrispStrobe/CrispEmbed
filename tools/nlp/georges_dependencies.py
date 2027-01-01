"""Paired Latin BERT experiment using annotated UD verb subtrees."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from georges import clean, compatible_ids, inventory, load
from georges_eval import compare
from georges_passages import excluded_contexts
from latin_wsd import encode, normalize

FILES = {
    "perseus": "e0e53fdcc8040a2a6d3b6e7b5dfa69fa35d355ce11cae0682b61e6848745d386",
    "proiel": "bd3d538cf242e8940f09247fd55dc8f9417706f88c6685edd3c0873ebcea05bc",
    "ittb": "8c8d63ab7789537a4b38a2d06d3ad534ca227aa478afecf3049b286d93362149",
    "llct": "81d9f57de66d83303ad4df54a60cd445ac089b50070d369831a632b4cf948e64",
}


def contexts(tokens, target):
    """Keep the original word order, even for discontinuous subtrees."""
    subtree = {target}
    while True:
        new = {i for i, t in tokens.items() if t[6] in subtree} - subtree
        if not new:
            break
        subtree.update(new)
    words = [i for i, t in tokens.items() if t[3] != "PUNCT"]
    inside = [i for i in words if i in subtree]
    if len(inside) < 3 or len(inside) == len(words):
        return None
    j = words.index(target)
    start = min(max(0, j - len(inside) // 2), len(words) - len(inside))

    def split(ids):
        at = ids.index(target)
        forms = [tokens[i][1] for i in ids]
        return " ".join(forms[:at]), forms[at], " ".join(forms[at + 1 :])

    return split(words), split(words[start : start + len(inside)]), split(inside)


def sample(directory, rows):
    keys = inventory(rows)
    excluded = excluded_contexts() | {r["group"] for r in rows}
    for line in (
        Path(__file__).with_name("georges_objects.tsv").read_text().splitlines()
    ):
        excluded.add(normalize(clean((line.split("\t")[-1],))[0]))
    counts = Counter()
    for name, digest in FILES.items():
        raw = (directory / f"la_{name}-ud-test.conllu").read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unexpected {name} treebank")
        for block in raw.decode().strip().split("\n\n"):
            if "Jerome's Vulgate" in block:
                continue
            lines = block.splitlines()
            ref = next(
                line.removeprefix("# sent_id = ")
                for line in lines
                if line.startswith("# sent_id = ")
            )
            tokens = {
                r[0]: r for r in (line.split("\t") for line in lines) if r[0].isdigit()
            }
            for i, t in tokens.items():
                lemma = normalize(t[2])
                key = name, lemma
                if t[3] != "VERB" or (lemma, "VERB") not in keys or counts[key] >= 5:
                    continue
                views = contexts(tokens, i)
                if not views:
                    continue
                groups = {normalize(" ".join(clean(c))) for c in views}
                if excluded & groups:
                    continue
                excluded.update(groups)
                counts[key] += 1
                yield f"{name}:{ref}:{i}", lemma, views
                break


def annotated(directory, rows, labels):
    keys = inventory(rows)
    for (ref, lemma, views), line in zip(sample(directory, rows), labels, strict=True):
        name, key, word, label = line.split("\t")
        if (ref, lemma, views[0][1]) != (name, key, word):
            raise ValueError(f"Sample changed at {ref}")
        ids = keys[lemma, "VERB"]
        if label == "ambiguous":
            continue
        choices = {rows[i]["id"] for i in ids if rows[i]["id"].endswith(".tl" + label)}
        if len(choices) != 1:
            raise ValueError(f"Invalid sense for {ref}")
        yield ref, lemma, views, choices.pop(), ids


def held_out(data, previous):
    """Drop prior PROIEL references after sampling, without backfilling."""
    seen = {line.split("\t")[0] for line in previous}
    return [
        case
        for case in data
        if not (case[0].startswith("proiel:") and case[0].split(":")[1] in seen)
    ]


def most_cited(rows, ids, word):
    """No sentence information. Break ties in index order."""
    pool = compatible_ids(rows, ids, word)
    counts = Counter(rows[i]["id"] for i in pool)
    return max(counts, key=counts.get, default=None)


def evaluate(root, directory):
    rows, vectors = load(root / "georges.npz")
    labels = Path(__file__).with_suffix(".tsv").read_text().splitlines()
    data = list(annotated(directory, rows, labels))
    prior = Path(__file__).with_name("georges_proiel.tsv").read_text().splitlines()
    unambiguous = len(data)
    data = held_out(data, prior)
    queries = encode(root, [clean(ctx) for _, _, views, _, _ in data for ctx in views])
    report = {
        "most_cited_correct": sum(
            most_cited(rows, ids, views[0][1]) == expected
            for _, _, views, expected, ids in data
        ),
        "excluded_ambiguous": len(labels) - unambiguous,
        "excluded_previous": unambiguous - len(data),
    }
    outcomes = []
    for j, key in enumerate(("sentence", "window", "subtree")):
        tally = Counter()
        current = {}
        for (ref, lemma, views, expected, ids), query in zip(
            data, queries[j::3], strict=True
        ):
            ctx = views[j]
            result = compare(
                rows, vectors, [(lemma, ctx[1], ctx, expected, ids)], [query]
            )["forms"]["total"]
            tally.update(result)
            current[ref] = result
        report[key] = dict(tally)
        report[key]["wrong_refs"] = [
            ref for ref, result in current.items() if result["wrong_suggestions"]
        ]
        report[key]["by_source"] = {}
        for source in FILES:
            counts = Counter()
            for ref, result in current.items():
                if ref.startswith(source + ":"):
                    counts.update(result)
            report[key]["by_source"][source] = counts
        outcomes.append(current)
    for baseline, name in enumerate(("sentence", "window")):
        a, b = outcomes[baseline], outcomes[2]
        report["subtree_vs_" + name] = {
            "first_gains": sum(
                int(b[k]["first_correct"] and not a[k]["first_correct"]) for k in b
            ),
            "first_losses": sum(
                int(a[k]["first_correct"] and not b[k]["first_correct"]) for k in b
            ),
            "suggestion_gains": sum(
                int(b[k]["correct"] and not a[k]["correct"]) for k in b
            ),
            "suggestion_losses": sum(
                int(a[k]["correct"] and not b[k]["correct"]) for k in b
            ),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.root, args.directory), indent=2))
