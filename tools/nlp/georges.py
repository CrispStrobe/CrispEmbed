"""Fit source-specific sense prototypes from Georges 1843 citations."""

import argparse
from bisect import bisect_left
from collections import defaultdict, Counter
import json
from pathlib import Path
import re
import sys

import numpy as np

from latin_wsd import encode, normalize, target, serve

MODEL = "georges-1843-v1"
MIN_GAP = 0.035
SOURCE = "georges-1843"
PLACEHOLDER = re.compile(
    r"\b(?:alci|alqd|alqm|alqo|alcjs|alicui|aliquem|aliquid|alqs)\b", re.I
)


def verb_class(grammar):
    ending = normalize(grammar.split(",")[-1])
    return {"are": 1, "ire": 4, "ere": 2 if "ēre" in grammar else 3}.get(ending)


def clean(ctx):
    # Surrounding punctuation has no consistent meaning in elliptical citations.
    return tuple(
        " ".join(
            re.findall(r"[^\W\d_]+", s.lower().replace("æ", "ae").replace("œ", "oe"))
        )
        for s in ctx
    )


def context(entry, citation, mode, inflections=()):
    """Expand elliptical dictionary objects only for verbs with known inflection."""
    lemma = normalize(entry["lemma"])
    text = " ".join(PLACEHOLDER.sub("", citation).split())
    if not text or not lemma or len(text) > 240:
        return None
    forms = {lemma, *inflections}
    finite = None
    if entry["pos"] == "VERB" and lemma.endswith("o"):
        cls = verb_class(entry.get("grammar", ""))
        if cls:
            stem = lemma[:-1]
            if cls == 4:
                stem = stem.removesuffix("i")
            if cls == 2:
                stem = stem.removesuffix("e")
            vowel = {1: "a", 2: "e", 3: "i", 4: "i"}[cls]
            finite = stem + vowel + "t"
            forms.update(
                stem + vowel + suffix
                for suffix in (
                    "t",
                    "nt",
                    "s",
                    "mus",
                    "tis",
                    "re",
                    "tur",
                    "ntur",
                    "ndis",
                    "ndum",
                    "ndi",
                    "ns",
                )
            )
            if cls == 3:
                forms.update([stem + "ere", stem + "unt", stem + "endis"])
            if cls == 4:
                forms.add(stem + "iunt")
            for principal in entry.get("grammar", "").split(",")[:2]:
                part = normalize(principal)
                if part in ("aui", "iui", "atum", "itum"):
                    part = stem + part
                if part.endswith("i") and len(part) > 2:
                    forms.update((part, part + "t"))
    hits = [m for m in re.finditer(r"[^\W\d_]+", text) if normalize(m[0]) in forms]
    if len(hits) == 1:
        m = hits[0]
        if not normalize(text[: m.start()] + text[m.end() :]):
            return None
        return text[: m.start()], m[0], text[m.end() :]
    if not hits and finite and mode == "fragment" and len(text.split()) <= 5:
        return "", finite, text
    return None


def morphology(path):
    forms = defaultdict(set)
    paradigms = defaultdict(lambda: defaultdict(set))
    if path:
        with path.open(encoding="utf8") as f:
            for line in f:
                lemma, pos, word, *citation = json.loads(line)
                if citation:
                    paradigms[normalize(lemma), pos][normalize(citation[0])].add(
                        normalize(word)
                    )
                    continue
                forms[normalize(lemma), pos].add(normalize(word))
    return forms, paradigms


def agreement_map(groups):
    # Multiple readings can collapse to one spelling after quantity folding.
    by_form = defaultdict(set)
    for agreement, words in groups.items():
        for word in words:
            by_form[word].add(agreement)
    return {
        word: next(iter(tags))
        for word, tags in sorted(by_form.items())
        if len(tags) == 1
    }


def records(path, include_ocr=False, forms_path=None):
    forms, paradigms = morphology(forms_path)
    seen = defaultdict(dict)
    with path.open(encoding="utf8") as source:
        for line in source:
            entry = json.loads(line)
            if entry["pos"] in ("PROPN", "X"):
                continue
            page = entry["source"].split("/")[-1]
            if not page.isdigit():
                raise ValueError("Missing page identifier")
            paradigm = paradigms[normalize(entry["lemma"]), entry["pos"]]
            ending = normalize(entry.get("grammar", "").split(",")[-1])
            matches = [c for c in paradigm if len(ending) >= 3 and c.endswith(ending)]
            infinitive = matches[0] if len(matches) == 1 else ""
            for s in entry["senses"]:
                reviewed = s.get("reviewed") is True
                if not reviewed and not include_ocr:
                    continue
                modes = s.get("citation_modes", ["explicit"] * len(s["citations"]))
                for citation, mode in zip(s["citations"], modes, strict=True):
                    ctx = context(
                        entry,
                        citation,
                        mode,
                        forms[normalize(entry["lemma"]), entry["pos"]],
                    )
                    if not ctx:
                        continue
                    key = (
                        normalize(entry["lemma"]),
                        entry["pos"],
                        normalize(" ".join(clean(ctx))),
                    )
                    seen[key][s["id"]] = dict(
                        id=s["id"],
                        lemma=key[0],
                        pos=key[1],
                        definition=s["definition"],
                        reviewed=reviewed,
                        url="https://www.e-rara.ch/zut/content/pageview/" + page,
                        ctx=clean(ctx),
                        group=key[2],
                        infinitive=infinitive,
                    )
    rows = [next(iter(v.values())) for v in seen.values() if len(v) == 1]
    if rows and forms["", "INF"]:
        rows[0]["infinitives"] = sorted(forms["", "INF"])
    if rows and paradigms["", "PERSONAL_ACC"]:
        # A pronoun homograph alone cannot establish an infinitive complement.
        pronouns = {
            w for (_, pos), words in forms.items() if pos == "PRON" for w in words
        }
        if "infinitives" in rows[0]:
            rows[0]["infinitives"] = sorted(forms["", "INF"] - pronouns)
        rows[0]["personal_nouns"] = (
            Path(__file__)
            .with_name("latin_personal_acc.txt")
            .read_text(encoding="utf8")
            .splitlines()
        )
        rows[0]["intervening"] = sorted(
            {
                w
                for (_, pos), words in forms.items()
                if pos in {"ADV", "CONJ"}
                for w in words
            }
        )
        rows[0]["personal_acc"] = agreement_map(paradigms["", "PERSONAL_ACC"])
        rows[0]["prepositions"] = sorted(
            {w for (_, pos), words in forms.items() if pos == "PREP" for w in words}
        )
        rows[0]["finite_active"] = {
            lemma: agreement_map(groups)
            for (lemma, tag), groups in paradigms.items()
            if tag == "ACTIVE_FIN"
        }
    for key, ids in inventory(rows).items():
        if paradigms[key]:
            rows[ids[0]]["forms"] = {
                c: sorted(words) for c, words in paradigms[key].items()
            }
    return rows


def train(path, root, out, include_ocr=False, forms_path=None):
    rows = records(path, include_ocr, forms_path)
    if not rows:
        raise ValueError("No supported citation contexts")
    vectors = encode(root, [r["ctx"] for r in rows])
    np.savez_compressed(
        out, rows=json.dumps(rows, ensure_ascii=False), vectors=vectors, model=MODEL
    )
    print(
        json.dumps(
            dict(
                contexts=len(rows),
                senses=len({r["id"] for r in rows}),
                lemmas=len({r["lemma"] for r in rows}),
            )
        )
    )


def load(path):
    with np.load(path, allow_pickle=False) as index:
        if str(index["model"]) != MODEL:
            raise ValueError("Unexpected index version")
        rows = json.loads(str(index["rows"]))
        vectors = index["vectors"]
    if vectors.shape != (len(rows), 768) or not np.isfinite(vectors).all():
        raise ValueError("Invalid citation matrix")
    return rows, vectors


def rank(rows, vectors, ids, query, *, citation_mean=False):
    # Mean cosine per sense. Retain the nearest example as a consistency check.
    scores = defaultdict(list)
    first = {}
    for i, sim in zip(ids, vectors[ids] @ query):
        key = rows[i]["id"]
        first[key] = rows[i]
        scores[key].append(float(sim))
    means = {k: float(np.mean(x)) for k, x in scores.items()}
    ordered = sorted(scores, key=means.get, reverse=True)
    if len(ordered) < 2:
        return None
    top, second = ordered[:2]
    gap = means[top] - means[second]
    supported = [k for k in ordered if len(scores[k]) >= 2]
    # A one-example mean can block every sense even when the two closest
    # citations agree. Only reconsider these otherwise automatic abstentions.
    agrees = True
    if not citation_mean and len(scores[top]) == 1 and len(supported) >= 2:
        pairs = {k: sorted(scores[k], reverse=True)[:2] for k in supported}
        best, rival = sorted(supported, key=lambda k: sum(pairs[k]), reverse=True)[:2]
        agrees = best == supported[0]
        # The weaker of the two witnesses must clear the competing pair's
        # average. A single unusually close quotation cannot supply the gap.
        gap = max(0.0, pairs[best][1] - sum(pairs[rival]) / 2)
        ordered.remove(best)
        ordered.insert(0, best)
        top = best
    # Keep every rival, even a singleton, as a veto.
    consistent = (
        agrees
        and len(scores[top]) >= 2
        and sorted(scores[top])[-2] > max(max(scores[k]) for k in ordered[1:])
    )
    return [first[k] for k in ordered], gap, consistent


def inventory(rows):
    by_key = defaultdict(list)
    for i, r in enumerate(rows):
        by_key[r["lemma"], r["pos"]].append(i)
    return by_key


def compatible_ids(rows, ids, word):
    """Filter only fully identified article groups with an attested paradigm."""
    if not ids:
        return ids
    forms = rows[ids[0]].get("forms")
    if not forms or any(not rows[i].get("infinitive") for i in ids):
        return ids
    candidates = {c for c, words in forms.items() if normalize(word) in words}
    if not candidates:
        return ids
    return [i for i in ids if rows[i]["infinitive"] in candidates]


def nearby_objects(ctx, metadata, finite):
    """Return possible personal accusatives, without crossing punctuation."""
    left, word, right = ctx
    agreement = finite.get(normalize(word))
    if not agreement:
        return set()
    before = left.split()
    after = right.split()
    neighbors = set()
    if before and (
        len(before) < 2 or normalize(before[-2]) not in metadata["prepositions"]
    ):
        neighbors.add(before[-1].lstrip('«“("['))
    if after:
        # Allow one intervening adverb or conjunction without punctuation.
        neighbors.add(after[0].rstrip('.,;:!?»”)" ]'))
        if (
            len(after) > 1
            and after[0].isalpha()
            and normalize(after[0]) in metadata["intervening"]
        ):
            neighbors.add(after[1].rstrip('.,;:!?»”)" ]'))
    personal = metadata["personal_acc"]
    nouns = metadata["personal_nouns"]
    found = set()
    for w in neighbors:
        if not w.isalpha():
            continue
        key = normalize(w)
        if key in personal:
            if personal[key] != agreement:
                found.add(key)
        else:
            at = bisect_left(nouns, key)
            if at < len(nouns) and nouns[at] == key:
                found.add(key)
    return found


def pronoun_conflict(rows, ids, winner, ctx):
    metadata = rows[0]
    if (
        winner["pos"] != "VERB"
        or "personal_acc" not in metadata
        or not winner.get("reviewed")
    ):
        return False
    finite = metadata["finite_active"].get(winner["lemma"])
    if not finite:
        return False
    query = nearby_objects(ctx, metadata, finite)
    if not query:
        return False
    support = defaultdict(set)
    examples = []
    for i in ids:
        r = rows[i]
        if not r["reviewed"]:
            continue
        support[r["id"]].update(nearby_objects(r["ctx"], metadata, finite))
        if r["id"] == winner["id"]:
            examples.append(r["ctx"])
    if len(examples) < 3:
        return False
    own = support.pop(winner["id"])
    if not own:
        # Generalizing from a pronoun to an unseen personal noun requires
        # evidence from several senses. Titles alone need not imply that
        # every reference to a person belongs to the same construction.
        varied = [words for words in support.values() if len(words) >= 2]
        return any(words & query for words in varied) or (
            bool(varied)
            and sum(bool(words) for words in support.values()) >= 2
            and bool(query - metadata["personal_acc"].keys())
        )
    # A pronoun shared by several senses is weak evidence on its own.
    # Unattested person/number is no stronger than a shared form when
    # several rival senses also take personal pronouns.
    pronouns = metadata["personal_acc"].keys()
    evidence = query
    if query & pronouns and own & pronouns and not query & own:
        evidence = query | pronouns
    if sum(bool(evidence & rivals) for rivals in support.values()) < 2:
        return False
    # Fixed-form expressions have independent evidence in the verb itself.
    if all(normalize(c[1]) == normalize(ctx[1]) for c in examples):
        return False

    def other_words(c):
        left = re.split(r"[.!?;:,]", c[0])[-1]
        right = re.split(r"[.!?;:,]", c[2], maxsplit=1)[0]
        words = {normalize(w) for w in (left + " " + right).split()}
        return (
            words
            - metadata["personal_acc"].keys()
            - set(metadata["intervening"])
            - {""}
        )

    anchors = other_words(ctx)
    return not any(anchors & other_words(c) for c in examples)


def supported_frame(rows, ids, winner, ctx, *, original=None):
    """Reject conflicts with the grammatical evidence of the competing senses."""
    if pronoun_conflict(rows, ids, winner, original or ctx):
        return False
    if winner["pos"] != "VERB" or "infinitives" not in rows[0]:
        return True
    examples = [rows[i]["ctx"] for i in ids if rows[i]["id"] == winner["id"]]
    if len(examples) < 3:
        return True
    forms = set(rows[0]["infinitives"])

    def has_infinitive(c):
        return any(normalize(w) in forms for w in (c[0] + " " + c[2]).split())

    return not all(map(has_infinitive, examples)) or has_infinitive(ctx)


def evaluate(rows, vectors, constrain=False):
    counts = Counter()
    for ids in inventory(rows).values():
        for i in ids:
            # Leave every equivalent citation out, including other sense labels.
            pool = compatible_ids(rows, ids, rows[i]["ctx"][1]) if constrain else ids
            train = [j for j in pool if rows[j]["group"] != rows[i]["group"]]
            if not any(rows[j]["id"] == rows[i]["id"] for j in train):
                continue
            ranked = rank(rows, vectors, train, vectors[i])
            if not ranked:
                continue
            ordered, gap, consistent = ranked
            correct = ordered[0]["id"] == rows[i]["id"]
            counts["tested"] += 1
            counts["correct"] += correct
            counts["majority_correct"] += (
                Counter(rows[j]["id"] for j in train).most_common(1)[0][0]
                == rows[i]["id"]
            )
            if (
                consistent
                and gap >= MIN_GAP
                and (
                    not constrain
                    or supported_frame(rows, train, ordered[0], rows[i]["ctx"])
                )
            ):
                counts["suggested"] += 1
                counts["suggested_correct"] += correct
    return counts


def model_examples(rows, vectors, ids, query, winner):
    """Two distinct reviewed model inputs, never the reader's raw query."""
    if winner.get("reviewed") is not True:
        return []
    examples = []
    seen = set()
    for i, score in sorted(zip(ids, vectors[ids] @ query), key=lambda x: -x[1]):
        row = rows[i]
        if row["id"] != winner["id"] or row.get("reviewed") is not True:
            continue
        ctx = row.get("ctx")
        if not isinstance(ctx, (list, tuple)) or len(ctx) != 3 or not ctx[1]:
            continue
        text = " ".join(part for part in ctx if part)
        key = normalize(text)
        if not key or key in seen or len(text) > 320 or not np.isfinite(score):
            continue
        seen.add(key)
        examples.append(
            dict(id=winner["id"], text=text, cosine=float(np.clip(score, -1, 1)))
        )
        if len(examples) == 2:
            return examples
    return []


def load_predictor(root, index, *, diagnostics=False, citation_mean=False):
    rows, vectors = load(index)
    by_key = inventory(rows)

    def predict(request):
        text, tokens = request["text"], request["tokens"]
        if len(tokens) > 256 or len(text) > 16384:
            raise ValueError("Sentence too long")
        jobs = []
        for t in tokens:
            lemma = normalize(t["lemma"])
            pos = t.get("pos", "").upper()
            if not t["lemma"].isalpha() or not lemma:
                continue
            keys = [
                key for key in by_key if key[0] == lemma and (not pos or pos == key[1])
            ]
            if len(keys) != 1:
                continue
            ctx = clean(target(text, t))
            if normalize(ctx[0] + ctx[2]):
                ids = compatible_ids(rows, by_key[keys[0]], ctx[1])
                if len({rows[i]["id"] for i in ids}) >= 2:
                    jobs.append((t, ids, ctx))
        results = []
        rankings = []
        if jobs:
            for (t, ids, ctx), query in zip(jobs, encode(root, [j[2] for j in jobs])):
                ranked = rank(rows, vectors, ids, query, citation_mean=citation_mean)
                if not ranked:
                    continue
                ordered, gap, consistent = ranked
                best = ordered[0]
                confident = gap >= MIN_GAP and consistent
                if not diagnostics and not confident:
                    continue
                frame_ok = supported_frame(
                    rows, ids, best, ctx, original=target(text, t)
                )
                if diagnostics:
                    rankings.append(
                        dict(
                            start=t["start"],
                            end=t["end"],
                            ids=[r["id"] for r in ordered],
                            nearest=rows[ids[int(np.argmax(vectors[ids] @ query))]][
                                "id"
                            ],
                            gap=gap,
                            sufficient_gap=gap >= MIN_GAP,
                            consistent=bool(consistent),
                            supported_frame=frame_ok,
                        )
                    )
                if not confident or not frame_ok:
                    continue
                results.append(
                    {
                        **{k: t[k] for k in ("start", "end", "text", "lemma")},
                        **{k: best[k] for k in ("id", "definition", "url", "reviewed")},
                        "gap": gap,
                        "model_examples": model_examples(
                            rows, vectors, ids, query, best
                        ),
                        "alternatives": [
                            {k: r[k] for k in ("id", "definition", "reviewed")}
                            for r in ordered[1:4]
                        ],
                    }
                )
        response = dict(model=MODEL, source=SOURCE, results=results)
        if diagnostics:
            response["rankings"] = rankings
        return response

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "evaluate", "predict", "serve"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--entries", type=Path)
    parser.add_argument("--forms", type=Path)
    parser.add_argument("--include-ocr", action="store_true")
    parser.add_argument("--origin", default="https://crispstrobe.github.io")
    args = parser.parse_args()
    index = args.root / ("georges-ocr.npz" if args.include_ocr else "georges.npz")
    if args.action == "prepare":
        if not args.entries:
            parser.error("provide --entries")
        train(args.entries, args.root, index, args.include_ocr, args.forms)
    elif args.action == "evaluate":
        print(json.dumps(evaluate(*load(index), constrain=True)))
    elif args.action == "serve":
        serve(None, args.origin, load_predictor(args.root, index))
    else:
        print(
            json.dumps(
                load_predictor(args.root, index)(json.load(sys.stdin)),
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
