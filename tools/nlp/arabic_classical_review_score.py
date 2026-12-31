"""Validate blind Cheikho POS reviews and optionally score native GGUF models."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

from augment_ar import plain
from eval_spans import UD_POS, invoke, parse_spans, ratio, total
from eval_v3 import predict


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def require(condition, message):
    if not condition:
        raise ValueError(message)


def string(value):
    return isinstance(value, str) and bool(value.strip())


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_span(encoded, start, end, form, previous_end, context):
    require(
        previous_end <= start < end <= len(encoded)
        and encoded[start:end] == form.encode("utf-8"),
        f"{context}: expected ordered UTF-8 byte span matching form",
    )


def read_packet(path):
    raw = path.read_bytes()
    packet = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
    require(
        isinstance(packet, dict)
        and type(packet.get("schema")) is int
        and packet["schema"] == 1
        and packet.get("language") == "ar"
        and packet.get("status") == "needs_review"
        and isinstance(packet.get("source"), dict)
        and isinstance(packet.get("passages"), list),
        f"{path}: invalid packet schema",
    )
    passages = {}
    for passage in packet["passages"]:
        require(
            isinstance(passage, dict)
            and all(string(passage.get(key)) for key in ("id", "section", "text"))
            and type(passage.get("line")) is int
            and type(passage.get("pilot")) is bool
            and isinstance(passage.get("tokens"), list),
            f"{path}: invalid passage",
        )
        uid = passage["id"]
        require(uid not in passages, f"{path}: duplicate passage {uid!r}")
        encoded = passage["text"].encode("utf-8")
        previous_end = 0
        for index, token in enumerate(passage["tokens"]):
            context = f"{path}: passage {uid!r}, token {index}"
            require(
                isinstance(token, dict)
                and type(token.get("start")) is int
                and type(token.get("end")) is int
                and type(token.get("target")) is bool
                and string(token.get("form"))
                and type(token.get("unseen", False)) is bool,
                f"{context}: invalid token schema",
            )
            start, end = token["start"], token["end"]
            validate_span(encoded, start, end, token["form"], previous_end, context)
            previous_end = end
        passages[uid] = passage
    return passages, hashlib.sha256(raw).hexdigest()


def read_review(path, passages, packet_sha256):
    review = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    require(
        isinstance(review, dict)
        and type(review.get("schema")) is int
        and review["schema"] == 1
        and string(review.get("reviewer"))
        and review.get("review_kind") in ("pilot", "human")
        and isinstance(review.get("labels"), dict),
        f"{path}: invalid review schema",
    )
    require(review.get("packet_sha256") == packet_sha256, f"{path}: packet digest mismatch")
    labels = {}
    for uid, rows in review["labels"].items():
        require(uid in passages, f"{path}: unknown passage {uid!r}")
        require(review["review_kind"] != "pilot" or passages[uid]["pilot"],
                f"{path}: passage {uid!r} is reserved for human annotation")
        require(isinstance(rows, dict), f"{path}: invalid labels for passage {uid!r}")
        targets = {
            str(index): index for index, token in enumerate(passages[uid]["tokens"])
            if token["target"]
        }
        for index, tag in rows.items():
            context = f"{path}: passage {uid!r}, token {index!r}"
            require(index in targets, f"{context}: expected canonical index of a target")
            require(isinstance(tag, str) and tag in UD_POS, f"{context}: invalid UD UPOS")
        labels[uid] = {targets[index]: tag for index, tag in rows.items()}
    return review["reviewer"].strip(), review["review_kind"], labels


def review_metrics(counts, reviewers):
    targets = counts["targets"]
    return {
        "passages": counts["passages"],
        "targets": targets,
        "reviewers": {
            name: {"provided": counts[index], "coverage": ratio(counts[index], targets)}
            for index, name in enumerate(reviewers)
        },
        "either_provided": counts["either"],
        "both_provided": counts["both"],
        "both_coverage": ratio(counts["both"], targets),
        "matching_labels": counts["matches"],
        "consensus_coverage": ratio(counts["matches"], targets),
        "interreview_exact_agreement": ratio(counts["matches"], counts["both"]),
    }


def add_review_counts(counts, first, second, matching):
    counts[0] += len(first)
    counts[1] += len(second)
    counts["either"] += len(first | second)
    counts["both"] += len(first & second)
    counts["matches"] += len(matching)


def compare_reviews(passages, reviews):
    reviewers = [review[0] for review in reviews]
    kind = reviews[0][1]
    require(reviewers[0] != reviewers[1], "reviewers must be distinct")
    require(kind == reviews[1][1], "review kinds must match")
    sections = defaultdict(Counter)
    unseen_sections = defaultdict(Counter)
    consensus = {}
    for uid, passage in passages.items():
        counts = sections[passage["section"]]
        counts["passages"] += 1
        counts["targets"] += sum(token["target"] for token in passage["tokens"])
        first, second = [review[2].get(uid, {}) for review in reviews]
        both = first.keys() & second.keys()
        matching = {index: first[index] for index in sorted(both) if first[index] == second[index]}
        if matching:
            consensus[uid] = matching
        add_review_counts(counts, first.keys(), second.keys(), matching)
        unseen = {
            index for index, token in enumerate(passage["tokens"])
            if token["target"] and token.get("unseen")
        }
        unseen_counts = unseen_sections[passage["section"]]
        unseen_counts["passages"] += bool(unseen)
        unseen_counts["targets"] += len(unseen)
        add_review_counts(
            unseen_counts, first.keys() & unseen, second.keys() & unseen, matching.keys() & unseen
        )
    report = {
        "review_kind": kind,
        "reference": "pilot consensus" if kind == "pilot" else "human reviewer consensus",
        "overall": review_metrics(total(sections.values()), reviewers),
        "sections": {
            name: review_metrics(counts, reviewers) for name, counts in sorted(sections.items())
        },
    }
    if any(counts["targets"] for counts in unseen_sections.values()):
        report["unseen_targets"] = {
            "overall": review_metrics(total(unseen_sections.values()), reviewers),
            "sections": {
                name: review_metrics(counts, reviewers)
                for name, counts in sorted(unseen_sections.items())
            },
        }
    return report, consensus


def native_metrics(counts):
    return {
        "consensus_tokens": counts["consensus"],
        "supplied_token_matches": counts["supplied"],
        "supplied_token_exact_agreement": ratio(counts["supplied"], counts["consensus"]),
        "raw_exact_spans": counts["spans"],
        "raw_exact_span_coverage": ratio(counts["spans"], counts["consensus"]),
        "raw_exact_spans_and_tags": counts["span_tags"],
        "raw_exact_span_and_tag_agreement": ratio(counts["span_tags"], counts["consensus"]),
        "raw_tag_agreement_on_exact_spans": ratio(counts["span_tags"], counts["spans"]),
    }


def bare_passage(passage):
    source = passage["text"].encode("utf-8")
    transformed = bytearray()
    original_end = 0
    tokens = []
    for token in passage["tokens"]:
        gap = source[original_end:token["start"]].decode("utf-8")
        form = plain(source[token["start"]:token["end"]].decode("utf-8"))
        transformed.extend(plain(gap).encode("utf-8"))
        start = len(transformed)
        transformed.extend(form.encode("utf-8"))
        tokens.append(dict(token, start=start, end=len(transformed), form=form))
        original_end = token["end"]
    transformed.extend(plain(source[original_end:].decode("utf-8")).encode("utf-8"))
    previous_end = 0
    for token in tokens:
        start, end = token["start"], token["end"]
        validate_span(
            transformed, start, end, token["form"], previous_end,
            f"bare passage {passage['id']!r}",
        )
        previous_end = end
    return dict(passage, text=transformed.decode("utf-8"), tokens=tokens)


def score_model(binary, model, passages, consensus):
    sections = {passage["section"]: Counter() for passage in passages.values()}
    unseen_sections = {section: Counter() for section in sections}
    has_unseen = any(
        token["target"] and token.get("unseen")
        for passage in passages.values() for token in passage["tokens"]
    )
    selected = [passage for uid, passage in passages.items() if uid in consensus]
    rows = []
    texts = []
    supplied = []
    for passage in selected:
        uid = passage["id"]
        forms = [token["form"] for token in passage["tokens"]]
        passage_text = passage["text"]
        require(
            all(not any(char.isspace() for char in form) for form in forms)
            and not any(char in passage_text for char in "\0\r\n"),
            f"passage {uid!r}: incompatible with the native line-based input protocol",
        )
        supplied.append(" ".join(forms))
        rows.append([consensus[uid].get(index) for index in range(len(forms))])
        texts.append(passage_text)

    details = {}
    if selected:
        payload = ("\n".join(supplied) + "\n").encode("utf-8")
        guesses, _ = predict(binary, model, "ar", payload, rows)
        raw = invoke(binary, model, "ar", texts, raw=True)
        for passage, tags, line in zip(selected, guesses, raw, strict=True):
            uid = passage["id"]
            counts = sections[passage["section"]]
            spans = {(start, end): tag for start, end, tag in parse_spans(line, passage["text"])}
            matches = []
            for index, tag in consensus[uid].items():
                token = passage["tokens"][index]
                start, end = token["start"], token["end"]
                raw_tag = spans.get((start, end))
                outcome = {
                    "consensus": 1,
                    "supplied": int(tags[index] == tag),
                    "spans": int(raw_tag is not None),
                    "span_tags": int(raw_tag == tag),
                }
                counts.update(outcome)
                if token.get("unseen"):
                    unseen_sections[passage["section"]].update(outcome)
                matches.append({
                    "index": index,
                    "start": start,
                    "end": end,
                    "consensus_tag": tag,
                    "supplied_token_tag": tags[index],
                    "raw_exact_span_tag": raw_tag,
                })
            details[uid] = matches
    report = {
        "overall": native_metrics(total(sections.values())),
        "sections": {
            section: native_metrics(counts) for section, counts in sorted(sections.items())
        },
        "consensus_span_predictions": details,
    }
    if has_unseen:
        report["unseen_targets"] = {
            "overall": native_metrics(total(unseen_sections.values())),
            "sections": {
                section: native_metrics(counts)
                for section, counts in sorted(unseen_sections.items())
            },
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("review_a", type=Path)
    parser.add_argument("review_b", type=Path)
    parser.add_argument("--binary", type=Path, help="native POS eval executable")
    parser.add_argument(
        "--model", metavar="NAME=GGUF", action="append", default=[],
        help="named model to score against reviewer consensus (repeatable)",
    )
    args = parser.parse_args()
    if bool(args.binary) != bool(args.model):
        parser.error("--binary and --model must be supplied together")
    models = {}
    for spec in args.model:
        name, sep, path = spec.partition("=")
        if not (sep and string(name) and string(path)) or name in models:
            parser.error("--model requires a unique NAME=GGUF pair")
        models[name] = Path(path)

    try:
        passages, digest = read_packet(args.packet)
        reviews = [read_review(path, passages, digest) for path in (args.review_a, args.review_b)]
        report, consensus = compare_reviews(passages, reviews)
        report.update(schema=1, packet_sha256=digest)
        report["review_sha256"] = {
            review[0]: sha256_file(path)
            for review, path in zip(reviews, (args.review_a, args.review_b), strict=True)
        }
        if report["review_kind"] == "pilot":
            pilot = {uid: passage for uid, passage in passages.items() if passage["pilot"]}
            report["pilot"] = compare_reviews(pilot, reviews)[0]["overall"]
        bare = {uid: bare_passage(passage) for uid, passage in passages.items()} if models else {}
        if models:
            report["binary_sha256"] = sha256_file(args.binary)
        report["models"] = {
            name: {
                "model": str(path),
                "sha256": sha256_file(path),
                "original": score_model(args.binary.resolve(), path, passages, consensus),
                "bare": score_model(args.binary.resolve(), path, bare, consensus),
            }
            for name, path in models.items()
        }
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
