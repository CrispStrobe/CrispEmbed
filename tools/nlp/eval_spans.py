"""Evaluate native POS on pinned CoNLL-U surfaces and original text spans."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess

from prepare_ud import (
    MANIFEST,
    POS,
    TOKEN_ID,
    blocks,
    read_pinned,
    surface,
    write_atomic,
)


UD_POS = frozenset([*POS, "INTJ"])
COMMENT = re.compile(r"^#\s*([^=]+?)\s*=\s?(.*)$")


@dataclass
class Sentence:
    forms: list[str]
    tags: list[str | None]
    text: str | None
    spans: list[tuple[int, int]] | None
    work: str | None


def project_tags(rows, counts):
    # Reuse the pinned reader's validation and surface boundary policy. Its
    # v2 POS inventory lacks INTJ, so project UPOS from the raw rows here.
    projected = surface(rows, None, counts)
    if projected is None:
        return None
    forms, _ = projected
    groups = []
    owners = {}
    pending = {}
    for row in rows:
        token = row[0]
        if not TOKEN_ID.fullmatch(token) or "." in token:
            continue
        if "-" in token:
            first, last = map(int, token.split("-"))
            group = []
            groups.append(group)
            pending.update((i, group) for i in range(first, last + 1))
            for i in range(first, last + 1):
                owners[i] = len(groups) - 1
        else:
            word_id = int(token)
            if word_id not in pending:
                owners[word_id] = len(groups)
                groups.append([row])
            else:
                pending[word_id].append(row)

    tags = []
    for index, group in enumerate(groups):
        counts["multiword_surfaces" if len(group) > 1 else "single_surfaces"] += 1
        external = [
            row for row in group if row[6] != "_" and owners.get(int(row[6])) != index
        ]
        if len(external) > 1:
            counts["multiple_external_heads"] += 1
            tag = None
        elif not external:
            counts["no_external_head"] += 1
            tag = None
        elif external[0][3] not in UD_POS:
            counts["unsupported_gold_pos"] += 1
            tag = None
        else:
            tag = external[0][3]
        tags.append(tag)
    if len(forms) != len(tags):
        raise ValueError("Surface and POS projection disagree")
    return forms, tags


def align(text, forms):
    """Align the exact ordered surface forms, allowing intervening whitespace."""
    offsets = [0]
    for char in text:
        offsets.append(offsets[-1] + len(char.encode("utf-8")))
    spans = []
    cursor = 0
    for form in forms:
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if not text.startswith(form, cursor):
            return None
        end = cursor + len(form)
        spans.append((offsets[cursor], offsets[end]))
        cursor = end
    return spans if not text[cursor:].strip() else None


def dataset(text):
    sentences = []
    counts = defaultdict(Counter)
    document = None
    document_work = None
    for block in re.split(r"\r?\n(?:[ \t]*\r?\n)+", text):
        comments = {}
        for line in block.splitlines():
            match = COMMENT.match(line)
            if line.rstrip() == "# newdoc":
                document = document_work = None
            if match:
                key, value = match.groups()
                comments[key.strip()] = value
        if "newdoc id" in comments:
            document = comments["newdoc id"] or None
            document_work = None
        work = (
            comments.get("work") or comments.get("work_id") or comments.get("work id")
        )
        if work and document:
            document_work = work
        work = work or document_work or comments.get("doc_id") or document
        for rows in blocks(block):
            coverage = counts[work]
            coverage["source_sentences"] += 1
            projected = project_tags(rows, coverage)
            if projected is None:
                continue
            forms, tags = projected
            coverage["pretokenized_sentences"] += 1
            coverage["pretokenized_tokens"] += len(forms)
            coverage["pretokenized_labeled_tokens"] += sum(
                tag is not None for tag in tags
            )
            coverage["pretokenized_nonpunct_or_unlabeled_tokens"] += sum(
                tag != "PUNCT" for tag in tags
            )
            coverage["pretokenized_labeled_nonpunct_tokens"] += sum(
                tag not in (None, "PUNCT") for tag in tags
            )
            raw = comments.get("text")
            spans = None
            if not raw:
                coverage["missing_text_sentences"] += 1
            elif "\0" in raw:
                coverage["unalignable_text_sentences"] += 1
            else:
                spans = align(raw, forms)
                if spans is None:
                    coverage["unalignable_text_sentences"] += 1
                elif not any(tag is not None for tag in tags):
                    spans = None
                    coverage["unlabeled_text_sentences"] += 1
            if spans is not None:
                coverage["aligned_text_sentences"] += 1
                coverage["aligned_text_tokens"] += len(forms)
                coverage["aligned_text_labeled_tokens"] += sum(
                    tag is not None for tag in tags
                )
            else:
                coverage["skipped_text_tokens"] += len(forms)
            sentences.append(Sentence(forms, tags, raw, spans, work))
    if not sentences:
        raise ValueError("No supported test sentences")
    return sentences, counts


def invoke(binary, model, language, texts, raw=False):
    if not texts:
        return []
    argv = [binary, model, language]
    if raw:
        argv.append("--spans")
    payload = "\n".join(texts) + "\n"
    result = subprocess.run(
        argv, input=payload, encoding="utf-8", stdout=subprocess.PIPE, check=True
    )
    lines = result.stdout.splitlines()
    if len(lines) != len(texts):
        raise ValueError(
            f"{model}: expected {len(texts)} output lines, got {len(lines)}"
        )
    return lines


def parse_spans(line, text):
    boundaries = {0}
    offset = 0
    for char in text:
        offset += len(char.encode("utf-8"))
        boundaries.add(offset)
    spans = set()
    previous_end = 0
    for field in line.split():
        raw_start, raw_end, pos = field.split(":")
        start, end = int(raw_start), int(raw_end)
        if (
            start not in boundaries
            or end not in boundaries
            or not previous_end <= start < end
            or not pos
        ):
            raise ValueError(f"Native span is invalid: {field!r}")
        spans.add((start, end, pos))
        previous_end = end
    return spans


def evaluate(binary, model, language, sentences, *, tag_rows=None):
    if tag_rows is None:
        pretokenized = invoke(binary, model, language, [" ".join(s.forms) for s in sentences])
        tag_rows = [[token.partition("/")[0] for token in line.split()] for line in pretokenized]
    aligned = [s for s in sentences if s.spans is not None]
    native = invoke(binary, model, language, [s.text for s in aligned], raw=True)
    by_work = defaultdict(Counter)
    for guesses, item in zip(tag_rows, sentences, strict=True):
        if len(guesses) != len(item.forms) or not all(guesses):
            raise ValueError(f"{model}: incorrect native token count or missing POS")
        counts = by_work[item.work]
        for tag, guess in zip(item.tags, guesses, strict=True):
            if tag is None:
                continue
            counts["pos_total"] += 1
            counts["pos_correct"] += tag == guess
            if tag != "PUNCT":
                counts["nonpunct_total"] += 1
                counts["nonpunct_correct"] += tag == guess
    for line, item in zip(native, aligned, strict=True):
        pred = parse_spans(line, item.text)
        gold = set()
        masked = []
        for (start, end), pos in zip(item.spans, item.tags, strict=True):
            if pos is None:
                masked.append((start, end))
            else:
                gold.add((start, end, pos))
        scored = {
            (start, end, pos)
            for start, end, pos in pred
            if not any(a <= start < end <= b for a, b in masked)
        }
        counts = by_work[item.work]
        counts["raw_masked_predictions"] += len(pred) - len(scored)
        counts["raw_gold"] += len(gold)
        counts["raw_predicted"] += len(scored)
        counts["raw_correct"] += len(gold & scored)
    return by_work


def ratio(a, b):
    return a / b if b else None


def metrics(scores, coverage):
    correct, gold, predicted = (
        scores["raw_correct"],
        scores["raw_gold"],
        scores["raw_predicted"],
    )
    return {
        "pretokenized": {
            "accuracy": ratio(scores["pos_correct"], scores["pos_total"]),
            "correct": scores["pos_correct"],
            "tokens": scores["pos_total"],
            "nonpunct_accuracy": ratio(
                scores["nonpunct_correct"], scores["nonpunct_total"]
            ),
            "nonpunct_correct": scores["nonpunct_correct"],
            "nonpunct_tokens": scores["nonpunct_total"],
            "nonpunct_coverage": ratio(
                scores["nonpunct_total"],
                coverage["pretokenized_nonpunct_or_unlabeled_tokens"],
            ),
            "coverage": ratio(scores["pos_total"], coverage["pretokenized_tokens"]),
        },
        "span_pos": {
            "precision": ratio(correct, predicted),
            "recall": ratio(correct, gold),
            "f1": ratio(2 * correct, gold + predicted),
            "correct": correct,
            "predicted": predicted,
            "gold": gold,
            "masked_predictions": scores["raw_masked_predictions"],
            "sentence_coverage": ratio(
                coverage["aligned_text_sentences"], coverage["source_sentences"]
            ),
            "token_coverage": ratio(gold, coverage["pretokenized_tokens"]),
            "skipped_sentences": coverage["source_sentences"]
            - coverage["aligned_text_sentences"],
        },
        "coverage": dict(coverage),
    }


def total(counters):
    result = Counter()
    for counts in counters:
        result.update(counts)
    return result


def main():
    sources = json.loads(MANIFEST.read_text(encoding="utf-8"))
    by_language = {
        source["language"]: (name, source) for name, source in sources.items()
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("language", choices=by_language)
    parser.add_argument("data", type=Path, help="directory with the pinned test files")
    parser.add_argument("output", type=Path)
    parser.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args()
    name, source = by_language[args.language]
    pins = source["splits"]["test"]
    conllu = read_pinned(args.data, pins)[".conllu"]
    sentences, coverage = dataset(conllu)
    report = {
        "language": args.language,
        "source": name,
        "revision": source["revision"],
        "credit": source["credit"],
        "license": source["license"],
        "inputs": pins,
        "projection": (
            "Use the syntactic word whose governor is outside the surface group, including root. "
            "Mask groups with zero or multiple external heads, even when candidate tags agree. "
            "Skip empty nodes. Align exact surface forms to # text in UTF-8 bytes. "
            "In raw scoring, ignore predictions wholly inside a masked gold surface. "
            "Predictions crossing its boundary still count toward precision."
        ),
        "models": {},
    }
    overall_coverage = total(coverage.values())
    for model in args.models:
        scores = evaluate(args.binary.resolve(), model, args.language, sentences)
        result = metrics(total(scores.values()), overall_coverage)
        result["works"] = {
            work: metrics(scores[work], counts)
            for work, counts in sorted(coverage.items(), key=lambda item: item[0] or "")
            if work is not None
        }
        report["models"][str(model)] = result
        print(
            f"{model}: POS {result['pretokenized']['accuracy']}, "
            f"span+POS F1 {result['span_pos']['f1']}",
            flush=True,
        )
    write_atomic(
        args.output,
        (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )


if __name__ == "__main__":
    main()
