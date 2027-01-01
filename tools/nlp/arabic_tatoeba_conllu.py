"""Round-trip blind Tatoeba POS review through the CrispFolio treebank editor."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from persian_source import sentences


PACKET = Path(__file__).resolve().parents[2] / "docs/validation/nlp/arabic-tatoeba-review/review.json"
PACKET_SHA = "760e517f6626f320ddc17d8a36318397c8fb67fb5c717d0fbebbffbb1917ed11"
PARTS = {part: f"modern-tatoeba-{part}-review" for part in ("train", "dev")}


@dataclass(frozen=True)
class ReviewSentence:
    id: str
    source: dict
    words: list
    spans: list
    targets: dict


def review_sentences(rows):
    for row in rows:
        targets = {(target["start"], target["end"]): i for i, target in enumerate(row["targets"])}
        found = set()
        for number, (words, spans) in enumerate(sentences(row["text"]), 1):
            selected = {i: targets[span] for i, span in enumerate(spans) if span in targets}
            if selected:
                found.update(selected.values())
                yield ReviewSentence(f'{row["id"]}.{number}', row, words, spans, selected)
        if found != set(targets.values()):
            raise ValueError(f'Target span no longer aligns in {row["id"]}')


def export(rows, folder, part):
    with (folder / f"{part}.conllu").open("x", encoding="utf-8") as document, (
        folder / f"{part}-targets.tsv"
    ).open("x", encoding="utf-8", newline="") as manifest:
        writer = csv.writer(manifest, delimiter="\t", lineterminator="\n")
        writer.writerow(("sent_id", "local_id", "folio_token", "start_byte", "end_byte", "form", "credit", "source"))
        count = 0
        for row in review_sentences(rows):
            credit, source = row.source["credit"], row.source["source"]
            start, end = row.spans[0][0], row.spans[-1][1]
            excerpt = row.source["text"].encode()[start:end].decode()
            document.write(f"# sent_id = {row.id}\n# text = {' '.join(excerpt.split())}\n"
                           f"# source = {source}\n# credit = {credit}\n# license = CC-BY-2.0-FR\n")
            for i, (word, span) in enumerate(zip(row.words, row.spans, strict=True)):
                joined = i + 1 < len(row.spans) and span[1] == row.spans[i + 1][0]
                info = "SpaceAfter=No" if joined else "_"
                document.write("\t".join((str(i + 1), word, *["_"] * 7, info)) + "\n")
                if i in row.targets:
                    writer.writerow((row.id, i + 1, count + i, *span, word, credit, source))
            document.write("\n")
            count += len(row.words)


def read_conllu(path):
    document = {}
    for block in path.read_text(encoding="utf-8").strip().split("\n\n"):
        lines = block.splitlines()
        ids = [line.partition("=")[2].strip() for line in lines if line.startswith("# sent_id =")]
        if len(ids) != 1 or ids[0] in document:
            raise ValueError(f"Missing or duplicate sentence ID in {path}")
        fields = [line.split("\t") for line in lines if line and not line.startswith("#")]
        if any(len(cols) != 10 or cols[0] != str(i) for i, cols in enumerate(fields, 1)):
            raise ValueError(f"Invalid or changed token IDs in {ids[0]}")
        document[ids[0]] = [(cols[1], cols[3]) for cols in fields]
    return document


def collect(rows, path):
    annotated = read_conllu(path)
    labels = {row["id"]: [None] * len(row["targets"]) for row in rows}
    for row in review_sentences(rows):
        values = annotated.pop(row.id, None)
        if values is None or [word for word, _ in values] != row.words:
            raise ValueError(f"Missing sentence or changed token boundaries in {row.id}")
        for index, (_, label) in enumerate(values):
            if label == "_":
                continue
            if index not in row.targets or label not in {"NOUN", "VERB"}:
                raise ValueError(f"Keep annotations on marked NOUN/VERB targets in {row.id}")
            labels[row.source["id"]][row.targets[index]] = label
    if annotated:
        raise ValueError(f"Unexpected sentences in {path}")
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="action", required=True)
    exporter = command.add_parser("export")
    exporter.add_argument("folder", type=Path)
    collector = command.add_parser("collect")
    collector.add_argument("folder", type=Path)
    collector.add_argument("output", type=Path)
    collector.add_argument("--reviewer", required=True)
    args = parser.parse_args()
    packet = PACKET.read_bytes()
    if hashlib.sha256(packet).hexdigest() != PACKET_SHA:
        raise ValueError("Use the pinned review packet")
    panels = json.loads(packet)["panels"]
    if args.action == "export":
        args.folder.mkdir(parents=True, exist_ok=True)
        for part, key in PARTS.items():
            export(panels[key], args.folder, part)
    else:
        labels = {key: collect(panels[key], args.folder / f"{part}.conllu") for part, key in PARTS.items()}
        result = dict(packet_sha256=PACKET_SHA, annotation=f"Independent review by {args.reviewer}", labels=labels)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        for key, entries in labels.items():
            values = [tag for tags in entries.values() for tag in tags]
            print(f"{key}: {sum(tag is not None for tag in values)} of {len(values)} targets labelled")


if __name__ == "__main__":
    main()
