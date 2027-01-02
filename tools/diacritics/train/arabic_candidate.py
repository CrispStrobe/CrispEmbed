"""Audit and train the opt-in Arabic prose candidate, or score named native artifacts."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import unicodedata
from urllib.parse import urlparse

from arabic_text import EXTENSION, IDS, LABELS, SOURCES, WINDOW, keys, words

PUNCTUATION = "،؛؟.!?,;:«»\"“”()—۔"
SPACES = " \t\r\n\v\f\x85\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"
SPACE_IDS = dict.fromkeys(SPACES, IDS[" "])
CANDIDATE_IDS = IDS | {c: len(IDS) + i for i, c in enumerate(PUNCTUATION, 1)} | SPACE_IDS
STRIP_MARKS = dict.fromkeys(set(range(0x64b, 0x653)) | {0x670})
ROLES = ("test", "dev", "train")
DOMAINS = {"classical", "modern-msa"}
DEVOTIONAL = SOURCES.with_name("devotional_sources.json")
NAHW_FILE = "ar-transcripts.jsonl"
NAHW_HASH = "eb03d8c4be104aa807205b25083b1e06c9e71c2c01ca6ca523439fd07737f0bb"
RESERVED_AUTHORS = {"nahw-ai", "al-saduq", "al-sharif-al-radi", "al-mawardi", "al-tusi"}
PARTIAL_UNKNOWN = {0, LABELS.index("ّ")}


@dataclass
class Passage:
    text: str
    words: list
    endings: dict
    partial: bool


def digest(data):
    return hashlib.sha256(data).hexdigest()


def local_file(folder, file, expected):
    if not isinstance(file, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", file):
        raise ValueError(f"expected local filename, got {file!r}")
    path = folder / file
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"SHA-256 mismatch for {file}")
    return data.decode("utf-8-sig")


def normalize(text):
    text = unicodedata.normalize("NFC", text).replace("ـ", "")
    return re.sub(r"\s+", " ", text).strip()


def passage(row, partial):
    if not isinstance(row["ref"], str) or not row["ref"].strip():
        raise ValueError("missing stable passage reference")
    text = normalize(row["text"])
    bare = text.translate(STRIP_MARKS)
    # A lone shadda tells us the consonant is doubled, not which vowel follows.
    reading = [(w, [-100 if partial and d in PARTIAL_UNKNOWN else d for d in marks])
               for w, marks in words(text)]
    if not reading or not any(d >= 0 for _, marks in reading for d in marks):
        raise ValueError("passage has no supported Arabic labels")
    if len(bare) > WINDOW:
        raise ValueError(f"passage {row['ref']} exceeds {WINDOW} characters after mark removal")
    endings = {}
    for wi, li in row["grammatical_endings"]:
        if type(wi) is not int or type(li) is not int or not 0 <= wi < len(reading) or wi in endings:
            raise ValueError("invalid or duplicate grammatical ending word index")
        labels = reading[wi][1]
        if not 0 <= li < len(labels) or labels[li] < 0:
            raise ValueError("grammatical ending has no supported reference mark")
        endings[wi] = li
    return Passage(bare, reading, endings, partial)


def encode(rows):
    for row in rows:
        ids, labels, endings = [], [], []
        wi = li = 0
        for char in row.text:
            char = "ا" if char == "ٱ" else char
            ids.append(CANDIDATE_IDS.get(char, 0))
            if char not in IDS or char == " ":
                labels.append(-100)
                endings.append(False)
                continue
            word, marks = row.words[wi]
            if char != word[li]:
                raise ValueError("candidate input changed the reference alignment")
            labels.append(marks[li])
            endings.append(li == row.endings.get(wi))
            li += 1
            if li == len(word):
                wi, li = wi + 1, 0
        if wi != len(row.words):
            raise ValueError("missing Arabic reference tokens")
        yield ids, labels, endings


def record_keys(row):
    return keys(row) - {""}


def held_out(folder):
    reserved, hashes = set(), {}
    records = json.loads(SOURCES.read_text()) | json.loads(EXTENSION.read_text())
    for item in json.loads(DEVOTIONAL.read_text()):
        # All four upstream paths have the same basename. Use the work identifier.
        file = item["id"].split("/")[1]+".csv"
        if file in records:
            raise ValueError(f"duplicate control name {file}")
        records[file] = dict(role="control", hash=item["sha256"])
    for file, record in records.items():
        if record["role"] not in ("test", "control"):
            continue
        text = local_file(folder, file, record["hash"])
        hashes[file] = record["hash"]
        for _, line in csv.reader(io.StringIO(text)):
            reserved.update(record_keys(list(words(normalize(line)))))
    for line in local_file(folder, NAHW_FILE, NAHW_HASH).splitlines():
        reserved.update(record_keys(list(words(normalize(json.loads(line)["sentence"])))))
    hashes[NAHW_FILE] = NAHW_HASH
    return reserved, hashes


def source_identity(source):
    url_keys = ("source_url", "licence_url", "review_url")
    for key in ("file", "work", "edition", "attribution", *url_keys):
        if not isinstance(source[key], str) or not source[key].strip():
            raise ValueError(f"missing source {key}")
    if any(urlparse(source[key]).scheme != "https" or not urlparse(source[key]).netloc for key in url_keys):
        raise ValueError("source, licence, and human-review evidence require HTTPS references")
    if source["review_method"] not in {"human-vocalized", "human-reviewed"}:
        raise ValueError("human vocalization or review is required")
    if source["licence"] not in {"CC-BY-4.0", "CC0-1.0"} or source["marks"] not in {"full", "partial"}:
        raise ValueError("unapproved licence or unknown reference completeness")
    if source["domain"] not in DOMAINS or source["role"] not in ROLES:
        raise ValueError("unknown domain or split")
    people = []
    for field in ("authors", "translators", "editors", "reviewers"):
        ids = source.get(field)
        if not isinstance(ids, list) or (field == "authors" and not ids):
            raise ValueError(f"expected explicit {field} list and at least one author")
        people.extend(ids)
    if not all(isinstance(s, str) and re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", s)
               for s in [source["work"], *people]):
        raise ValueError("canonical work and contributor identifiers are required")
    if RESERVED_AUTHORS.intersection(people) or "arabic-tashkeel-speech" in source["work"]:
        raise ValueError("a reserved control source overlaps the candidate manifest")
    # One namespace also catches a translator who reviews a different edition.
    return {("person", name) for name in people} | {("work", source["work"])}


def prepare(manifest, folder, controls):
    manifest_bytes = manifest.read_bytes()
    records = json.loads(manifest_bytes)
    if records["version"] != 2 or not records["sources"]:
        raise ValueError("expected a nonempty version-2 candidate manifest with editorial credits")
    identities, files, pairs = {}, set(), set()
    for source in records["sources"]:
        role = source["role"]
        identities_in_use = source_identity(source)
        for identity in sorted(identities_in_use):
            previous = identities.setdefault(identity, role)
            if previous != role:
                raise ValueError(f"{identity[0]} {identity[1]} crosses splits {previous} and {role}")
        if source["file"] in files:
            raise ValueError("duplicate source file")
        files.add(source["file"])
        pairs.add((role, source["domain"]))
    if pairs != {(role, domain) for role in ROLES for domain in DOMAINS}:
        raise ValueError("both classical and modern MSA sources are required in each split")

    reserved, hashes = held_out(controls)
    splits, counts = {}, {}
    for role in ROLES:
        used, seen = set(), set()
        for source in records["sources"]:
            if source["role"] != role:
                continue
            file = source["file"]
            if file in hashes:
                raise ValueError("candidate file uses a reserved control name")
            data = local_file(folder, file, source["sha256"])
            rows, refs = [], set()
            stats = Counter()
            for n, line in enumerate(data.splitlines(), 1):
                try:
                    obj = json.loads(line)
                    row = passage(obj, source["marks"] == "partial")
                    if obj["ref"] in refs:
                        raise ValueError("duplicate passage reference")
                    refs.add(obj["ref"])
                    grams = record_keys(row.words)
                    normalized = " ".join(w for w, _ in row.words)
                    if normalized in seen:
                        raise ValueError("duplicate bare passage within split")
                    if grams & reserved:
                        raise ValueError("normalized passage or eight-word sequence crosses splits or held-out controls")
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"{file}:{n}: {error}") from error
                used.update(grams)
                seen.add(normalized)
                rows.append(row)
                labels = Counter(d for _, marks in row.words for d in marks)
                stats.update(rows=1, words=len(row.words), grammatical_endings=len(row.endings),
                             marked_letters=sum(n for d, n in labels.items() if d > 0),
                             known_unmarked_letters=labels[0], masked_letters=labels[-100])
            if not rows:
                raise ValueError(f"empty source {file}")
            splits[file] = role, rows
            counts[file] = dict(stats, role=role, domain=source["domain"], completeness=source["marks"])
        reserved.update(used)
    report = dict(manifest_sha256=digest(manifest_bytes), held_out_sha256=hashes, sources=counts)
    return splits, report


def tally(row, predicted, counts):
    if predicted.translate(STRIP_MARKS) != row.text:
        raise ValueError("prediction changed bare input, including punctuation")
    for i, ((_, gold), (_, got)) in enumerate(zip(row.words, words(predicted), strict=True)):
        for j, (expected, actual) in enumerate(zip(gold, got, strict=True)):
            if expected < 0:
                continue
            if j == row.endings.get(i):
                scope = "grammatical"
            elif j == len(gold) - 1:
                scope = "other_final"
            else:
                scope = "internal"
            counts.update({f"{scope}_total": 1, f"{scope}_hits": expected == actual})
        if not row.partial and min(gold) >= 0:
            counts.update(complete_words=1, exact_words=gold == got)


def score(groups, report, library, models):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from engine import Diacritizer

    scores = {}
    for label, file in models:
        if label in scores:
            raise ValueError(f"duplicate artifact label {label}")
        model = Diacritizer(str(library), str(file))
        works, domain = {}, {d: Counter() for d in sorted(DOMAINS)}
        try:
            for name, (role, rows) in groups.items():
                if role != "test":
                    continue
                counts = Counter(dict.fromkeys(("complete_words", "exact_words", "internal_hits", "internal_total",
                                                "grammatical_hits", "grammatical_total", "other_final_hits",
                                                "other_final_total"), 0))
                for row in rows:
                    tally(row, model.restore(row.text), counts)
                works[name] = counts
                domain[report["sources"][name]["domain"]].update(counts)
        finally:
            model.close()
        scores[label] = dict(sha256=digest(file.read_bytes()), works=works, domains=domain)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("controls", type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("audit")
    fit = sub.add_parser("train")
    fit.add_argument("out", type=Path)
    fit.add_argument("--epochs", type=int, default=24)
    fit.add_argument("--width", type=int, default=192)
    test = sub.add_parser("evaluate")
    test.add_argument("out", type=Path, help="candidate training directory containing train.json")
    test.add_argument("library", type=Path)
    test.add_argument("--artifact", action="append", nargs=2, metavar=("LABEL", "GGUF"), required=True)
    args = parser.parse_args()
    groups, report = prepare(args.manifest, args.data, args.controls)
    if args.action == "train":
        if args.width <= 0 or args.width % 32 or args.epochs < 1:
            parser.error("training requires positive epochs and a width that is a positive multiple of 32")
        train_counts = [counts for counts in report["sources"].values() if counts["role"] == "train"]
        if not any(counts["known_unmarked_letters"] for counts in train_counts):
            parser.error("training needs reviewed no-mark examples from a complete edition")
        if not any(counts["marked_letters"] for counts in train_counts):
            parser.error("training needs reviewed marked examples")
        from arabic import train

        args.out.mkdir(parents=True, exist_ok=False)
        history = train(groups, args.out, args.epochs, args.width, encode=encode, ids=CANDIDATE_IDS,
                        spaces=set(map(ord, SPACES)), candidate=True)
        artifacts = {file.name: digest(file.read_bytes()) for file in sorted(args.out.glob("arabic-*.gguf"))}
        record = dict(report, width=args.width, history=history, artifacts=artifacts)
        (args.out / "train.json").write_text(json.dumps(record, indent=2) + "\n")
    elif args.action == "evaluate":
        record = json.loads((args.out / "train.json").read_text())
        if any(record.get(key) != value for key, value in report.items()):
            raise ValueError("candidate sources or controls changed after training")
        models = [(label, Path(path)) for label, path in args.artifact]
        if not any(digest(file.read_bytes()) in record["artifacts"].values() for _, file in models):
            raise ValueError("evaluation requires a hash-matched candidate artifact")
        report["evaluation"] = score(groups, report, args.library, models)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
