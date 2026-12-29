"""Build book-disjoint Hebrew data from the pinned WLC lowfat chapter files."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import tarfile
from urllib.request import urlopen
import xml.etree.ElementTree as ET

from hebrew_biblical_source import SOURCE, exclusions, verses
from report_refinement import check, digest, read
from transfer_pos import keys

CHAPTERS = "6e4e77f436cc32b3bd8922b01675f741d878cbba251255dbf956355423ebac71"
BOOKS = {8: "dev", 16: "nehemiah", 17: "esther", 22: "song", 30: "amos", 32: "jonah"}
# Leave two books for a future independent comparison.
UNUSED = {7, 39}


def chapters(pin, *, only_unused=False, archive=None, parse=verses):
    url = f'https://codeload.github.com/{pin["repository"]}/tar.gz/{pin["revision"]}'
    blobs, rows = {}, {}
    stream = urlopen(url, timeout=300) if archive is None else archive.open("rb")
    with stream, tarfile.open(fileobj=stream, mode="r|gz") as tar:
        for member in tar:
            path = Path(member.name)
            name = path.name
            if (not member.isfile() or path.parts[1:-1] != ("WLC", "lowfat")
                    or not name[:2].isdigit() or not name.endswith("-lowfat.xml")):
                continue
            check(name not in blobs and member.size < 10_000_000, "unexpected chapter")
            data = tar.extractfile(member).read()
            sha = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            blobs[name] = [sha, len(data)]
            if (int(name[:2]) in UNUSED) == only_unused:
                rows[name] = list(parse(ET.fromstring(data)))
    fingerprint = hashlib.sha256(json.dumps(blobs, sort_keys=True).encode()).hexdigest()
    check(fingerprint == CHAPTERS, "unexpected MACULA chapter manifest")
    return rows


def screen(parts, other):
    blocked = {k for words in other for k in keys(words)}
    for part in BOOKS.values():
        for _, forms, _, _ in parts[part]:
            blocked.update(keys(forms))
    for row in parts["train"]:
        fingerprint = set(keys(row[1]))
        if fingerprint.isdisjoint(blocked):
            yield row
            blocked.update(fingerprint)


def main():
    pin = read(SOURCE)
    parts = defaultdict(list)
    for name, rows in sorted(chapters(pin).items()):
        parts[BOOKS.get(int(name[:2]), "train")].extend(rows)
    check(set(parts) == {"train", *BOOKS.values()} and all(parts.values()), "missing book")
    kept = dict(parts, train=list(screen(parts, exclusions())))
    report = dict(source={k: v for k, v in pin.items() if k != "files"},
                  chapter_manifest_sha256=CHAPTERS, partitions={}, sha256={})
    for part, rows in kept.items():
        check(bool(rows), "empty partition")
        path = Path(f"he.library-{part}.jsonl")
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                        encoding="utf-8")
        report["sha256"][part] = digest(path)
        report["partitions"][part] = dict(
            eligible=len(parts[part]), verses=len(rows), tokens=sum(len(r[1]) for r in rows),
            books=dict(Counter(r[0].split()[0] for r in rows)),
            tags=dict(Counter(t for row in rows for t in row[3] if t)))
    print(report["partitions"], flush=True)
    Path("he.library-source.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
