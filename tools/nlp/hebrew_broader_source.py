"""Prepare the matched Genesis and broader-book Hebrew supplements."""

from collections import Counter
import json
from pathlib import Path

from hebrew_biblical_source import exclusions, get, verses
from report_refinement import check, digest, read
from transfer_pos import keys

PIN = Path(__file__).with_name("hebrew_broader_sources.json")


def main():
    pin = read(PIN)
    folder = Path("macula")
    folder.mkdir(exist_ok=True)
    by_part = {part: [] for part in ("train", "extra", "dev", "test", "esther")}
    for name, record in pin["files"].items():
        by_part[record["part"]].extend(verses(get(pin, folder, name, record)))
    blocked = {key for words in exclusions() for key in keys(words)}
    for part in ("dev", "test", "esther"):
        for _, forms, _, _ in by_part[part]:
            blocked.update(keys(forms))
    kept = dict(by_part)
    # Keep the Genesis control exactly the common subset of both arms.
    for part in ("train", "extra"):
        kept[part] = []
        for row in by_part[part]:
            fingerprint = set(keys(row[1]))
            if fingerprint.isdisjoint(blocked):
                kept[part].append(row)
                blocked.update(fingerprint)
    receipt = dict(source=pin, sha256={}, partitions={})
    for part, rows in kept.items():
        check(bool(rows), f"empty Hebrew partition {part}")
        path = Path(f"he.broader-{part}.jsonl")
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                        encoding="utf-8")
        receipt["sha256"][part] = digest(path)
        receipt["partitions"][part] = dict(
            verses=len(rows), eligible=len(by_part[part]), tokens=sum(len(r[1]) for r in rows),
            tags=dict(Counter(tag for row in rows for tag in row[3] if tag)))
    Path("he.broader-source.json").write_text(json.dumps(receipt, indent=2) + "\n",
                                              encoding="utf-8")
    print(receipt["partitions"], flush=True)


if __name__ == "__main__":
    main()
