"""Prioritize newly supported OCR sense pairs for inspection against ETH scans."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from georges import records


def supported(rows):
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if not row["reviewed"]:
            groups[row["lemma"], row["pos"]][row["id"]][row["group"]] = row
    result = {}
    for key, senses in groups.items():
        enough = {
            sid: examples for sid, examples in senses.items() if len(examples) >= 2
        }
        if len(enough) >= 2:
            result[key] = enough
    return result


def queue(previous, current):
    old = supported(previous)
    new = supported(current)

    def priority(key):
        counts = sorted((len(e) for e in new[key].values()), reverse=True)
        return (-counts[1], -sum(counts), key)

    for key in sorted(new.keys() - old.keys(), key=priority):
        senses = []
        for sid, group in new[key].items():
            first = next(iter(group.values()))
            senses.append(
                dict(
                    id=sid,
                    definition=first["definition"],
                    scan=first["url"],
                    examples=[
                        dict(before=x["ctx"][0], target=x["ctx"][1], after=x["ctx"][2])
                        for x in group.values()
                    ],
                )
            )
        yield dict(lemma=key[0], pos=key[1], senses=senses, status="needs_scan_review")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ["before", "after", "forms"]:
        parser.add_argument(option, type=Path)
    args = parser.parse_args()
    # Use the same morphology table for both extractions.
    for item in queue(
        records(args.before, True, args.forms), records(args.after, True, args.forms)
    ):
        print(json.dumps(item, ensure_ascii=False))
