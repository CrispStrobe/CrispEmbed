"""Sample blind Arabic news review passages containing attested name phrases."""

import argparse
from collections import Counter
import json
from pathlib import Path

import arabic_massive_names as massive
import arabic_press_review as press
from arabic_name_phrase_guard import MAX_PHRASE, attested
from report_refinement import check, digest, read
from transfer_pos import keys, overlaps

LIMITS = {"train": 64, "dev": 16, "test": 16}
PRIOR_SHA = "09b4e2081015905caf70716829a37d00520407176701ec7ee81f114de86d86a8"


def matched(row, phrases):
    words = tuple(massive.word_key(word) for word in press.forms(row))
    return {words[i:i+n] for i in range(len(words)) for n in range(2, min(MAX_PHRASE, len(words) - i) + 1)
            if words[i:i+n] in phrases}


def sample(args):
    check(digest(args.archive) == press.ARCHIVE_SHA and digest(args.replay) == press.REPLAY_SHA
          and digest(args.previous) == PRIOR_SHA, "use the pinned source archive, replay and first news packet")
    records, _ = massive.names.source("train")
    typed, counts, name_seal = attested(records)
    phrases = {key for _, key in typed}
    previous = [row for rows in read(args.previous)["splits"].values() for row in rows]
    authors = {row["author_key"] for row in previous}
    articles = {row["source"] for row in previous}
    hints = {}
    for row in press.paragraphs(args.archive):
        if row["author_key"] not in authors and row["source"] not in articles:
            found = matched(row, phrases)
            if found:
                hints[row["id"]] = (row, found)
    pool = press.budget(row for row, _ in hints.values())
    forms = [press.forms(row) for row in pool]
    with args.replay.open(encoding="utf-8") as replay:
        screens = {"replay": overlaps(forms, press.replay_words(replay))}
    screens["first_packet"] = overlaps(forms, (json.dumps(["train", None, press.forms(row)]) for row in previous))
    for name in ("padt", "ar_pud"):
        screens[name] = overlaps(forms, press.forbidden(args.data, name))
    rejected = {index for screen in screens.values() for matches in screen.values() for index in matches}
    splits = {part: [] for part in LIMITS}
    assigned, seen, chosen_articles = {}, set(), set()
    contributors = Counter()
    reserved_names = Counter()
    for part in ("test", "dev", "train"):
        for i, row in enumerate(pool):
            if len(splits[part]) >= LIMITS[part]:
                break
            author, article = row["author_key"], row["source"]
            if i in rejected or press.partition(author) != part or contributors[author] >= 2 or article in chosen_articles:
                continue
            fingerprint = set(keys(forms[i]))
            if fingerprint & seen:
                continue
            names = hints[row["id"]][1]
            if any(name in assigned and assigned[name] != part for name in names):
                reserved_names[part] += 1
                continue
            splits[part].append(row)
            assigned.update((name, part) for name in names)
            chosen_articles.add(article)
            seen.update(fingerprint)
            contributors[author] += 1
    check(all(splits.values()), "a name review partition has no eligible passages")

    def inventory(rows):
        matches = [matched(row, phrases) for row in rows]
        return dict(passages=len(rows), authors=len({r["author_key"] for r in rows}),
                    tokens=sum(len(r["tokens"]) for r in rows),
                    phrase_passages=sum(bool(labels) for labels in matches),
                    distinct_phrases=len(set().union(*matches)))

    summary = {part: inventory(rows) for part, rows in splits.items()}
    packet = dict(archive=press.ARCHIVE, archive_sha256=press.ARCHIVE_SHA, replay_sha256=press.REPLAY_SHA,
                  previous_sha256=PRIOR_SHA, use="source-and-language-review-required",
                  selection=dict(name_phrase_index=name_seal, name_sources=counts, screened_pool=len(pool),
                                 prior_inventory=inventory(previous), reserved_names=dict(reserved_names),
                                 screens={name: {field: len(items) for field, items in block.items()}
                                          for name, block in screens.items()}),
                  inventory=summary, splits=splits)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(packet, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(dict(packet_sha256=digest(args.output), **packet["selection"], splits=summary)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "replay", "data", "previous", "output"):
        parser.add_argument(name, type=Path)
    sample(parser.parse_args())


if __name__ == "__main__":
    main()
