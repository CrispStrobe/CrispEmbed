"""Prepare author-separated Arabic news passages for blind POS and clitic review."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlparse
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from persian_source import sentences

ARCHIVE = 'https://nlp.ilsp.gr/pgv/archives/ara.zip'
ARCHIVE_SHA = 'b142369dc7169d370fc6a889978e1a65eea93b7a6326a1668d3fddae949c2744'
REPLAY_SHA = '07bcac45d31c21c3f4b304b9d5274535d502c6aab17a9b738bf58c516b99d116'
ORIGINAL_TERMS = 'https://globalvoices.org/about/global-voices-attribution-policy/'
CORPUS_TERMS = 'https://creativecommons.org/licenses/by/4.0/'
HOSTS = {'ar.globalvoices.org', 'ar.globalvoicesonline.org'}
BLOCKED = re.compile(r'''["'“”‘’„‟‹›«»′<>{}\[\]]|https?://|www\.|@\w''')
COMPOSITE_CREDIT = re.compile(r'[,;&/]|\band\b|\sو\s', re.IGNORECASE)
LIMITS = {'train': 80, 'dev': 24, 'test': 24}
UPOS = frozenset('ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X'.split())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def order(value):
    return hashlib.sha256(value.encode()).digest()


def partition(author):
    slot = order('arabic-press-author:' + author)[0] % 8
    return 'test' if slot == 0 else 'dev' if slot == 1 else 'train'


def author_key(credit):
    letters = ''.join(c for c in unicodedata.normalize('NFKD', credit.casefold())
                      if not unicodedata.combining(c))
    words = re.findall(r'[^\W_]+', letters)
    if len(words) >= 3:
        words = [words[0], *(word for word in words[1:-1] if not re.fullmatch('[a-z]', word)), words[-1]]
    return ' '.join(words)


def paragraphs(archive):
    with ZipFile(archive) as source:
        for entry in source.namelist():
            if not entry.endswith('.xml'):
                continue
            doc = ET.fromstring(source.read(entry))
            metadata = doc.find('.//{*}sourceDesc/{*}biblStruct/{*}monogr')
            author = (metadata.findtext('{*}author') or '').strip()
            url = (metadata.findtext('{*}imprint/{*}eAddress') or '').strip()
            licence = (metadata.findtext('{*}imprint/{*}license') or '').strip()
            if (not author or COMPOSITE_CREDIT.search(author) or urlparse(url).hostname not in HOSTS
                    or licence.rstrip('/') != 'http://creativecommons.org/licenses/by/4.0'):
                continue
            metadata_row = dict(credit=author, author_key=author_key(author),
                                source=url, copyright=ORIGINAL_TERMS, corpus_licence=CORPUS_TERMS,
                                document=Path(entry).stem, title=metadata.findtext('{*}title') or '')
            for paragraph in doc.findall('.//{*}text/{*}body/{*}p'):
                raw = paragraph.text or ''
                if paragraph.get('type') or len(paragraph) or BLOCKED.search(raw):
                    continue
                for index, (forms, spans) in enumerate(sentences(raw), 1):
                    if not 10 <= len(forms) <= 35 or not any('ا' <= c <= 'ي' for c in ''.join(forms)):
                        continue
                    start, end = spans[0][0], spans[-1][1]
                    text = raw.encode()[start:end].decode()
                    ref = f'{Path(entry).stem}:{paragraph.get("id")}:{index}'
                    yield dict(metadata_row, id=ref, text=text,
                               tokens=[dict(form=word, start=a-start, end=b-start)
                                       for word, (a, b) in zip(forms, spans, strict=True)])


def forms(row):
    return [token['form'] for token in row['tokens']]


def budget(rows):
    pools = {part: [] for part in LIMITS}
    authors, docs = Counter(), set()
    for row in sorted(rows, key=lambda row: order(row['id'])):
        author, document = row['author_key'], row['source']
        part = partition(author)
        if len(pools[part]) >= 5 * LIMITS[part] or authors[author] >= 5 or document in docs:
            continue
        pools[part].append(row)
        authors[author] += 1
        docs.add(document)
    return [row for part in LIMITS for row in pools[part]]


def forbidden(data, source_name):
    from prepare_ud import MANIFEST
    from transfer_pos import SOURCES, inputs

    records = read(MANIFEST) | read(SOURCES)
    rows, _ = inputs({'splits': {'test': records[source_name]['splits']['test']}}, data)
    for row in rows:
        yield json.dumps(['train', None, row.forms])
        if row.text:
            for tokens, _ in sentences(row.text):
                yield json.dumps(['train', None, tokens])


def replay_words(stream):
    for line in stream:
        part, _, words, *_ = json.loads(line)
        if part not in ('train', 'dev', 'test'):
            raise ValueError(f'unknown replay partition {part}')
        yield json.dumps(['train', None, words])


def scan(args):
    from transfer_pos import keys, overlaps

    if digest(args.archive) != ARCHIVE_SHA or digest(args.replay) != REPLAY_SHA:
        raise ValueError('use the pinned source archive and Arabic replay')
    pool = budget(paragraphs(args.archive))
    by_form = [forms(row) for row in pool]
    with args.replay.open(encoding='utf-8') as replay:
        screens = {'replay': overlaps(by_form, replay_words(replay))}
    for name in ('padt', 'ar_pud'):
        screens[name] = overlaps(by_form, forbidden(args.data, name))
    rejected = set().union(*(values for screen in screens.values() for values in screen.values()))
    splits = {part: [] for part in LIMITS}
    selected, authors = set(), Counter()
    for i, row in enumerate(pool):
        author = row['author_key']
        split = partition(author)
        fingerprint = set(keys(by_form[i]))
        if i in rejected or len(splits[split]) == LIMITS[split] or authors[author] == 2 or selected & fingerprint:
            continue
        selected.update(fingerprint)
        authors[author] += 1
        splits[split].append(row)
    if any(len(splits[part]) != count for part, count in LIMITS.items()):
        raise ValueError(f'not enough nonoverlapping sources: {[(k, len(v)) for k, v in splits.items()]}')
    receipt = {part: dict(passages=len(rows), authors=len({r['author_key'] for r in rows}),
                          tokens=sum(len(r['tokens']) for r in rows)) for part, rows in splits.items()}
    packet = dict(archive=ARCHIVE, archive_sha256=ARCHIVE_SHA, replay_sha256=REPLAY_SHA,
                  pool=len(pool), screens={name: {field: len(ids) for field, ids in values.items()}
                                           for name, values in screens.items()},
                  inventory=receipt, use='source-and-language-review-required', splits=splits)
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(packet, output, ensure_ascii=False, indent=2)
        output.write('\n')
    print(json.dumps(receipt), flush=True)


def validate(packet, review, *, require_source_review=True):
    """Use exact source words and byte cuts. Keep missing supervision masked."""
    rows = {r['id']: (part, r) for part, rows in packet['splits'].items() for r in rows}
    for uid, entry in review['passages'].items():
        if uid not in rows:
            raise ValueError(f'{uid}: unknown review passage')
        split, row = rows[uid]
        if 'split' in review and split != review['split']:
            raise ValueError(f'{uid}: review passage belongs to {split}')
        if require_source_review and entry['source_reviewed'] is not True:
            raise ValueError(f'{uid}: confirm the source passage before using annotations')
        text = row['text'].encode()
        indices = {str(i) for i in range(len(row['tokens']))}
        for index, record in entry['tokens'].items():
            if index not in indices:
                raise ValueError(f'{uid}: invalid written token index {index}')
            word = row['tokens'][int(index)]
            parts, pos = record['components'], record['pos']
            if pos is not None and pos not in UPOS:
                raise ValueError(f'{uid}: invalid written POS')
            if parts is None:
                continue
            begin = word['start']
            for part in parts:
                a, b = part['start'], part['end']
                if (type(a) is not int or type(b) is not int or a != begin or a >= b
                        or b > word['end'] or text[a:b] != part['form'].encode()):
                    raise ValueError(f'{uid}: clitics must partition original bytes')
                if part['pos'] is not None and part['pos'] not in UPOS:
                    raise ValueError(f'{uid}: invalid component POS')
                begin = b
            representative = record['representative']
            if begin != word['end'] or type(representative) is not int or not 0 <= representative < len(parts):
                raise ValueError(f'{uid}: incomplete clitic annotation')
        yield split, row, entry['tokens']


def main():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('sample')
    for arg in ('archive', 'replay', 'data', 'output'):
        prepare.add_argument(arg, type=Path)
    check = commands.add_parser('check-review')
    check.add_argument('packet', type=Path)
    check.add_argument('labels', type=Path)
    check.add_argument('--provisional', action='store_true',
                       help='Check draft annotation structure before independent source review.')
    args = root.parse_args()
    if args.command == 'sample':
        scan(args)
    else:
        review = read(args.labels)
        if review['packet_sha256'] != digest(args.packet):
            raise ValueError('annotations do not identify these exact source passages')
        counts = Counter()
        for split, _, tokens in validate(read(args.packet), review, require_source_review=not args.provisional):
            counts[(split, 'written')] += sum(token['pos'] is not None for token in tokens.values())
            counts[(split, 'component')] += sum(token['components'] is not None for token in tokens.values())
        for (split, kind), total in sorted(counts.items()):
            print(split, kind, total)


if __name__ == '__main__':
    main()
