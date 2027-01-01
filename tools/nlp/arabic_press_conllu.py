"""Round-trip separate Arabic news review partitions through CrispFolio."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from arabic_press_review import LIMITS, UPOS, digest, forms, read, validate
from arabic_tatoeba_conllu import read_conllu


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def export(packet, split, folder):
    rows = read(packet)['splits'][split]
    folder.mkdir(parents=True)
    with (folder / 'review.conllu').open('x', encoding='utf-8') as document, (
        folder / 'tokens.tsv'
    ).open('x', encoding='utf-8', newline='') as manifest:
        writer = csv.writer(manifest, delimiter='\t', lineterminator='\n')
        writer.writerow(('sent_id', 'written_index', 'folio_token', 'start_byte', 'end_byte',
                         'form', 'credit', 'source', 'publisher_terms', 'corpus_terms'))
        offset = 0
        for row in rows:
            uid, credit, source = row['id'], row['credit'], row['source']
            excerpt = ' '.join(row['text'].split())
            document.write(f'# sent_id = {uid}\n# text = {excerpt}\n'
                           f"# source = {source}\n# credit = {credit}\n"
                           f"# publisher_terms = {row['copyright']}\n# corpus_terms = {row['corpus_licence']}\n")
            for index, token in enumerate(row['tokens']):
                attached = (index + 1 < len(row['tokens'])
                            and token['end'] == row['tokens'][index + 1]['start'])
                misc = 'SpaceAfter=No' if attached else '_'
                document.write('\t'.join((str(index + 1), token['form'], *['_'] * 7, misc)) + '\n')
                writer.writerow((uid, index, offset + index, token['start'], token['end'],
                                 token['form'], credit, source, row['copyright'], row['corpus_licence']))
            document.write('\n')
            offset += len(row['tokens'])
    write_json(folder / 'review.json', dict(packet_sha256=digest(packet), split=split, reviewer='',
                                           passages={row['id']: dict(source_reviewed=False, tokens={}) for row in rows}))


def checked_review(packet, path):
    review = read(path)
    if review['packet_sha256'] != digest(packet) or review['split'] not in LIMITS:
        raise ValueError('review packet or partition mismatch')
    return review


def reviewed_rows(packet, review):
    rows = {row['id']: row for row in packet['splits'][review['split']]}
    if not review['passages'].keys() <= rows.keys():
        raise ValueError('review contains an unknown passage or another partition')
    return rows


def collect(packet_path, annotated, sidecar, *, provisional=False):
    packet = read(packet_path)
    review = checked_review(packet_path, sidecar)
    rows = reviewed_rows(packet, review)
    labelled = read_conllu(annotated)
    if labelled.keys() != rows.keys():
        raise ValueError('CoNLL-U sentence IDs do not match the complete review partition')
    if not review['reviewer'].strip():
        raise ValueError('enter a reviewer identifier in the source review')
    for uid, row in rows.items():
        fields = labelled[uid]
        if [word for word, _ in fields] != forms(row):
            raise ValueError(f'{uid}: changed token forms or boundaries')
        entry = review['passages'].setdefault(uid, dict(source_reviewed=False, tokens={}))
        for index, (_, label) in enumerate(fields):
            if label == '_':
                continue
            if label not in UPOS:
                raise ValueError(f'{uid}: invalid UPOS {label}')
            record = entry['tokens'].setdefault(str(index), dict(components=None))
            if record.get('pos') not in (None, label):
                raise ValueError(f'{uid}: conflicting written POS in CoNLL-U and sidecar')
            record['pos'] = label
        for record in entry['tokens'].values():
            record.setdefault('pos', None)
            record.setdefault('components', None)
    if provisional:
        for entry in review['passages'].values():
            entry['source_reviewed'] = False
    review['passages'] = {uid: entry for uid, entry in review['passages'].items() if entry['tokens']}
    list(validate(packet, review, require_source_review=not provisional))
    return review


def component_annotation(record):
    if record.get('components') is None:
        return None
    return dict(pieces=record['components'], representative=record['representative'])


def compare(packet_path, left_path, right_path):
    packet = read(packet_path)
    left, right = (checked_review(packet_path, path) for path in (left_path, right_path))
    if left['split'] != right['split']:
        raise ValueError('compare reviews of the same partition')
    reviewers = [review['reviewer'].strip() for review in (left, right)]
    if not all(reviewers) or reviewers[0].casefold() == reviewers[1].casefold():
        raise ValueError('compare two distinct reviewer identifiers')
    rows = reviewed_rows(packet, left)
    counts, differences = Counter(), []
    for review in (left, right):
        list(validate(packet, review, require_source_review=False))
    for uid, row in rows.items():
        a, b = [review['passages'].get(uid, {}).get('tokens', {}) for review in (left, right)]
        for index in sorted(a.keys() | b.keys(), key=int):
            first, second = a.get(index, {}), b.get(index, {})
            for field, pair in (
                ('written', [first.get('pos'), second.get('pos')]),
                ('components', [component_annotation(first), component_annotation(second)]),
            ):
                if pair == [None, None]:
                    continue
                if pair[0] == pair[1]:
                    counts[f'{field}_agreed'] += 1
                else:
                    status = 'one_review' if None in pair else 'conflict'
                    counts[f'{field}_{status}'] += 1
                    differences.append(dict(id=uid, index=int(index), field=field,
                                            token=row['tokens'][int(index)], values=pair))
    return dict(packet_sha256=left['packet_sha256'], split=left['split'], reviewers=reviewers,
                counts=dict(counts), differences=differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    exporter = commands.add_parser('export')
    exporter.add_argument('packet', type=Path)
    exporter.add_argument('folder', type=Path)
    exporter.add_argument('--split', choices=LIMITS, required=True)
    collector = commands.add_parser('collect')
    comparison = commands.add_parser('compare')
    for command, args in ((collector, ('packet', 'conllu', 'sidecar', 'output')),
                          (comparison, ('packet', 'left', 'right', 'output'))):
        for arg in args:
            command.add_argument(arg, type=Path)
    collector.add_argument('--provisional', action='store_true',
                           help='Force all source review flags to false for draft annotations.')
    args = parser.parse_args()
    if args.command == 'export':
        export(args.packet, args.split, args.folder)
    elif args.command == 'collect':
        write_json(args.output, collect(args.packet, args.conllu, args.sidecar, provisional=args.provisional))
    else:
        write_json(args.output, compare(args.packet, args.left, args.right))


if __name__ == '__main__':
    main()
