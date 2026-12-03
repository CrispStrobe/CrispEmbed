#!/usr/bin/env python3
"""Closed-host confidence parity consumer; full F32 panels stay in artifacts."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import types

DECODER_SHA = 'a5e5376514991656f7c7977f4a51ac61224ca6939f8ba41bc18e32ce9d15c872'
DICTIONARY_SHA = '66170210bad538e83fff3c4a3867e547d6bf20b50d64b20347c4b913f3034ea1'
MAX_SCORE_ABSOLUTE_ERROR = 1e-6


def require_hosted():
    if (os.environ.get('GITHUB_ACTIONS') != 'true'
        or os.environ.get('RUNNER_ENVIRONMENT') != 'github-hosted'
        or os.environ.get('GITHUB_REPOSITORY') != 'CrispStrobe/CrispEmbed'):
        raise RuntimeError('PP-OCR confidence comparison requires exact GitHub-hosted admission')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_output(data):
    """Only the declared new score can differ; preserve all other bytes."""
    lines = []
    mean_rows = 0
    for row in data.splitlines(keepends=True):
        if row.startswith(b'CTC_MEAN '):
            mean_rows += 1
            if mean_rows > 1 or len(row.split()) != 2:
                raise ValueError('Duplicate or malformed CTC_MEAN rows')
            try:
                float(row.split()[1])
            except ValueError as error:
                raise ValueError('Malformed CTC_MEAN value') from error
            continue
        if row.startswith(b'REGION '):
            fields = row.rstrip(b'\n').split(b' ')
            if len(fields) != 9:
                raise ValueError('Malformed region output')
            fields[7] = b'-1'
            row = b' '.join(fields) + b'\n'
        lines.append(row)
    return b''.join(lines)


def neutral(original, off, on):
    expected_means = 0 if any(row.startswith(b'REGION ') for row in original.splitlines()) else 1
    if (any(row.startswith(b'CTC_MEAN') for row in original.splitlines() + off.splitlines())
        or sum(row.startswith(b'CTC_MEAN ') for row in on.splitlines()) != expected_means):
        raise ValueError('Unexpected or missing CTC_MEAN row inventory')
    if original != off or normalized_output(original) != normalized_output(on):
        raise ValueError('Original/new OFF/ON output differs outside rec_confidence')


def inventory(folder, count):
    folder = Path(folder)
    panels = []
    for line in (folder / 'panels.tsv').read_text().splitlines():
        caller, branch, tokens, classes = line.split('\t')
        caller, tokens, classes = int(caller), int(tokens), int(classes)
        if caller < 0 or tokens <= 0 or classes <= 1 or branch not in ('scalar', 'svtr', 'single-graph', 'fused-graph'):
            raise ValueError('Invalid panel metadata')
        path = folder / f'caller-{caller:06d}.logits.f32'
        decisions = folder / f'caller-{caller:06d}.decisions.tsv'
        if path.is_symlink() or decisions.is_symlink() or path.stat().st_size != tokens * classes * 4:
            raise ValueError('Incomplete/unsafe panel')
        rows = []
        for row in decisions.read_text().splitlines():
            fields = row.split('\t')
            if len(fields) != 3:
                raise ValueError('Malformed decision row: expected timestep, ID, emitted')
            try:
                values = list(map(int, fields))
            except ValueError as error:
                raise ValueError('Malformed decision row: noninteger value') from error
            if values[1] < 0 or values[1] >= classes or values[2] not in (0, 1):
                raise ValueError('Malformed decision ID/selection')
            rows.append(values)
        if len(rows) != tokens or [r[0] for r in rows] != list(range(tokens)):
            raise ValueError('Incomplete or repeated timestep inventory')
        panels.append({'caller_index': caller, 'branch': branch, 'tokens': tokens, 'classes': classes,
                       'bytes': path.stat().st_size, 'sha256': sha(path),
                       'decisions_sha256': sha(decisions), 'decisions': rows, 'path': path})
    indices = sorted(p['caller_index'] for p in panels)
    if indices != list(range(count)):
        raise ValueError('Expected exactly one complete panel for each returned region')
    if len(list(folder.glob('caller-*.logits.f32'))) != count or len(list(folder.glob('caller-*.decisions.tsv'))) != count:
        raise ValueError('Unindexed/duplicate caller payload')
    return sorted(panels, key=lambda p: p['caller_index'])


def stage_inventory(folder, caller_logits, expected_keys):
    paths = {p.stem: p for p in Path(folder).glob('ppocrv6.*.f32')}
    paths['ppocrv6.logits'] = Path(caller_logits)
    expected = set(expected_keys)
    if set(paths) != expected:
        raise ValueError('Frozen line stage inventory differs; missing=' + str(sorted(expected - set(paths)))
                         + ' unexpected=' + str(sorted(set(paths) - expected)))
    if any(not p.is_file() for p in paths.values()):
        raise ValueError('Frozen line stage file missing')
    return paths


def main():
    require_hosted()  # Must precede numerical imports or output side effects.
    import numpy as np
    import yaml
    parser = argparse.ArgumentParser()
    for name in ('original', 'off', 'on', 'panels', 'decoder', 'dictionary', 'array_reader', 'output'):
        parser.add_argument('--' + name.replace('_', '-'), type=Path, required=True)
    parser.add_argument('--regions', type=int, required=True)
    args = parser.parse_args()
    raw_original, raw_off, raw_on = [p.read_bytes() for p in (args.original, args.off, args.on)]
    neutral(raw_original, raw_off, raw_on)  # No trace interpretation before this.
    panels = inventory(args.panels, args.regions)
    if sha(args.decoder) != DECODER_SHA or sha(args.dictionary) != DICTIONARY_SHA:
        raise ValueError('Original decoder/dictionary identity differs')
    tree = ast.parse(args.decoder.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in ('BaseRecLabelDecode', 'CTCLabelDecode')]
    if len(nodes) != 2:
        raise ValueError('Original class inventory differs')
    namespace = {'np': np, 'os': os, 're': re, 'paddle': types.SimpleNamespace(Tensor=type('UnusedPaddleTensor', (), {}))}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(args.decoder), 'exec'), namespace)
    dictionary = yaml.safe_load(args.dictionary.read_text())['PostProcess']['character_dict']
    dict_path = args.output.with_suffix('.dictionary.txt')
    dict_path.write_text('\n'.join(map(str, dictionary)) + '\n')
    decoder = namespace['CTCLabelDecode'](character_dict_path=str(dict_path), use_space_char=True)
    region_rows = [r.split(maxsplit=8) for r in raw_on.decode().splitlines() if r.startswith('REGION ')]
    if region_rows:
        if len(region_rows) != args.regions:
            raise ValueError('Returned region count differs')
        reported = [(bytes.fromhex(r[8]).decode(), float(r[7])) for r in region_rows]
    else:
        lines = raw_on.decode().splitlines()
        text = bytes.fromhex(next(r[5:] for r in lines if r.startswith('TEXT '))).decode()
        reported = [(text, float(next(r[9:] for r in lines if r.startswith('CTC_MEAN '))))]
        if args.regions != 1:
            raise ValueError('Missing returned regions')
    records = []
    for panel, (text, mean) in zip(panels, reported):
        values = np.fromfile(panel['path'], dtype='<f4').reshape(panel['tokens'], panel['classes'])
        if not np.isfinite(values).all() or panel['classes'] != len(decoder.character):
            raise ValueError('Nonfinite or unsupported logits')
        exp = np.exp(values - values.max(axis=1, keepdims=True))
        probabilities = exp / exp.sum(axis=1, keepdims=True)
        original_text, original_mean = decoder(probabilities[None, :, :])[0]
        ids = probabilities.argmax(axis=1)
        selected = np.ones(ids.size, dtype=bool)
        selected[1:] = ids[1:] != ids[:-1]
        selected &= ids != 0
        actual = np.asarray(panel['decisions'], dtype=np.int64)
        if not np.array_equal(actual[:, 1], ids) or not np.array_equal(actual[:, 2], selected):
            raise ValueError('Actual native timestep/ID/selection inventory differs')
        reference_probabilities = probabilities[np.arange(ids.size), ids][selected]
        reader = subprocess.run([str(args.array_reader), '--array', str(panel['path']), str(panel['classes']),
                                 str(panel['classes'] - 1)], capture_output=True, text=True, check=True)
        rows = reader.stdout.splitlines()
        array_mean = float(rows[0].split()[1])
        array_ids = [int(r.split()[1]) for r in rows[1:]]
        array_probs = np.asarray([float(r.split()[2]) for r in rows[1:]], dtype=np.float64)
        if array_ids != ids[selected].tolist() or array_probs.shape != reference_probabilities.shape:
            raise ValueError('C++ array observer retained IDs differ')
        errors = abs(array_probs - reference_probabilities.astype(np.float64))
        maximum_emission = float(errors.max()) if errors.size else 0.0
        error = abs(mean - float(original_mean))
        if (text != original_text or not np.isfinite(mean) or error > MAX_SCORE_ABSOLUTE_ERROR
            or abs(array_mean - float(original_mean)) > MAX_SCORE_ABSOLUTE_ERROR
            or maximum_emission > MAX_SCORE_ABSOLUTE_ERROR):
            raise ValueError('Same-logit original CTC text/probability gate failed')
        record = {k: v for k, v in panel.items() if k not in ('path', 'decisions')}
        record.update({'text': text, 'native_mean': mean, 'original_mean': float(original_mean),
                       'score_absolute_error': error, 'emission_max_absolute_error': maximum_emission,
                       'emission_MAE': float(errors.mean()) if errors.size else 0.0,
                       'retained_timesteps': np.flatnonzero(selected).tolist(), 'retained_ids': ids[selected].tolist()})
        records.append(record)
    report = {'schema': 'crispembed.ppocrv6.same-logit-confidence.v1', 'status': 'pass',
              'budget_each_score_max_absolute': MAX_SCORE_ABSOLUTE_ERROR,
              'budget_each_emission_max_absolute': MAX_SCORE_ABSOLUTE_ERROR,
              'neutrality': True, 'records': records,
              'score_max_absolute_error': max(r['score_absolute_error'] for r in records),
              'score_MAE': sum(r['score_absolute_error'] for r in records) / len(records),
              'calibration_claim': False}
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
