#!/usr/bin/env python3
"""Hosted-only authenticated array reuse; never restore or execute old natives."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import stat
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile

SOURCE = 'ef14de1adea11ed1b75b87a801eb0836a65b2c88'
RUN = 47040850801
ARTIFACT = 15688623089
ZIP_BYTES = 395271080
ZIP_SHA = '87a7fc13b74199e153053adb24cd013eb8ec9507712174746a59d9e6f4055df0'
REFERENCE = 'PP-OCRv6_tiny_rec-long-line-ref-20261203.gguf'
REFERENCE_SHA = 'd18093b9dbafc8101f4c98d3a45ad6dfbc4d3e9c4c673b54693f1cbfa7021a25'
LINE = 'Die nächste Sitzung beginnt am Donnerstag um neun Uhr.'
STAGES = {
    'scalar': {'ppocrv6.stem1_pre': 245376, 'ppocrv6.block0_cm1': 245376,
        'ppocrv6.stage4': 102240, 'ppocrv6.stage1': 122688, 'ppocrv6.stage2': 122688,
        'ppocrv6.head_norm2': 16960, 'ppocrv6.head_conv2_pre': 16960,
        'ppocrv6.head_input': 16960, 'ppocrv6.stem2': 122688, 'ppocrv6.block0_dw': 122688,
        'ppocrv6.stage3': 122688, 'ppocrv6.stem1': 245376, 'ppocrv6.head_conv1': 16960,
        'ppocrv6.input': 122688, 'ppocrv6.logits': 732036},
    'graph': {'ppocrv6.stem1_pre': 245376, 'ppocrv6.stage4': 102240,
        'ppocrv6.stage1': 122688, 'ppocrv6.stage2': 122688, 'ppocrv6.head_input': 16960,
        'ppocrv6.stem2': 122688, 'ppocrv6.stage3': 122688, 'ppocrv6.stem1': 245376,
        'ppocrv6.head_conv1': 16960, 'ppocrv6.input': 122688, 'ppocrv6.logits': 732036},
}
PANEL_INDEX = {
    'scalar': (979, 'b3170146f50fbde59c30a11a2248b19d5ebe9f682bcb053e9f761610ebeed45d'),
    'graph': (997, '2913e022bfedf862bdb83592836e0bfbdb4fb8c8b9ccf56e0d04d0388b44f34c'),
}


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def admission():
    for key, value in {'GITHUB_ACTIONS': 'true', 'RUNNER_ENVIRONMENT': 'github-hosted',
                       'GITHUB_REPOSITORY': 'CrispStrobe/CrispEmbed',
                       'GITHUB_EVENT_NAME': 'workflow_dispatch'}.items():
        if os.environ.get(key) != value:
            raise ValueError('Hosted archive admission rejected: ' + key)
    reviewed = os.environ.get('PADDLE_REVIEWED_SHA', '')
    if not re.fullmatch('[0-9a-f]{40}', reviewed) or reviewed != os.environ.get('GITHUB_SHA'):
        raise ValueError('Archive acquisition requires exact reviewed checkout SHA')
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parents[2], text=True).strip()
    if head != reviewed or platform.system() != 'Linux' or platform.machine() != 'x86_64' or sys.version_info[:2] != (3, 11):
        raise ValueError('Archive acquisition checkout/CPU/Python profile differs')


def verify_metadata(run, artifact):
    expected = {'id': RUN, 'head_sha': SOURCE, 'event': 'workflow_dispatch', 'run_attempt': 1,
        'status': 'completed', 'conclusion': 'failure',
        'path': '.github/workflows/ppocrv6-confidence.yml', 'workflow_id': 439183441}
    if not isinstance(run, dict) or any(run.get(k) != v for k, v in expected.items()):
        raise ValueError('Frozen producer identity differs')
    for name in ('repository', 'head_repository'):
        if not isinstance(run.get(name), dict) or run[name].get('full_name') != 'CrispStrobe/CrispEmbed':
            raise ValueError('Frozen producer repository differs')
    expected = {'id': ARTIFACT, 'name': 'ppocrv6-confidence-' + str(RUN),
        'size_in_bytes': ZIP_BYTES, 'digest': 'sha256:' + ZIP_SHA, 'expired': False}
    if not isinstance(artifact, dict) or any(artifact.get(k) != v for k, v in expected.items()):
        raise ValueError('Frozen artifact identity differs')
    producer = artifact.get('workflow_run', {})
    if not isinstance(producer, dict) or producer.get('id') != RUN or producer.get('head_sha') != SOURCE:
        raise ValueError('Frozen artifact producer differs')


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def signed_request(url):
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError('Expected separately signed HTTPS artifact service URL')
    return urllib.request.Request(url, headers={'Accept': 'application/octet-stream'})


def download(request, target):
    """Stream exact ZIP; GitHub Authorization never crosses its redirect."""
    try:
        try:
            response = urllib.request.build_opener(NoRedirect()).open(request, timeout=120)
        except urllib.error.HTTPError as error:
            if error.code not in (301, 302, 303, 307, 308) or not error.headers.get('Location'):
                raise
            response = urllib.request.build_opener(NoRedirect()).open(
                signed_request(error.headers['Location']), timeout=120)
        count = 0
        with response, Path(target).open('xb') as stream:
            while chunk := response.read(1024 * 1024):
                count += len(chunk)
                if count > ZIP_BYTES:
                    raise ValueError('Artifact exceeds frozen size')
                stream.write(chunk)
        if count != ZIP_BYTES or sha(target) != ZIP_SHA:
            raise ValueError('Frozen artifact ZIP bytes differ')
    except urllib.error.URLError:
        # Do not publish separately signed service URLs in exception logs.
        raise RuntimeError('Frozen artifact transport failed; no replacement admitted') from None


def extract_closed(archive, directory, specs):
    """Only exact selected regular members; specs maps name to size/hash limits."""
    infos = archive.infolist()
    names = [entry.filename for entry in infos]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate ZIP member')
    by_name = {entry.filename: entry for entry in infos}
    if not set(specs) <= set(by_name):
        raise ValueError('Missing selected ZIP member')
    records = {}
    for name, spec in specs.items():
        info = by_name[name]
        path = PurePosixPath(name)
        mode = info.external_attr >> 16
        if (path.is_absolute() or '..' in path.parts or str(path) != name or '\\' in name
                or info.is_dir() or stat.S_IFMT(mode) not in (0, stat.S_IFREG)
                or info.flag_bits & 1 or info.file_size > spec['max_bytes']
                or ('bytes' in spec and info.file_size != spec['bytes'])):
            raise ValueError('Unsafe or wrong-sized selected ZIP member: ' + name)
        target = Path(directory) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        count, digest = 0, hashlib.sha256()
        with archive.open(info) as source, target.open('xb') as destination:
            while chunk := source.read(1024 * 1024):
                count += len(chunk)
                if count > spec['max_bytes']:
                    raise ValueError('Selected ZIP payload exceeds bound')
                digest.update(chunk)
                destination.write(chunk)
        if count != info.file_size or ('sha256' in spec and digest.hexdigest() != spec['sha256']):
            raise ValueError('Selected ZIP member bytes differ: ' + name)
        records[name] = {'bytes': count, 'sha256': digest.hexdigest()}
    return records


def specifications():
    specs = {'protocol.json': {'max_bytes': 1024 * 1024},
             REFERENCE: {'max_bytes': 9989280, 'bytes': 9989280, 'sha256': REFERENCE_SHA}}
    for arm, stages in STAGES.items():
        for stage, count in stages.items():
            name = 'caller-000000.logits' if stage == 'ppocrv6.logits' else stage
            specs[f'{arm}-on-panels/{name}.f32'] = {'bytes': count * 4, 'max_bytes': count * 4}
        for name in ('panels.tsv', 'caller-000000.decisions.tsv'):
            specs[f'{arm}-on-panels/{name}'] = {'max_bytes': 65536}
        size, digest = PANEL_INDEX[arm]
        specs[arm + '-panel-index.json'] = {'bytes': size, 'max_bytes': size, 'sha256': digest}
        specs[arm + '-on.stdout'] = {'max_bytes': 65536}
    return specs


def validate_selected(directory, records):
    directory = Path(directory)
    protocol = json.loads((directory / 'protocol.json').read_text())
    if (protocol.get('candidate') != SOURCE or protocol.get('baseline') != '9d7379e6c4c982c833f1e6e388e0eeaa337ba1ea'
            or protocol.get('reference_verified', {}).get('sha256') != REFERENCE_SHA):
        raise ValueError('Archived protocol source/reference differs')
    arms = {}
    for arm, stages in STAGES.items():
        panel = directory / (arm + '-on-panels')
        index = json.loads((directory / (arm + '-panel-index.json')).read_text())
        if set(index) != {'original', 'off', 'on'} or any(len(index[k]) != 1 for k in index):
            raise ValueError('Incomplete archived original/OFF/ON panel index')
        row = index['on'][0]
        if index['original'] != index['off'] or index['off'] != index['on']:
            raise ValueError('Archived panel neutrality differs')
        branch = 'scalar' if arm == 'scalar' else 'single-graph'
        if (row['caller_index'] != 0 or row['tokens'] != 106 or row['classes'] != 6906
                or row['branch'] != branch or row['bytes'] != 732036 * 4):
            raise ValueError('Archived caller/layout metadata differs')
        relative = arm + '-on-panels/'
        if (records[relative + 'caller-000000.logits.f32']['sha256'] != row['sha256']
                or records[relative + 'caller-000000.decisions.tsv']['sha256'] != row['decisions_sha256']
                or (panel / 'panels.tsv').read_text() != f'0\t{branch}\t106\t6906\n'):
            raise ValueError('Archived logits/decision/index bytes differ')
        decisions = [list(map(int, line.split('\t'))) for line in (panel / 'caller-000000.decisions.tsv').read_text().splitlines()]
        if (len(decisions) != 106 or any(len(r) != 3 or r[0] != i or not 0 <= r[1] < 6906 or r[2] not in (0, 1)
                                         for i, r in enumerate(decisions))):
            raise ValueError('Incomplete archived decoder decisions')
        output = directory / (arm + '-on.stdout')
        text_rows = [line[5:] for line in output.read_text().splitlines() if line.startswith('TEXT ')]
        if len(text_rows) != 1 or bytes.fromhex(text_rows[0]).decode() != LINE:
            raise ValueError('Archived decoded line differs')
        actual = {name: panel / (('caller-000000.logits' if name == 'ppocrv6.logits' else name) + '.f32') for name in stages}
        arms[arm] = {'directory': panel, 'stages': actual, 'logits': actual['ppocrv6.logits'],
                     'decisions': panel / 'caller-000000.decisions.tsv', 'panels': panel / 'panels.tsv', 'output': output}
    return arms


def acquire(destination, token, scratch):
    admission()  # No API request, artifact transfer or output before host guard.
    if not token:
        raise ValueError('Exact archived-array acquisition requires read-only Actions token')
    destination, scratch = Path(destination), Path(scratch)
    destination.mkdir(parents=True, exist_ok=False)
    api_root = 'https://api.github.com/repos/CrispStrobe/CrispEmbed/actions/'
    def request(path):
        return urllib.request.Request(api_root + path, headers={
            'Authorization': 'Bearer ' + token, 'Accept': 'application/vnd.github+json'})
    def metadata(path):
        with urllib.request.build_opener(NoRedirect()).open(request(path), timeout=60) as response:
            data = response.read(1024 * 1024 + 1)
        if len(data) > 1024 * 1024:
            raise ValueError('Oversized artifact metadata')
        return json.loads(data)
    run = metadata('runs/' + str(RUN))
    artifact = metadata('artifacts/' + str(ARTIFACT))
    verify_metadata(run, artifact)
    zip_path = scratch / 'authenticated-ef14-arrays.zip'
    try:
        download(request('artifacts/' + str(ARTIFACT) + '/zip'), zip_path)
        with zipfile.ZipFile(zip_path) as archive:
            records = extract_closed(archive, destination, specifications())
        arms = validate_selected(destination, records)
        index = {'schema': 1, 'source': SOURCE, 'run_id': RUN, 'artifact_id': ARTIFACT,
                 'zip_bytes': ZIP_BYTES, 'zip_sha256': ZIP_SHA, 'members': records,
                 'native_executables_extracted': False, 'native_forward_count': 0,
                 'semantic_stage_counts': {arm: len(stages) for arm, stages in STAGES.items()}}
        (destination / 'archive-index.json').write_text(json.dumps(index, indent=2) + '\n')
        return {'producer': index, 'members': records, 'arms': arms,
                'protocol': destination / 'protocol.json', 'reference': destination / REFERENCE,
                'index': destination / 'archive-index.json'}
    finally:
        # Only this task-owned transient compressed bundle; no source/model cleanup.
        if zip_path.exists():
            zip_path.unlink()
