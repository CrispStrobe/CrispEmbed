#!/usr/bin/env python3
"""Hosted-only authenticated Paddle constructor/census bootstrap; never forward."""
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import traceback
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
REVISION = '0736086f72f666350ebcdc0c3a504eeac89cdfad'
REPOSITORY = 'PaddlePaddle/PP-OCRv6_tiny_rec'
FILES = {
    'inference.json': (108959, 'b5b14770c7dcf092781e92f4278a2ae5f95048f08b4b8a04140e88cb2745f147'),
    'inference.pdiparams': (4420410, 'bb2f8f54d1e25f28c71b6fa4fe23f5940e159cae27fbee96155c99f822156e57'),
    'inference.yml': (55571, '66170210bad538e83fff3c4a3867e547d6bf20b50d64b20347c4b913f3034ea1'),
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def admit(env, head):
    expected = {'GITHUB_ACTIONS': 'true', 'RUNNER_ENVIRONMENT': 'github-hosted',
                'GITHUB_REPOSITORY': 'CrispStrobe/CrispEmbed',
                'GITHUB_EVENT_NAME': 'workflow_dispatch'}
    for key, value in expected.items():
        if env.get(key) != value:
            raise ValueError('Hosted admission rejected: ' + key)
    reviewed = env.get('PADDLE_REVIEWED_SHA', '')
    if not re.fullmatch('[0-9a-f]{40}', reviewed) or reviewed != head or env.get('GITHUB_SHA') != head:
        raise ValueError('Exact reviewed source SHA differs')
    if platform.system() != 'Linux' or platform.machine() != 'x86_64' or sys.version_info[:2] != (3, 11):
        raise ValueError('Requires Linux x86_64 Python 3.11')


def authenticate(path, size, sha):
    if Path(path).stat().st_size != size or digest(path) != sha:
        raise ValueError('Authenticated payload differs: ' + Path(path).name)


def fetch(url, path, size, sha):
    if not url.startswith(('https://files.pythonhosted.org/', 'https://huggingface.co/' + REPOSITORY + '/resolve/' + REVISION + '/')):
        raise ValueError('Unexpected payload URL')
    # No credentials are passed to either public origin or signed redirect.
    with urllib.request.urlopen(url, timeout=90) as response, Path(path).open('wb') as stream:
        count = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            count += len(chunk)
            if count > size:
                raise ValueError('Payload exceeds frozen size')
            stream.write(chunk)
    authenticate(path, size, sha)


def graph_manifest(data):
    graph = json.loads(data)
    if graph['base_code']['version'] != 3:
        raise ValueError('Unexpected PIR version')
    blocks = graph['program']['regions'][0]['blocks']
    if len(blocks) != 1:
        raise ValueError('Unexpected PIR blocks')
    ops = blocks[0]['ops']
    params = {}
    outputs = {}
    for op in ops:
        values = [op['O']] if isinstance(op.get('O'), dict) else op.get('O', [])
        for value in values:
            if value['%'] in outputs:
                raise ValueError('Duplicate SSA producer')
            outputs[value['%']] = (op, value)
        if op['#'] == 'p':
            name = op['A'][3]
            if name in params or len(values) != 1:
                raise ValueError('Duplicate or malformed parameter')
            typ = values[0]['TT']['D']
            if typ[0]['#'] != '0.t_f32':
                raise ValueError('Unexpected parameter dtype')
            params[name] = {'shape': typ[1], 'dtype': 'float32', 'ssa': values[0]['%']}
    if len(params) != 90:
        raise ValueError('Expected exactly 90 original serialized parameters')
    raw, raw_value = outputs[310]
    prob, prob_value = outputs[311]
    fetched, _ = outputs[312]
    def inputs(op):
        return [v['%'] for v in op['I']]
    def attrs(op):
        return {v['N']: v['AT']['D'] for v in op.get('A', [])}
    if (raw['#'] != '1.add' or inputs(raw) != [309, 1]
        or outputs[1][0]['A'][3] != 'linear_1.b_0'
        or prob['#'] != '1.softmax' or inputs(prob) != [310] or attrs(prob).get('axis') != 2
        or fetched['#'] != '1.fetch' or inputs(fetched) != [311]
        or raw_value['TT'] != prob_value['TT'] or raw_value['TT']['D'][1] != [-1, -1, 6906]):
        raise ValueError('Frozen raw-logit/softmax/fetch def-use differs')
    return {'parameters': params, 'parameter_count': 90, 'op_count': len(ops),
            'raw_logits_ssa': 310, 'probabilities_ssa': 311, 'fetch_ssa': 312,
            'softmax_axis': 2, 'same_weights_proven': False}


def main():
    report = {'schema': 1, 'status': 'failed', 'phase': 'admission', 'forward_count': 0,
              'same_weights_proven': False, 'output_neutrality_proven': False, 'phases': []}
    out = None
    try:
        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        admit(os.environ, head)
        out = Path(os.environ['RUNNER_TEMP']) / 'ppocr-paddle-bootstrap'
        out.mkdir(parents=True, exist_ok=True)
        report.update(source=head, source_tree=subprocess.check_output(['git', 'rev-parse', 'HEAD:src'], cwd=ROOT, text=True).strip(),
                      run_id=os.environ.get('GITHUB_RUN_ID'), python=sys.version, platform=platform.platform(),
                      runner_identity={key: os.environ.get(key) for key in ('ImageOS', 'ImageVersion', 'RUNNER_OS', 'RUNNER_ARCH', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'CUDA_VISIBLE_DEVICES')})
        def save():
            (out / 'status.json').write_text(json.dumps(report, indent=2) + '\n')
        def phase(name, command):
            report['phase'] = name
            save()
            with (out / (name + '.stdout')).open('wb') as stdout, (out / (name + '.stderr')).open('wb') as stderr:
                result = subprocess.run(command, cwd=ROOT, stdout=stdout, stderr=stderr, check=False)
            report['phases'].append({'phase': name, 'exit': result.returncode})
            save()
            if result.returncode:
                raise RuntimeError(name + ' exited ' + str(result.returncode))
        for name in ('ppocrv6_paddle_bootstrap.py', 'ppocrv6_paddle_census.py', 'ppocrv6_paddle_bootstrap.lock.json'):
            source = ROOT / 'tools/ci-heavy' / name
            (out / name).write_bytes(source.read_bytes())
        report['recipe_files'] = [{'filename': path.name, 'bytes': path.stat().st_size, 'sha256': digest(path)}
                                  for path in sorted(out.glob('ppocrv6_paddle_*'))]
        save()
        lock = json.loads((out / 'ppocrv6_paddle_bootstrap.lock.json').read_text())
        if lock['target'] != {'implementation': 'CPython', 'python': '3.11', 'platform': 'Linux', 'architecture': 'x86_64', 'extras': []} or len(lock['wheels']) != 15:
            raise ValueError('Unexpected dependency closure')
        scratch = Path(os.environ['RUNNER_TEMP']) / 'ppocr-paddle-bootstrap-scratch'
        scratch.mkdir(exist_ok=True)
        wheels = scratch / 'wheels'
        wheels.mkdir(exist_ok=True)
        report['phase'] = 'authenticate-wheels'
        save()
        requirements = []
        for row in lock['wheels']:
            filename = row['filename']
            if Path(filename).name != filename or not filename.endswith('.whl'):
                raise ValueError('Unsafe wheel filename')
            fetch(row['url'], wheels / filename, row['bytes'], row['sha256'])
            requirements.append(str(wheels / filename) + ' --hash=sha256:' + row['sha256'])
        requirement_path = scratch / 'requirements.txt'
        requirement_path.write_text('\n'.join(requirements) + '\n')
        phase('create-venv', [sys.executable, '-m', 'venv', str(scratch / 'venv')])
        python = str(scratch / 'venv/bin/python')
        phase('installer-identity', [python, '-m', 'pip', '--version'])
        phase('install', [python, '-m', 'pip', 'install', '--no-index', '--no-deps', '--require-hashes', '-r', str(requirement_path)])
        phase('pip-check', [python, '-m', 'pip', 'check'])
        phase('installed-packages', [python, '-m', 'pip', 'list', '--format=json'])
        model = scratch / 'official'
        model.mkdir(exist_ok=True)
        report['phase'] = 'authenticate-official-model'
        save()
        report['models'] = []
        for name, (size, sha) in FILES.items():
            fetch('https://huggingface.co/' + REPOSITORY + '/resolve/' + REVISION + '/' + name, model / name, size, sha)
            report['models'].append({'repository': REPOSITORY, 'revision': REVISION, 'filename': name, 'bytes': size, 'sha256': sha})
        manifest = graph_manifest((model / 'inference.json').read_bytes())
        (out / 'serialized-census.json').write_text(json.dumps(manifest, indent=2) + '\n')
        phase('paddle-constructor-census', [python, str(ROOT / 'tools/ci-heavy/ppocrv6_paddle_census.py'), str(model), str(out), head])
        for name, (size, sha) in FILES.items():
            authenticate(model / name, size, sha)
        report.update(status='passed', phase='constructor-census-complete')
    except BaseException as error:
        report['error'] = type(error).__name__ + ': ' + str(error)
        report['traceback'] = traceback.format_exc()
    finally:
        if out is not None:
            (out / 'status.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2))
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    sys.exit(main())
