#!/usr/bin/env python3
"""Closed independent Paddle reference: frozen arrays, weight ledger, six forwards."""
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from ppocrv6_paddle_bootstrap import ROOT, FILES, REPOSITORY, REVISION, admit, authenticate, digest, fetch

SOURCES = {
    'predict_rec.py': ('https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf/tools/infer/predict_rec.py', 38731, '3ad2fbb57772e51d68401ba17dc9d90da8f4642f4b230c97970a7abb2139cbd2'),
    'rec_postprocess.py': ('https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf/ppocr/postprocess/rec_postprocess.py', 58614, 'a5e5376514991656f7c7977f4a51ac61224ca6939f8ba41bc18e32ce9d15c872'),
}
SF_REV = '6f2d2d51b4b4226d7a2329a02f416f4994106f3a'
GG_REV = '048985e2a4d59ba3cb3387c7b6580a6e8d11886d'
PAYLOADS = {
    'model.safetensors': ('PaddlePaddle/PP-OCRv6_tiny_rec_safetensors', SF_REV, 4474264, 'cc3892aba0fbd89afbf6a76d8b7817bb58802668be7a1384ca761ce65612f3f7'),
    'config.json': ('PaddlePaddle/PP-OCRv6_tiny_rec_safetensors', SF_REV, 788, 'd8a130cc18e1833aa5f352e057b5cd0e254c46efc5709823f73d53a8b5a42969'),
    'PP-OCRv6_tiny_rec-f32.gguf': ('cstr/PP-OCRv6_tiny_rec-GGUF', GG_REV, 4573856, '68d4d3fca67b8b90d085baf4ba04a31332f8938360c8bd261355384bf3cdda04'),
}
LINE = 'tests/regression/images/ppocrv6_tiny_long_line.png'
LINE_SHA = 'ddeeae4067877a79a1c4eb3f860c6184c3619c89aaaa5f368a8f76c9433c4423'


def fetch_public(url, path, size, sha):
    import urllib.request
    if not url.startswith(('https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf/',
                           'https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_safetensors/resolve/' + SF_REV + '/',
                           'https://huggingface.co/cstr/PP-OCRv6_tiny_rec-GGUF/resolve/' + GG_REV + '/')):
        raise ValueError('Unapproved reference payload origin')
    with urllib.request.urlopen(url, timeout=90) as response, Path(path).open('wb') as stream:
        count = 0
        while chunk := response.read(1024 * 1024):
            count += len(chunk)
            if count > (size if size is not None else 1024 * 1024):
                raise ValueError('Reference payload exceeds frozen bound')
            stream.write(chunk)
    if digest(path) != sha or (size is not None and Path(path).stat().st_size != size):
        raise ValueError('Reference payload authentication failed: ' + Path(path).name)


def main():
    report = {'schema': 1, 'status': 'failed', 'phase': 'admission', 'trained_forward_count': 0}
    out = None
    try:
        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        admit(os.environ, head)
        out = Path(os.environ['RUNNER_TEMP']) / 'ppocr-paddle-reference'
        out.mkdir(exist_ok=True)
        scratch = Path(os.environ['RUNNER_TEMP']) / 'ppocr-paddle-reference-scratch'
        scratch.mkdir(exist_ok=True)
        def save():
            (out / 'status.json').write_text(json.dumps(report, indent=2) + '\n')
        def command(phase, argv, env=None):
            report['phase'] = phase
            save()
            with (out / (phase + '.stdout')).open('wb') as stdout, (out / (phase + '.stderr')).open('wb') as stderr:
                safe_env = {k: v for k, v in (os.environ if env is None else env).items() if k not in ('GH_TOKEN', 'GITHUB_TOKEN', 'HF_TOKEN')}
                result = subprocess.run(argv, cwd=ROOT, stdout=stdout, stderr=stderr, env=safe_env, check=False)
            report[phase + '_exit'] = result.returncode
            save()
            if result.returncode:
                raise RuntimeError(phase + ' exited ' + str(result.returncode))
        lock_path = ROOT / 'tools/ci-heavy/ppocrv6_paddle_reference.lock.json'
        lock = json.loads(lock_path.read_text())
        if len(lock['wheels']) != 19 or lock['target'] != {'implementation': 'CPython', 'python': '3.11', 'platform': 'Linux', 'architecture': 'x86_64', 'extras': []}:
            raise ValueError('Reference dependency closure differs')
        report.update(source=head, source_tree=subprocess.check_output(['git', 'rev-parse', 'HEAD:src'], cwd=ROOT, text=True).strip(),
                      run_id=os.environ.get('GITHUB_RUN_ID'), protocol='two arms; max six trained forwards; stop on first failed neutrality')
        recipes = sorted((ROOT / 'tools/ci-heavy').glob('ppocrv6_paddle_*'))
        for path in recipes:
            (out / path.name).write_bytes(path.read_bytes())
        report['recipe_files'] = [{'filename': p.name, 'bytes': p.stat().st_size, 'sha256': digest(p)} for p in recipes]
        (out / 'frozen-protocol.json').write_text(json.dumps({'source': head, 'official_repository': REPOSITORY, 'official_revision': REVISION,
            'official_files': FILES, 'additional_payloads': PAYLOADS, 'original_sources': SOURCES,
            'line': {'path': LINE, 'sha256': LINE_SHA}, 'stage_cosine_min': 0.999, 'logit_cosine_min': 0.9999,
            'exact_text': 'Die nächste Sitzung beginnt am Donnerstag um neun Uhr.', 'max_trained_forwards': 6,
            'profile': {'device': 'cpu', 'threads': 2, 'oneDNN': False, 'ir_optim': False},
            'runner': {k: os.environ.get(k) for k in ('ImageOS', 'ImageVersion', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}}, indent=2) + '\n')
        save()
        if digest(ROOT / LINE) != LINE_SHA:
            raise ValueError('Frozen line image differs')
        wheels = scratch / 'wheels'
        wheels.mkdir(exist_ok=True)
        report['phase'] = 'authenticate-wheels'
        save()
        requirements = []
        for row in lock['wheels']:
            if Path(row['filename']).name != row['filename'] or not row['filename'].endswith('.whl'):
                raise ValueError('Unsafe wheel path')
            fetch(row['url'], wheels / row['filename'], row['bytes'], row['sha256'])
            requirements.append(str(wheels / row['filename']) + ' --hash=sha256:' + row['sha256'])
        requirements_path = scratch / 'requirements.txt'
        requirements_path.write_text('\n'.join(requirements) + '\n')
        command('venv', [sys.executable, '-m', 'venv', str(scratch / 'venv')])
        python = str(scratch / 'venv/bin/python')
        command('installer', [python, '-m', 'pip', '--version'])
        command('install', [python, '-m', 'pip', 'install', '--no-index', '--no-deps', '--require-hashes', '-r', str(requirements_path)])
        command('pip-check', [python, '-m', 'pip', 'check'])
        command('inventory', [python, '-m', 'pip', 'list', '--format=json'])
        model = scratch / 'official'
        model.mkdir(exist_ok=True)
        report['phase'] = 'authenticate-inputs'
        save()
        for name, (size, sha) in FILES.items():
            fetch('https://huggingface.co/' + REPOSITORY + '/resolve/' + REVISION + '/' + name, model / name, size, sha)
        for name, (repo, rev, size, sha) in PAYLOADS.items():
            fetch_public('https://huggingface.co/' + repo + '/resolve/' + rev + '/' + name, scratch / name, size, sha)
        for name, (url, size, sha) in SOURCES.items():
            fetch_public(url, scratch / name, size, sha)
        from ppocrv6_paddle_archive import acquire
        archive = acquire(scratch / 'archive', os.environ['GH_TOKEN'], scratch)
        (out / 'archive-index.json').write_bytes(archive['index'].read_bytes())
        # Do not expose artifact-read credentials to Paddle/third-party imports.
        child_env = {k: v for k, v in os.environ.items() if k not in ('GH_TOKEN', 'GITHUB_TOKEN', 'HF_TOKEN')}
        command('reference', [python, str(ROOT / 'tools/ci-heavy/ppocrv6_paddle_reference_worker.py'), str(scratch), str(out), head], child_env)
        result = json.loads((out / 'reference-result.json').read_text())
        report.update(status=result['status'], phase='complete', trained_forward_count=result['trained_forward_count'])
    except BaseException as error:
        report.update(error=type(error).__name__ + ': ' + str(error), traceback=traceback.format_exc())
    finally:
        if out is not None:
            if (out / 'reference-result.json').is_file():
                report['trained_forward_count'] = json.loads((out / 'reference-result.json').read_text()).get('trained_forward_count', 0)
            (out / 'status.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2))
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    sys.exit(main())
