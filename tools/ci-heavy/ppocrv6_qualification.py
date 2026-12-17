#!/usr/bin/env python3
"""Frozen portable CPU PP-OCRv6 stage, page and confidence-provenance qualification.

Heavy execution is hosted only. Original corpus/scorers and production sources
are never rewritten. The corrected activation archive is a new, declared source
reference; historical archives are retained as historical evidence.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import types
import urllib.request
import urllib.error
import urllib.parse
import zipfile
import io

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ['HEAVY_OUT'])
SCRATCH = Path(os.environ['HEAVY_SCRATCH'])
MODELS = {
    'source': ['PaddlePaddle/PP-OCRv6_tiny_rec_safetensors', '6f2d2d51b4b4226d7a2329a02f416f4994106f3a', {
        'model.safetensors': 'cc3892aba0fbd89afbf6a76d8b7817bb58802668be7a1384ca761ce65612f3f7',
        'config.json': 'd8a130cc18e1833aa5f352e057b5cd0e254c46efc5709823f73d53a8b5a42969',
        'inference.yml': '66170210bad538e83fff3c4a3867e547d6bf20b50d64b20347c4b913f3034ea1'}],
    'recognizer': ['cstr/PP-OCRv6_tiny_rec-GGUF', '048985e2a4d59ba3cb3387c7b6580a6e8d11886d', {
        'PP-OCRv6_tiny_rec-f32.gguf': '68d4d3fca67b8b90d085baf4ba04a31332f8938360c8bd261355384bf3cdda04',
        'PP-OCRv6_tiny_rec-q8-head.gguf': '4a1243c4fe48a24153163f30c087c74c8bccba8b77df2bbf2b8c0783e48c6377'}],
    'detector': ['cstr/PP-OCRv6-tiny-det-GGUF', 'ea48411f2f3ee9fc72578ddfebec57515a587ed1', {
        'PP-OCRv6_tiny_det-f16.gguf': '3b165a16a33b05521a6b374837dad9beff5e8e89164e700b9abe187f9923de50'}],
}
PADDLE_REV = 'dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf'
POSTPROCESS_URL = f'https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/{PADDLE_REV}/ppocr/postprocess/rec_postprocess.py'
LINE = 'Die nächste Sitzung beginnt am Donnerstag um neun Uhr.'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def command(name, argv, env=None):
    result = subprocess.run(list(map(str, argv)), cwd=ROOT, env=env, capture_output=True)
    (OUT / (name + '.stdout')).write_bytes(result.stdout)
    (OUT / (name + '.stderr')).write_bytes(result.stderr)
    save(name + '.status.json', {'argv': list(map(str, argv)), 'returncode': result.returncode})
    return result


def require_command(name, argv, env=None):
    result = command(name, argv, env)
    if result.returncode:
        raise RuntimeError(f'{name} failed: exit {result.returncode}; original output retained')
    return result


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j-1] + (x != y)))
        row = nxt
    return row[-1]


def normalized(text):
    return ' '.join(text.casefold().split())


def text_metrics(actual, expected):
    a, b = normalized(actual), normalized(expected)
    return {'exact': actual == expected, 'cer': edit_distance(a, b) / max(1, len(b)),
            'wer': edit_distance(a.split(), b.split()) / max(1, len(b.split()))}


def decode_stdout(result):
    rows = result.stdout.decode().splitlines()
    return bytes.fromhex(next(x[5:] for x in rows if x.startswith('TEXT '))).decode()


class NoArtifactRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def signed_artifact_request(location):
    parsed = urllib.parse.urlsplit(location)
    if parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError('Artifact redirect must be an HTTPS service URL without userinfo')
    # Never carry GitHub Authorization onto the separately signed blob request.
    return urllib.request.Request(location, headers={'Accept': 'application/octet-stream'})


def fetch_artifact(request):
    try:
        with urllib.request.build_opener(NoArtifactRedirect()).open(request, timeout=120) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        if error.code not in (301, 302, 303, 307, 308) or not error.headers.get('Location'):
            raise
        with urllib.request.urlopen(signed_artifact_request(error.headers['Location']), timeout=120) as response:
            return response.read()


def main():
    if (os.environ.get('GITHUB_ACTIONS') != 'true'
        or os.environ.get('RUNNER_ENVIRONMENT') != 'github-hosted'
        or os.environ.get('GITHUB_REPOSITORY') != 'CrispStrobe/CrispEmbed'):
        raise RuntimeError('PP-OCRv6 qualification requires CrispStrobe/CrispEmbed GitHub-hosted Actions')
    import numpy as np
    from PIL import Image
    import gguf
    import yaml
    OUT.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    report = {'schema': 'crispembed.ppocrv6.qualification.v1', 'status': 'in_progress',
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'models': MODELS, 'build_profile': 'Release portable AVX2, BLAS/OpenMP/Metal/Vulkan/CUDA off; threads2',
        'budgets': {'existing_stage_cosine_min': 0.999, 'existing_graph_gold_logits_cosine_min': 0.9999,
                    'generated_long_line_exact': True, 'full_page_normalized_CER_max': 0.1},
        'limits': ['Torch dumper mirrors pinned official safetensor/config equations; it is not an independent full Paddle-backbone execution.',
                   'Original Paddle CTC decoder classes execute unchanged on observed probability inputs.',
                   'Production recognition confidence is unavailable (-1); detector score is not a recognition/calibration claim.',
                   'CPU only; no new Vulkan, mobile, broad-language or confidence-calibration qualification.'],
        'line': {}, 'pages': {}, 'failures': [],
        'geometry': {'source_reference_width': 852, 'line_diagnostic_width_bucket': 0,
                     'full_page_width_bucket': 'unchanged production default64'}}
    try:
        control = signed_artifact_request('https://example.invalid/artifact?signature=synthetic')
        if control.get_header('Authorization') is not None: raise ValueError('Cross-host Authorization leak')
        rejected_http = False
        try: signed_artifact_request('http://example.invalid/artifact')
        except ValueError: rejected_http = True
        if not rejected_http: raise ValueError('Unsigned transport accepted')
        report['transport_controls'] = {'signed_request_has_authorization': False, 'plain_http_rejected': True}
        for label, (repo, revision, files) in MODELS.items():
            folder = SCRATCH / label
            folder.mkdir(exist_ok=True)
            for filename, digest in files.items():
                target = folder / filename
                url = f'https://huggingface.co/{repo}/resolve/{revision}/{filename}'
                with urllib.request.urlopen(url, timeout=120) as src, target.open('wb') as dst:
                    while chunk := src.read(1024 * 1024): dst.write(chunk)
                if sha(target) != digest: raise ValueError('Frozen input hash differs: ' + filename)
        line_image = ROOT / 'tests/regression/images/ppocrv6_tiny_long_line.png'
        pages = SCRATCH / 'pages'
        pages.mkdir()
        image = Image.open(line_image).convert('RGB')
        page = Image.new('RGB', (image.width + 80, 3 * (image.height + 40) + 40), 'white')
        for i in range(3): page.paste(image, (40, 40 + i * (image.height + 40)))
        page.save(pages / 'authored-three-lines.png')
        gold = json.loads((ROOT / 'tests/regression/images/cc0/ground_truth.json').read_text())
        receipt = next(r for r in gold['records'] if r['file'] == 'commons_example_receipt.png')
        cases = {'authored-three-lines': (pages / 'authored-three-lines.png', '\n'.join([LINE] * 3)),
                 'commons-example-receipt': (ROOT / 'tests/regression/images/cc0/commons_example_receipt.png', receipt['text'])}
        report['input_manifest'] = {'line': {'path': str(line_image.relative_to(ROOT)), 'sha256': sha(line_image), 'expected': LINE},
            'pages': {k: {'sha256': sha(p), 'expected': text, 'CER_max': 0.1} for k, (p, text) in cases.items()}}
        report['source_files'] = {name: sha(ROOT / name) for name in ['src/ppocrv6_ocr.cpp', 'src/ocr_orchestrator.cpp',
            'tools/dump_ppocrv6_reference.py', 'models/convert-ppocrv6-to-gguf.py', 'tests/ppocrv6_qualification.cpp',
            'tools/ci-heavy/ppocrv6_capture_overlay.py']}
        # Freeze the protocol and all gold/source identities before native/model output.
        save('protocol.json', report)
        archive = OUT / 'tiny-corrected-reference.gguf'
        # Initial source generation completed before a driver include-path
        # build failure. Reuse its exact bytes; do not rerun the model reference.
        retained = {'run_id': 47003895940, 'artifact_id': 15670339015,
            'zip_sha256': '37bdf2b584414fbe3f285a86bef774e4c6e11f230c8eb7c68a15e1c98c7d1afb',
            'reference_sha256': 'd18093b9dbafc8101f4c98d3a45ad6dfbc4d3e9c4c673b54693f1cbfa7021a25',
            'reference_bytes': 9989280}
        token = os.environ.get('GH_TOKEN')
        if not token: raise ValueError('Read-only Actions token required for retained reference')
        req = urllib.request.Request('https://api.github.com/repos/CrispStrobe/CrispEmbed/actions/artifacts/15670339015/zip',
            headers={'Authorization': 'Bearer ' + token, 'Accept': 'application/vnd.github+json'})
        payload = fetch_artifact(req)
        if hashlib.sha256(payload).hexdigest() != retained['zip_sha256']: raise ValueError('Retained ZIP hash differs')
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            data = z.read('tiny-corrected-reference.gguf')
        if len(data) != retained['reference_bytes'] or hashlib.sha256(data).hexdigest() != retained['reference_sha256']:
            raise ValueError('Retained activation bytes differ')
        archive.write_bytes(data)
        report['retained_reference_producer'] = retained
        report['corrected_reference'] = {'sha256': sha(archive), 'bytes': archive.stat().st_size,
            'stride_source': 'backbone_config.block_configs: stages2/3 first blocks use [2,1]'}
        reader = gguf.GGUFReader(str(archive))
        reference = {t.name: np.array(t.data, dtype=np.float32).reshape(-1) for t in reader.tensors}
        if 'ppocrv6.stage4' not in reference or 'ppocrv6.logits' not in reference: raise ValueError('Incomplete regenerated reference')
        build = SCRATCH / 'build'
        require_command('configure', ['cmake', '-S', ROOT, '-B', build, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
            '-DGGML_NATIVE=OFF', '-DCRISPEMBED_NATIVE=OFF', '-DGGML_BLAS=OFF', '-DGGML_OPENMP=OFF',
            '-DGGML_CUDA=OFF', '-DGGML_METAL=OFF', '-DGGML_VULKAN=OFF', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
            '-DCRISPEMBED_BUILD_PPOCRV6_QUALIFICATION=ON'])
        require_command('build', ['cmake', '--build', build, '--target', 'ppocrv6-qualification', 'ppocrv6-qualification-observed', '-j2'])
        (OUT / 'compile_commands.json').write_bytes((build / 'compile_commands.json').read_bytes())
        (OUT / 'CMakeCache.txt').write_bytes((build / 'CMakeCache.txt').read_bytes())
        binaries = {name: {'sha256': sha(build / name), 'bytes': (build / name).stat().st_size}
                    for name in ['ppocrv6-qualification', 'ppocrv6-qualification-observed']}
        report['binaries'] = binaries
        base = dict(os.environ, LD_LIBRARY_PATH=str(build), CRISPEMBED_PPOCRV6_FORCE_CPU='1',
            CRISPEMBED_PPOCRV6_DET_GPU='0', CRISPEMBED_PPOCRV6_DET_GPU_LOAD='0', OMP_NUM_THREADS='2')
        for key in ['CRISPEMBED_DIFF_DUMP_DIR', 'PPOCRV6_REF', 'CRISPEMBED_DIFF_COS_THRESHOLD']:
            base.pop(key, None)
        rec = SCRATCH / 'recognizer/PP-OCRv6_tiny_rec-f32.gguf'
        upstream_text = urllib.request.urlopen(POSTPROCESS_URL, timeout=60).read().decode()
        (OUT / 'original-ctc-source.py').write_text(upstream_text)
        # Execute the two unmodified upstream decoder classes; avoid unrelated
        # postprocessors and Paddle imports when the supplied inputs are NumPy.
        tree = ast.parse(upstream_text)
        classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in ['BaseRecLabelDecode', 'CTCLabelDecode']]
        if len(classes) != 2: raise ValueError('Original CTC class inventory differs')
        namespace = {'np': np, 'os': os, 're': re, 'paddle': types.SimpleNamespace(Tensor=type('UnusedPaddleTensor', (), {}))}
        exec(compile(ast.Module(body=classes, type_ignores=[]), POSTPROCESS_URL, 'exec'), namespace)
        dictionary = yaml.safe_load((SCRATCH / 'source/inference.yml').read_text())['PostProcess']['character_dict']
        dictionary_path = SCRATCH / 'ctc-dictionary.txt'
        dictionary_path.write_text('\n'.join(map(str, dictionary)) + '\n')
        decoder = namespace['CTCLabelDecode'](character_dict_path=str(dictionary_path), use_space_char=True)
        report['original_ctc'] = {'url': POSTPROCESS_URL, 'sha256': hashlib.sha256(upstream_text.encode()).hexdigest(),
            'classes': ['BaseRecLabelDecode', 'CTCLabelDecode'], 'dictionary_classes': len(decoder.character)}
        def probabilities(flat):
            logits = flat.reshape(1, -1, len(decoder.character)).astype(np.float32)
            ex = np.exp(logits - logits.max(axis=2, keepdims=True))
            return ex / ex.sum(axis=2, keepdims=True)
        reference_decoded = decoder(probabilities(reference['ppocrv6.logits']))[0]
        report['line']['reference_ctc'] = {'text': reference_decoded[0], 'confidence': float(reference_decoded[1])}
        for arm, switches in {'scalar': {'CRISPEMBED_PPOCRV6_GRAPH': '0'},
            'graph': {'CRISPEMBED_PPOCRV6_GRAPH': '1', 'CRISPEMBED_PPOCRV6_GRAPH_ACCEPT': '1',
                'CRISPEMBED_PPOCRV6_GRAPH_DEBUG': '1', 'CRISPEMBED_PPOCRV6_BATCH_GRAPH': '1'}}.items():
            env = dict(base, PPOCRV6_REF=str(archive), CRISPEMBED_PPOCRV6_WIDTH_BUCKET='0', **switches)
            a = require_command(arm + '-original', [build / 'ppocrv6-qualification', 'line', rec, line_image], env)
            b = require_command(arm + '-observer-off', [build / 'ppocrv6-qualification-observed', 'line', rec, line_image], env)
            dump = OUT / (arm + '-arrays'); dump.mkdir()
            c = require_command(arm + '-observer-on', [build / 'ppocrv6-qualification-observed', 'line', rec, line_image],
                dict(env, CRISPEMBED_DIFF_DUMP_DIR=str(dump)))
            default_env = dict(env)
            default_env.pop('CRISPEMBED_PPOCRV6_GRAPH_DEBUG', None)
            default_control = require_command(arm + '-debug-off-control', [build / 'ppocrv6-qualification', 'line', rec, line_image], default_env)
            if default_control.stdout != a.stdout: raise ValueError('Debug stage capture changes decoded output')
            # Timing lines are incidental; retain every existing diff report exactly.
            reports = lambda p: [x for x in p.stderr.decode().splitlines() if '[ppocrv6-diff]' in x or '[ppocrv6-graph-diff]' in x]
            neutral = a.stdout == b.stdout == c.stdout and reports(a) == reports(b) == reports(c)
            if not neutral: raise ValueError('Original/observer OFF/ON output or existing diff neutrality failed')
            values = {p.stem: np.fromfile(p, dtype='<f4') for p in dump.glob('*.f32')}
            if 'ppocrv6.logits' not in values: raise ValueError('Native logits not captured')
            metrics = {}
            for name, actual in values.items():
                if name not in reference: continue
                expected = reference[name]
                if actual.shape != expected.shape or not np.isfinite(actual).all():
                    raise ValueError('Incomplete/nonfinite native stage ' + name + ' native=' + str(actual.size) + ' reference=' + str(expected.size))
                aa, bb = actual.astype(np.float64), expected.astype(np.float64)
                cos = float(np.dot(aa, bb) / max(float(np.linalg.norm(aa) * np.linalg.norm(bb)), 1e-30))
                metrics[name] = {'count': actual.size, 'max_absolute': float(abs(aa-bb).max()),
                    'rms': float(np.sqrt(np.mean((aa-bb)**2))), 'cosine': cos,
                    'native_norm': float(np.linalg.norm(aa)), 'reference_norm': float(np.linalg.norm(bb))}
                if cos < (0.9999 if name == 'ppocrv6.logits' else 0.999): report['failures'].append(arm + ':' + name)
            native_decoded = decoder(probabilities(values['ppocrv6.logits']))[0]
            text = decode_stdout(c)
            report['line'][arm] = {'neutrality': neutral, 'text': text, 'stages': metrics,
                'original_ctc_text': native_decoded[0], 'original_ctc_confidence_from_native_logits': float(native_decoded[1]),
                'confidence_absolute_error_vs_torch_reference': abs(float(native_decoded[1]) - float(reference_decoded[1]))}
            if text != LINE or text != native_decoded[0] or text != reference_decoded[0]: report['failures'].append(arm + ':decoded')
        # Exercise only the newly corrected routine tiny reader, using the
        # already authenticated reference and already built excluded observer.
        routine_ref = OUT / 'PP-OCRv6_tiny_rec-long-line-ref-20261203.gguf'
        os.link(archive, routine_ref)
        routine = command('routine-tiny-graph-gold', [sys.executable, ROOT / 'tests/test_ppocrv6_graph_gold.py',
            '--build-dir', build, '--model-dir', SCRATCH / 'recognizer', '--ref-dir', OUT,
            '--backend', 'cpu', '--variants', 'tiny', '--require'], base)
        report['routine_tiny_graph_gold'] = {'returncode': routine.returncode,
            'stdout': routine.stdout.decode(), 'stderr': routine.stderr.decode()}
        if routine.returncode: report['failures'].append('routine_tiny_graph_gold')
        for name, (path, expected) in cases.items():
            result = require_command(name, [build / 'ppocrv6-qualification', 'page',
                SCRATCH / 'detector/PP-OCRv6_tiny_det-f16.gguf', SCRATCH / 'recognizer/PP-OCRv6_tiny_rec-q8-head.gguf', path], base)
            text = decode_stdout(result)
            rows = [x.split(maxsplit=8) for x in result.stdout.decode().splitlines() if x.startswith('REGION ')]
            metrics = text_metrics(text, expected)
            report['pages'][name] = {'text': text, 'expected': expected, 'metrics': metrics,
                'region_count': len(rows), 'detector_confidences': [float(x[5]) for x in rows],
                'recognition_confidences': [float(x[7]) for x in rows], 'confidence_provenance': 'detector score; recognition unavailable (-1)'}
            if metrics['cer'] > 0.1: report['failures'].append(name + ':CER')
        recovery = require_command('page-recognizer-recovery', [build / 'ppocrv6-qualification', 'page-recovery',
            SCRATCH / 'detector/PP-OCRv6_tiny_det-f16.gguf', SCRATCH / 'recognizer/PP-OCRv6_tiny_rec-q8-head.gguf',
            pages / 'authored-three-lines.png'], base)
        if decode_stdout(recovery) != report['pages']['authored-three-lines']['text']:
            raise ValueError('Restored page recognizer changed decoded text')
        report['page_recognizer_recovery'] = 'valid -> missing -> valid, recovered exact page text'
        report['status'] = 'pass' if not report['failures'] else 'quality_negative'
    except BaseException as error:
        report['status'] = 'execution_failure'
        report['error'] = str(error)
        raise
    finally:
        save('report.json', report)
        print('PPOCRV6_REPORT_JSON ' + json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)
        (OUT / 'summary.md').write_text('# PP-OCRv6 qualification\n\nStatus: ' + report['status'] + '\n\n' +
            'Recognition confidence remains unavailable in production; detector scores are separately identified.\n')
    return 0 if report['status'] == 'pass' else 1


if __name__ == '__main__':
    raise SystemExit(main())
