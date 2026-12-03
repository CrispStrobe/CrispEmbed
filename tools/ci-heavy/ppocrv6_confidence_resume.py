#!/usr/bin/env python3
"""Closed resume: authenticate old natives; execute only three unrun controls."""
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import platform
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

from ppocrv6_confidence_compare import require_hosted, sha

SOURCE = 'ef14de1adea11ed1b75b87a801eb0836a65b2c88'
SRC_TREE = '28c45d07ce509bb98cac7bfd5bf754be8ca38827'
GGML_GITLINK = '3a27b6c665b191cb230be367db5c52d81dd3e2ac'
RUN = 47040850801
ARTIFACT = 15688623089
ZIP_BYTES = 395271080
ZIP_SHA = '87a7fc13b74199e153053adb24cd013eb8ec9507712174746a59d9e6f4055df0'
MANIFEST_SHA = '4736a42132bdaf7eb403a67ce0cdb087282e00745c07bc6420791a08e7a029c4'
TAR_SHA = '68757dbf9874c8f053a598233035fa4381d4d62f4a2e538dc0927ce2f062ce93'
TAR_BYTES = 16555168
REF_NAME = 'PP-OCRv6_tiny_rec-long-line-ref-20261203.gguf'
REF_SHA = 'd18093b9dbafc8101f4c98d3a45ad6dfbc4d3e9c4c673b54693f1cbfa7021a25'
REF_BYTES = 9989280
LINE = 'tests/regression/images/ppocrv6_tiny_long_line.png'
LINE_SHA = 'ddeeae4067877a79a1c4eb3f860c6184c3619c89aaaa5f368a8f76c9433c4423'
MODEL_REPO = 'cstr/PP-OCRv6_tiny_rec-GGUF'
MODEL_REVISION = '048985e2a4d59ba3cb3387c7b6580a6e8d11886d'
MODEL_NAME = 'PP-OCRv6_tiny_rec-f32.gguf'
MODEL_SHA = '68d4d3fca67b8b90d085baf4ba04a31332f8938360c8bd261355384bf3cdda04'
# Populated below from the exact ef14 source blobs; these are code identities,
# never mutable branch or filename-only identities.
FROZEN_FILES = {'src/core/ctc_probability.h': '5d61341a9a08e5886fc2c2bd51c0bdb6609a9975a7325208980e29c52218aef7', 'src/ppocrv6_ocr.cpp': '2387b12cf8499e8e9dcb5f6f5e166da41d9b9a2afcc8fe4e07519c1d16c2e88a', 'src/ppocrv6_ocr.h': '523c5fe789a98779ace7284c194f5327616908c556b9a6adbf1d3ba6244b2666', 'src/ocr_orchestrator.cpp': '5762d5375c0a603a732e39e3f8a04c0e2cb6295407f24c3515db6686a75dcaa3', 'tools/ci-heavy/ppocrv6_confidence_compare.py': '1cb25bf6aa57cb9301e503e71d9adddd19e27b41721fee79a424993ce76da011', 'tools/ci-heavy/ppocrv6_confidence_overlay.py': 'da51ddf8dcf4506ac1869bff4ecb9fb387a389a74f2c3729f70a01c664b08080', 'tests/ppocrv6_confidence_qualification.cpp': 'fe3409e06dfcfa7a0f262fb735520e6081e13fea16a96af36c0c86a957b9276e', 'tests/test_ppocrv6_graph_gold.py': '6ff7a4687e7d562941c45fd35523de5443bdaf9f2eadb2eb8a053f8af7c67c9f'}
ROOT = Path(__file__).resolve().parents[2]


def verify_metadata(run, artifact):
    if not isinstance(run, dict) or not isinstance(artifact, dict):
        raise ValueError('Malformed retained producer metadata')
    expected = {'id': RUN, 'head_sha': SOURCE, 'event': 'workflow_dispatch', 'run_attempt': 1,
                'status': 'completed', 'conclusion': 'failure', 'path': '.github/workflows/ppocrv6-confidence.yml',
                'workflow_id': 439183441}
    for key, value in expected.items():
        if run.get(key) != value:
            raise ValueError('Retained producer identity differs: ' + key)
    for key in ('repository', 'head_repository'):
        if not isinstance(run.get(key), dict) or run[key].get('full_name') != 'CrispStrobe/CrispEmbed':
            raise ValueError('Retained producer repository differs')
    expected = {'id': ARTIFACT, 'name': 'ppocrv6-confidence-' + str(RUN), 'size_in_bytes': ZIP_BYTES,
                'digest': 'sha256:' + ZIP_SHA, 'expired': False}
    for key, value in expected.items():
        if artifact.get(key) != value:
            raise ValueError('Retained artifact identity differs: ' + key)
    producer = artifact.get('workflow_run')
    if not isinstance(producer, dict) or producer.get('id') != RUN or producer.get('head_sha') != SOURCE:
        raise ValueError('Retained artifact producer differs')


def verify_manifest(data):
    if hashlib.sha256(data).hexdigest() != MANIFEST_SHA:
        raise ValueError('Retained native manifest hash differs')
    manifest = json.loads(data)
    if manifest.get('candidate') != SOURCE:
        raise ValueError('Retained native source differs')
    candidate = manifest['builds']['candidate']
    if candidate['archive'] != 'candidate-diagnostic-natives.tar.gz' or candidate['archive_sha256'] != TAR_SHA or candidate['archive_bytes'] != TAR_BYTES:
        raise ValueError('Retained candidate archive identity differs')
    return candidate


def restore(payload, candidate, directory):
    if len(payload) != TAR_BYTES or hashlib.sha256(payload).hexdigest() != TAR_SHA:
        raise ValueError('Retained candidate archive bytes differ')
    records = {row['path']: row for row in candidate['files']}
    if len(records) != len(candidate['files']):
        raise ValueError('Duplicate native manifest path')
    directory = Path(directory)
    seen = set()
    with tarfile.open(fileobj=io.BytesIO(payload), mode='r:gz') as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if (path.is_absolute() or '..' in path.parts or not member.isfile() or member.name not in records
                or member.name in seen or member.size != records[member.name]['bytes']):
                raise ValueError('Unsafe/unexpected retained native member')
            seen.add(member.name)
            target = directory / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            stream = archive.extractfile(member)
            digest = hashlib.sha256()
            with target.open('xb') as destination:
                while chunk := stream.read(1024 * 1024):
                    destination.write(chunk)
                    digest.update(chunk)
            if digest.hexdigest() != records[member.name]['sha256']:
                raise ValueError('Restored native hash differs')
            target.chmod(member.mode & 0o777)
    if seen != set(records):
        raise ValueError('Incomplete native archive')


def main():
    require_hosted()
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    if os.environ.get('PPOCR_REVIEWED_SHA') != head:
        raise ValueError('Resume requires exact reviewed current SHA')
    source_tree = subprocess.check_output(['git', 'rev-parse', 'HEAD:src'], cwd=ROOT, text=True).strip()
    ggml_gitlink = subprocess.check_output(['git', 'rev-parse', 'HEAD:ggml'], cwd=ROOT, text=True).strip()
    if source_tree != SRC_TREE or ggml_gitlink != GGML_GITLINK:
        raise ValueError('Retained native complete src tree or ggml gitlink closure differs')
    if platform.machine() != 'x86_64' or 'avx2' not in Path('/proc/cpuinfo').read_text().split():
        raise ValueError('Retained AVX2 natives require x86_64 AVX2 host')
    for name, digest in FROZEN_FILES.items():
        if sha(ROOT / name) != digest:
            raise ValueError('Inference/observer/routine source closure differs: ' + name)
    line_image = ROOT / LINE
    if sha(line_image) != LINE_SHA:
        raise ValueError('Frozen line image differs')
    from ppocrv6_qualification import fetch_artifact, NoArtifactRedirect
    out, scratch = Path(os.environ['HEAVY_OUT']), Path(os.environ['HEAVY_SCRATCH'])
    out.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    report = {'schema': 'crispembed.ppocrv6.confidence-resume.v1', 'status': 'pending', 'resume_source': head,
              'native_source': SOURCE, 'src_git_tree': source_tree, 'ggml_gitlink': ggml_gitlink, 'producer_run': RUN, 'producer_conclusion': 'failure',
              'allowed_controls': ['scalar batch permutation', 'fused batch permutation', 'routine tiny graph gold'],
              'native_build': False, 'six_case_replay': False, 'model_regeneration': False, 'controls': {}}
    token = os.environ.get('GH_TOKEN')
    if not token:
        raise ValueError('Read-only retained-artifact token required')

    def api(path):
        request = urllib.request.Request('https://api.github.com/repos/CrispStrobe/CrispEmbed' + path,
                                         headers={'Authorization': 'Bearer ' + token, 'Accept': 'application/vnd.github+json'})
        with urllib.request.build_opener(NoArtifactRedirect()).open(request, timeout=60) as response:
            return json.load(response)

    def command(name, argv, env):
        env = dict(env)
        env.pop('GH_TOKEN', None)
        result = subprocess.run(list(map(str, argv)), cwd=ROOT, env=env, capture_output=True)
        (out / (name + '.stdout')).write_bytes(result.stdout)
        (out / (name + '.stderr')).write_bytes(result.stderr)
        (out / (name + '.status.json')).write_text(json.dumps({'argv': list(map(str, argv)), 'returncode': result.returncode}) + '\n')
        if result.returncode:
            raise RuntimeError(name + ': exit ' + str(result.returncode) + '; original output retained')
        return result

    try:
        verify_metadata(api('/actions/runs/' + str(RUN)), api('/actions/artifacts/' + str(ARTIFACT)))
        request = urllib.request.Request(f'https://api.github.com/repos/CrispStrobe/CrispEmbed/actions/artifacts/{ARTIFACT}/zip',
                                         headers={'Authorization': 'Bearer ' + token, 'Accept': 'application/vnd.github+json'})
        payload = fetch_artifact(request)
        if len(payload) != ZIP_BYTES or hashlib.sha256(payload).hexdigest() != ZIP_SHA:
            raise ValueError('Retained producer ZIP bytes differ')
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            if len(archive.namelist()) != len(set(archive.namelist())):
                raise ValueError('Duplicate retained ZIP member')
            manifest = archive.read('diagnostic-native-manifest.json')
            candidate = verify_manifest(manifest)
            native_archive = archive.read(candidate['archive'])
            reference = archive.read(REF_NAME)
        del payload
        if len(reference) != REF_BYTES or hashlib.sha256(reference).hexdigest() != REF_SHA:
            raise ValueError('Retained source reference differs')
        (out / 'diagnostic-native-manifest.json').write_bytes(manifest)
        (out / candidate['archive']).write_bytes(native_archive)
        (out / REF_NAME).write_bytes(reference)
        native = scratch / 'retained-candidate'
        restore(native_archive, candidate, native)
        del native_archive, reference
        models = scratch / 'recognizer'
        models.mkdir()
        model = models / MODEL_NAME
        url = f'https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{MODEL_NAME}'
        with urllib.request.urlopen(url, timeout=120) as source, model.open('wb') as destination:
            while chunk := source.read(1024 * 1024):
                destination.write(chunk)
        if sha(model) != MODEL_SHA:
            raise ValueError('Immutable F32 model differs')
        env = {k: v for k, v in os.environ.items() if not k.startswith(('CRISPEMBED_', 'GGML_', 'OMP_'))
               and k not in ('GH_TOKEN', 'PPOCRV6_REF', 'LD_LIBRARY_PATH')}
        env.update(CRISPEMBED_PPOCRV6_FORCE_CPU='1', CRISPEMBED_PPOCRV6_DET_GPU='0',
                   CRISPEMBED_PPOCRV6_DET_GPU_LOAD='0', OMP_NUM_THREADS='2',
                   LD_LIBRARY_PATH=str(native) + ':' + str(native / 'ggml/src'))
        frozen = {'native_source': SOURCE, 'src_git_tree': source_tree, 'ggml_gitlink': ggml_gitlink, 'producer_artifact': ARTIFACT, 'producer_zip_sha256': ZIP_SHA,
                  'manifest_sha256': MANIFEST_SHA, 'candidate_archive_sha256': TAR_SHA,
                  'reference_sha256': REF_SHA, 'line_sha256': LINE_SHA, 'model_repo': MODEL_REPO,
                  'model_revision': MODEL_REVISION, 'model_sha256': MODEL_SHA, 'source_files': FROZEN_FILES,
                  'runtime': {k: v for k, v in env.items() if k.startswith(('CRISPEMBED_', 'OMP_'))},
                  'resume_source': head, 'only_three_previously_unrun_controls': True}
        (out / 'resume-protocol.json').write_text(json.dumps(frozen, indent=2) + '\n')
        for executable in ('ppocrv6-confidence-qualification', 'ppocrv6-qualification-observed'):
            linked = command(executable + '-ldd', ['ldd', native / executable], env)
            if b'not found' in linked.stdout:
                raise ValueError('Restored native runtime dependency missing')
        scalar = command('scalar-batch-controls', [native / 'ppocrv6-confidence-qualification', 'batch-controls', model, line_image], env)
        if scalar.stdout.count(b'BATCH_ORDER ') != 6 or b'PASS same-shape permutation' not in scalar.stdout:
            raise ValueError('Scalar paired permutation proof missing')
        report['controls']['scalar_batch'] = 'pass'
        fused_env = dict(env, CRISPEMBED_PPOCRV6_BATCH_GRAPH='1', CRISPEMBED_PPOCRV6_GRAPH_ACCEPT='1', CRISPEMBED_PPOCRV6_BENCH='1')
        fused = command('fused-batch-controls', [native / 'ppocrv6-confidence-qualification', 'batch-controls', model, line_image], fused_env)
        if fused.stdout.count(b'BATCH_ORDER ') != 6 or b'PASS same-shape permutation' not in fused.stdout or b'action=fused' not in fused.stderr:
            raise ValueError('Explicit fused paired permutation proof missing')
        report['controls']['fused_batch'] = 'pass'
        routine = command('routine-tiny-graph-gold', [sys.executable, ROOT / 'tests/test_ppocrv6_graph_gold.py',
            '--build-dir', native, '--model-dir', models, '--ref-dir', out, '--backend', 'cpu', '--variants', 'tiny', '--require'], env)
        if b'accepted_graph=1' not in routine.stdout:
            raise ValueError('Actual accepted tiny graph proof missing')
        report['controls']['routine_tiny_graph_gold'] = routine.stdout.decode()
        report['status'] = 'pass'
    except BaseException as error:
        report['status'] = 'failure'
        report['error'] = str(error)
        raise
    finally:
        (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print('PPOCR_CONFIDENCE_RESUME_REPORT ' + json.dumps(report, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
