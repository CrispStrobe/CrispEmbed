#!/usr/bin/env python3
"""One reviewed hosted original/new OFF/ON line and two-page confidence proof."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
import zipfile

BASELINE = '9d7379e6c4c982c833f1e6e388e0eeaa337ba1ea'
REFERENCE = {'artifact_id': 15673945462, 'run_id': 47008561846,
             'zip_sha256': 'cb07091025e49de49d76441b99784a7d90deff8b46bf0e9aff49f1b8732ea6f4',
             'zip_bytes': 25213148,
             'reference_sha256': 'd18093b9dbafc8101f4c98d3a45ad6dfbc4d3e9c4c673b54693f1cbfa7021a25',
             'reference_bytes': 9989280}
ROOT = Path(__file__).resolve().parents[2]


def main():
    from ppocrv6_confidence_compare import require_hosted
    require_hosted()  # Before numeric imports, files, downloads or build commands.
    if os.environ.get('PPOCR_REVIEWED_SHA') != subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip():
        raise ValueError('Dispatch must name the exact reviewed candidate SHA')
    import numpy as np
    from PIL import Image
    import gguf
    import ppocrv6_qualification as prior
    import ppocrv6_confidence_compare as compare
    out, scratch = Path(os.environ['HEAVY_OUT']), Path(os.environ['HEAVY_SCRATCH'])
    out.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    report = {'schema': 'crispembed.ppocrv6.confidence-qualification.v1', 'status': 'pending',
              'baseline': BASELINE, 'candidate': os.environ['PPOCR_REVIEWED_SHA'], 'reference': REFERENCE,
              'max_absolute_each_score': 1e-6, 'max_absolute_each_emission': 1e-6, 'cases': {},
              'recognition_semantics': 'mean softmax over emitted CTC vocabulary units; not calibration',
              'model_regeneration': False}

    def sha(path):
        return compare.sha(path)

    def command(name, argv, env=None, cwd=ROOT):
        result = subprocess.run(list(map(str, argv)), cwd=cwd, env=env, capture_output=True)
        (out / (name + '.stdout')).write_bytes(result.stdout)
        (out / (name + '.stderr')).write_bytes(result.stderr)
        (out / (name + '.status.json')).write_text(json.dumps({'argv': list(map(str, argv)), 'returncode': result.returncode}) + '\n')
        if result.returncode:
            raise RuntimeError(name + ': exit ' + str(result.returncode) + '; original output retained')
        return result

    def download(url, target, digest):
        target.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as source, target.open('wb') as destination:
            while chunk := source.read(1024 * 1024):
                destination.write(chunk)
        if sha(target) != digest:
            raise ValueError('Frozen bytes differ: ' + target.name)

    try:
        report['source_files'] = {name: sha(ROOT / name) for name in (
            'src/ppocrv6_ocr.cpp', 'src/ppocrv6_ocr.h', 'src/core/ctc_probability.h', 'src/ocr_orchestrator.cpp',
            'tests/ppocrv6_confidence_qualification.cpp', 'tools/ci-heavy/ppocrv6_confidence_overlay.py',
            'tools/ci-heavy/ppocrv6_confidence_compare.py')}
        (out / 'protocol.json').write_text(json.dumps(report, indent=2) + '\n')
        original = scratch / 'original'
        command('baseline-checkout', ['git', 'worktree', 'add', '--detach', original, BASELINE])
        gitlink = subprocess.check_output(['git', 'rev-parse', BASELINE + ':ggml'], cwd=ROOT, text=True).strip()
        candidate_gitlink = subprocess.check_output(['git', 'rev-parse', 'HEAD:ggml'], cwd=ROOT, text=True).strip()
        actual_gitlink = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT / 'ggml', text=True).strip()
        if gitlink != candidate_gitlink or gitlink != actual_gitlink:
            raise ValueError('Baseline/candidate/actual ggml submodule differs')
        (original / 'ggml').rmdir()  # Only the just-created, empty owned gitlink directory.
        (original / 'ggml').symlink_to(ROOT / 'ggml', target_is_directory=True)
        # Original production source/CMake/driver remain exact. The existing
        # excluded observer invokes this declared build-owned probe generator.
        shutil.copyfile(ROOT / 'tools/ci-heavy/ppocrv6_confidence_overlay.py',
                        original / 'tools/ci-heavy/ppocrv6_capture_overlay.py')
        report['baseline_production_files'] = {n: sha(original / n) for n in ('src/ppocrv6_ocr.cpp', 'src/ocr_orchestrator.cpp', 'CMakeLists.txt', 'tests/ppocrv6_qualification.cpp')}
        report['baseline_test_overlay_delta'] = 'Only excluded observer generator replaced with candidate unique-panel probe; production source, CMake and original driver exact.'
        report['ggml_gitlink'] = gitlink
        frozen = json.loads((original / 'docs/validation/ppocrv6-qualification-20261203/qualified-report.json').read_text())
        report['models'] = frozen['models']
        # Existing native weights and dictionary only; no source-model forward,
        # converter or artifact generation. Safetensor identity stays historical.
        for label in ('recognizer', 'detector', 'source'):
            repo, revision, files = frozen['models'][label]
            for filename, digest in files.items():
                if label == 'source' and filename != 'inference.yml':
                    continue
                download(f'https://huggingface.co/{repo}/resolve/{revision}/{filename}', scratch / label / filename, digest)
        token = os.environ.get('GH_TOKEN')
        if not token:
            raise ValueError('Read-only artifact token required')
        request = urllib.request.Request(f"https://api.github.com/repos/CrispStrobe/CrispEmbed/actions/artifacts/{REFERENCE['artifact_id']}/zip",
                                         headers={'Authorization': 'Bearer ' + token, 'Accept': 'application/vnd.github+json'})
        archive = prior.fetch_artifact(request)
        if len(archive) != REFERENCE['zip_bytes'] or hashlib.sha256(archive).hexdigest() != REFERENCE['zip_sha256']:
            raise ValueError('Retained qualified ZIP differs')
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            payload = bundle.read('tiny-corrected-reference.gguf')
        if len(payload) != REFERENCE['reference_bytes'] or hashlib.sha256(payload).hexdigest() != REFERENCE['reference_sha256']:
            raise ValueError('Retained reference differs')
        reference = out / 'PP-OCRv6_tiny_rec-long-line-ref-20261203.gguf'
        reference.write_bytes(payload)
        del archive, payload
        download(prior.POSTPROCESS_URL, out / 'original-ctc-source.py', compare.DECODER_SHA)
        line = ROOT / frozen['input_manifest']['line']['path']
        if sha(line) != frozen['input_manifest']['line']['sha256']:
            raise ValueError('Frozen line differs')
        authored = scratch / 'authored-three-lines.png'
        image = Image.open(line).convert('RGB')
        page = Image.new('RGB', (image.width + 80, 3 * (image.height + 40) + 40), 'white')
        for i in range(3):
            page.paste(image, (40, 40 + i * (image.height + 40)))
        page.save(authored)
        receipt = ROOT / 'tests/regression/images/cc0/commons_example_receipt.png'
        for name, file in (('authored-three-lines', authored), ('commons-example-receipt', receipt)):
            if sha(file) != frozen['input_manifest']['pages'][name]['sha256']:
                raise ValueError('Frozen page differs')
        flags = ['-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', '-DGGML_NATIVE=OFF', '-DCRISPEMBED_NATIVE=OFF',
                 '-DGGML_BLAS=OFF', '-DGGML_OPENMP=OFF', '-DGGML_AVX=ON', '-DGGML_AVX2=ON', '-DGGML_AVX512=OFF', '-DGGML_CUDA=OFF', '-DGGML_METAL=OFF', '-DGGML_VULKAN=OFF',
                 '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON', '-DCRISPEMBED_BUILD_PPOCRV6_QUALIFICATION=ON']
        builds = {'original': scratch / 'build-original', 'candidate': scratch / 'build-candidate'}
        for name, source in (('original', original), ('candidate', ROOT)):
            build = builds[name]
            command(name + '-configure', ['cmake', '-S', source, '-B', build, *flags])
            targets = ['ppocrv6-qualification', 'ppocrv6-qualification-observed'] if name == 'original' else [
                'ppocrv6-confidence-qualification', 'ppocrv6-confidence-observed', 'ppocrv6-qualification-observed', 'test-ppocrv6-ctc-probability']
            command(name + '-build', ['cmake', '--build', build, '--target', *targets, '-j2'])
            shutil.copyfile(build / 'CMakeCache.txt', out / (name + '-CMakeCache.txt'))
            shutil.copyfile(build / 'compile_commands.json', out / (name + '-compile_commands.json'))
        command('model-free-native', [builds['candidate'] / 'test-ppocrv6-ctc-probability'])
        base = dict(os.environ, CRISPEMBED_PPOCRV6_FORCE_CPU='1', CRISPEMBED_PPOCRV6_DET_GPU='0',
                    CRISPEMBED_PPOCRV6_DET_GPU_LOAD='0', OMP_NUM_THREADS='2')
        for key in ('CRISPEMBED_DIFF_DUMP_DIR', 'PPOCRV6_REF', 'CRISPEMBED_DIFF_COS_THRESHOLD',
                    'CRISPEMBED_PPOCRV6_REC_CONFIDENCE', 'CRISPEMBED_PPOCRV6_WIDTH_BUCKET'):
            base.pop(key, None)
        rec = scratch / 'recognizer/PP-OCRv6_tiny_rec-f32.gguf'
        page_args = [scratch / 'detector/PP-OCRv6_tiny_det-f16.gguf', scratch / 'recognizer/PP-OCRv6_tiny_rec-q8-head.gguf']
        cases = [('scalar', ['line', rec, line], 1, dict(PPOCRV6_REF=str(reference), CRISPEMBED_PPOCRV6_GRAPH='0', CRISPEMBED_PPOCRV6_WIDTH_BUCKET='0')),
                 ('graph', ['line', rec, line], 1, dict(PPOCRV6_REF=str(reference), CRISPEMBED_PPOCRV6_GRAPH='1', CRISPEMBED_PPOCRV6_GRAPH_ACCEPT='1',
                   CRISPEMBED_PPOCRV6_GRAPH_DEBUG='1', CRISPEMBED_PPOCRV6_BATCH_GRAPH='1', CRISPEMBED_PPOCRV6_WIDTH_BUCKET='0')),
                 ('authored-three-lines', ['page', *page_args, authored], 3, {}),
                 ('commons-example-receipt', ['page', *page_args, receipt], 42, {})]
        ref_tensors = {t.name: np.array(t.data, dtype=np.float32).reshape(-1) for t in gguf.GGUFReader(str(reference)).tensors}
        for case, argv, count, switches in cases:
            env = dict(base, **switches)
            outputs, panels = {}, {}
            for arm, build_name, target, probability in (
                ('original', 'original', 'ppocrv6-qualification', '0'),
                ('off', 'candidate', 'ppocrv6-confidence-qualification', '0'),
                ('on', 'candidate', 'ppocrv6-confidence-qualification', '1')):
                build = builds[build_name]
                arm_env = dict(env, LD_LIBRARY_PATH=str(build), CRISPEMBED_PPOCRV6_REC_CONFIDENCE=probability)
                name = case + '-' + arm
                plain = command(name, [build / target, *argv], arm_env)
                observer = build / ('ppocrv6-qualification-observed' if arm == 'original' else 'ppocrv6-confidence-observed')
                off = command(name + '-observer-off', [observer, *argv], arm_env)
                folder = out / (name + '-panels')
                folder.mkdir()
                on = command(name + '-observer-on', [observer, *argv], dict(arm_env, CRISPEMBED_DIFF_DUMP_DIR=str(folder)))
                reports = lambda p: [r for r in p.stderr.splitlines() if b'[ppocrv6-diff]' in r or b'[ppocrv6-graph-diff]' in r]
                if not plain.stdout == off.stdout == on.stdout or not reports(plain) == reports(off) == reports(on):
                    raise ValueError('Observer output/report neutrality failed: ' + name)
                if case == 'graph':
                    quiet = dict(arm_env)
                    quiet.pop('CRISPEMBED_PPOCRV6_GRAPH_DEBUG')
                    if command(name + '-debug-off', [build / target, *argv], quiet).stdout != plain.stdout:
                        raise ValueError('Debug decoded neutrality failed')
                outputs[arm] = plain
                panels[arm] = folder
            compare.neutral(outputs['original'].stdout, outputs['off'].stdout, outputs['on'].stdout)
            if not reports(outputs['original']) == reports(outputs['off']) == reports(outputs['on']):
                raise ValueError('Original/new OFF/ON existing diff reports differ')
            # Traces become admissible only after every output/report control.
            manifests = {arm: compare.inventory(folder, count) for arm, folder in panels.items()}
            inventory_hashes = lambda rows: [(r['caller_index'], r['branch'], r['tokens'], r['classes'], r['sha256'], r['decisions_sha256']) for r in rows]
            if not inventory_hashes(manifests['original']) == inventory_hashes(manifests['off']) == inventory_hashes(manifests['on']):
                raise ValueError('Original/new OFF/ON actual logit/decision bytes differ')
            heads = {arm: {p.name: sha(p) for p in folder.glob('*.f32') if not p.name.startswith('caller-')} for arm, folder in panels.items()}
            if not heads['original'] == heads['off'] == heads['on']:
                raise ValueError('Existing head dump byte inventory differs')
            reference_metrics = {}
            if case in ('scalar', 'graph'):
                for name, expected in ref_tensors.items():
                    path = panels['on'] / (name + '.f32')
                    if name == 'ppocrv6.logits':
                        path = manifests['on'][0]['path']
                    if not path.is_file():
                        continue  # Preserve the existing captured stage inventory.
                    actual = np.fromfile(path, dtype='<f4')
                    if actual.shape != expected.shape or not np.isfinite(actual).all():
                        raise ValueError('Incomplete/nonfinite line stage')
                    a, b = actual.astype(np.float64), expected.astype(np.float64)
                    cosine = float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-30))
                    reference_metrics[name] = {'count': actual.size, 'cosine': cosine, 'max_absolute': float(abs(a-b).max()),
                                               'rms': float(np.sqrt(np.mean((a-b)**2))), 'native_norm': float(np.linalg.norm(a)), 'reference_norm': float(np.linalg.norm(b))}
                    if cosine < (0.9999 if name == 'ppocrv6.logits' else 0.999):
                        raise ValueError('Unchanged reference budget failed')
                if prior.decode_stdout(outputs['off']) != prior.LINE:
                    raise ValueError('Exact line gate failed')
            else:
                text = prior.decode_stdout(outputs['off'])
                if text != frozen['pages'][case]['text']:
                    raise ValueError('Prior actual page decoded bytes changed')
                metrics = prior.text_metrics(text, frozen['input_manifest']['pages'][case]['expected'])
                if metrics != frozen['pages'][case]['metrics'] or metrics['cer'] > 0.1:
                    raise ValueError('Unchanged page metrics failed')
            parity = out / (case + '-parity.json')
            command(case + '-compare', [sys.executable, ROOT / 'tools/ci-heavy/ppocrv6_confidence_compare.py',
                '--original', out / (case + '-original.stdout'), '--off', out / (case + '-off.stdout'), '--on', out / (case + '-on.stdout'),
                '--panels', panels['on'], '--regions', count, '--decoder', out / 'original-ctc-source.py',
                '--dictionary', scratch / 'source/inference.yml', '--array-reader', builds['candidate'] / 'test-ppocrv6-ctc-probability', '--output', parity])
            result = json.loads(parity.read_text())
            panel_index = {arm: [{k: v for k, v in row.items() if k not in ('path', 'decisions')} for row in rows] for arm, rows in manifests.items()}
            (out / (case + '-panel-index.json')).write_text(json.dumps(panel_index, indent=2) + '\n')
            report['cases'][case] = {'decoded_text': prior.decode_stdout(outputs['off']), 'reference_stages': reference_metrics, 'neutrality': True, 'panels': count, 'score_max_absolute_error': result['score_max_absolute_error'],
                                     'score_MAE': result['score_MAE'], 'parity_report': parity.name, 'existing_heads_exact': True,
                                     'emission_max_absolute_error': max(r['emission_max_absolute_error'] for r in result['records'])}
        command('batch-api-controls', [builds['candidate'] / 'ppocrv6-confidence-qualification', 'batch-controls', rec, line],
                dict(base, LD_LIBRARY_PATH=str(builds['candidate'])))
        fused = command('batch-api-fused-controls', [builds['candidate'] / 'ppocrv6-confidence-qualification', 'batch-controls', rec, line],
                        dict(base, LD_LIBRARY_PATH=str(builds['candidate']), CRISPEMBED_PPOCRV6_BATCH_GRAPH='1',
                             CRISPEMBED_PPOCRV6_GRAPH_ACCEPT='1', CRISPEMBED_PPOCRV6_BENCH='1'))
        if b'action=fused' not in fused.stderr:
            raise ValueError('Explicit fused batch API control did not reach fused graph')
        command('routine-tiny-graph-gold', [sys.executable, ROOT / 'tests/test_ppocrv6_graph_gold.py', '--build-dir', builds['candidate'],
                '--model-dir', scratch / 'recognizer', '--ref-dir', out, '--backend', 'cpu', '--variants', 'tiny', '--require'],
                dict(base, LD_LIBRARY_PATH=str(builds['candidate'])))
        report['status'] = 'pass'
    except BaseException as error:
        report['status'] = 'failure'
        report['error'] = str(error)
        raise
    finally:
        (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print('PPOCR_CONFIDENCE_REPORT ' + json.dumps(report, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
