#!/usr/bin/env python3
"""Hosted-only readback and installed consumer of immutable v0.17.21 assets."""
from __future__ import annotations
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
PINS = ROOT / 'tools/ci-heavy/release_01721_pins.json'
MODEL_REV = 'a685c2ead4c14a590ba657c1ea5eaa1b7da7f955'
MODEL_SHA = '341c26b8309a398a2ed597020876abe40a98236a09baab67b314797f657c2839'
CORE = {'crispembed-' + x + '.tar.gz' for x in ('linux-x86_64', 'linux-arm64', 'macos-arm64',
        'android-arm64-v8a', 'android-armeabi-v7a', 'ios-arm64')} | {'crispembed-windows-x86_64.zip'}


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def download(url, target, sha, size=None):
    h = hashlib.sha256()
    count = 0
    with urllib.request.urlopen(url, timeout=180) as response, target.open('xb') as f:
        while block := response.read(1024 * 1024):
            h.update(block); count += len(block); f.write(block)
    if h.hexdigest() != sha or size is not None and count != size:
        raise ValueError('Immutable download identity differs: ' + target.name)
    return {'sha256': h.hexdigest(), 'bytes': count}


def child(library, model, report_path):
    # The child has loader search paths established before importing any native library.
    handles = []
    if os.name == 'nt':
        handles = [os.add_dll_directory(str(p)) for p in {library.parent, *[x.parent for x in library.parent.rglob('*.dll')]}]
    lib = ctypes.CDLL(str(library))
    lib.crispembed_n_models.restype = ctypes.c_int
    count = lib.crispembed_n_models()
    assert count > 0
    class File(ctypes.Structure):
        _fields_ = [('filename', ctypes.c_char_p), ('url', ctypes.c_char_p), ('sha256', ctypes.c_char_p)]
    class Info(ctypes.Structure):
        _fields_ = [('name', ctypes.c_char_p), ('license', ctypes.c_char_p), ('model_card_url', ctypes.c_char_p),
                    ('requires_license_acceptance', ctypes.c_int), ('primary', File), ('companion', File), ('has_companion', ctypes.c_int)]
    lib.crispembed_get_model_download_info_v1.argtypes = [ctypes.c_char_p, ctypes.POINTER(Info)]
    info = Info()
    assert lib.crispembed_get_model_download_info_v1(b'pcs', ctypes.byref(info)) == 1
    assert info.primary.sha256.decode() == MODEL_SHA
    assert MODEL_REV in info.primary.url.decode()
    lib.crispembed_set_offline.argtypes = [ctypes.c_int]
    lib.crispembed_set_offline(1)
    lib.crispembed_resolve_model.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_resolve_model.restype = ctypes.c_char_p
    assert not lib.crispembed_resolve_model(b'does-not-exist-release-consumer', 0)
    lib.crispembed_punct_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.crispembed_punct_init.restype = ctypes.c_void_p
    lib.crispembed_punct_process.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.crispembed_punct_process.restype = ctypes.c_char_p
    lib.crispembed_punct_free.argtypes = [ctypes.c_void_p]
    sys.path.insert(0, str(ROOT / 'tests'))
    from pcs_parity import parse_ref
    refs, _ = parse_ref(ROOT / 'tests/regression/pcs/blueprint_ref.txt')
    paths = {key: report_path.parent / (key + '.txt') for key in ('logits', 'pre', 'seg', 'cap')}
    for key, path in paths.items():
        os.environ['PCS_DUMP_' + key.upper()] = str(path)
    ctx = lib.crispembed_punct_init(os.fsencode(model), 2)
    assert ctx, 'Published library could not initialize the immutable PCS default'
    decoded = []
    try:
        for ref in refs:
            value = lib.crispembed_punct_process(ctx, ref['text'].encode())
            decoded.append(value.decode() if value is not None else None)
    finally:
        lib.crispembed_punct_free(ctx)
    rows = {key: path.read_text().splitlines() for key, path in paths.items()}
    expected = {key: [v for ref in refs for v in ref[key]] for key in ('post', 'pre', 'seg', 'cap')}
    pieces = [v for ref in refs for v in ref['tokens']]
    actual = {'post': [max(range(len(v)), key=v.__getitem__) for v in
                       [[float(x) for x in row.split()] for row in rows['logits']]],
              'pre': [int(row) for row in rows['pre']], 'seg': [row.split()[0] for row in rows['seg']]}
    counts = {}
    for key in actual:
        assert len(actual[key]) == len(expected[key]) == 67
        counts[key] = sum(a == b for a, b in zip(actual[key], expected[key]))
    assert len(rows['cap']) == 67
    counts['cap'] = sum(a[1 if piece.startswith('▁') else 0:len(piece)] == b[1 if piece.startswith('▁') else 0:len(piece)]
                        for a, b, piece in zip(rows['cap'], expected['cap'], pieces))
    counts['decoded'] = sum(value == ref['punc'] for value, ref in zip(decoded, refs))
    report = {'registry_models': count, 'registry_PCS': {'filename': info.primary.filename.decode(),
        'url': info.primary.url.decode(), 'sha256': info.primary.sha256.decode()}, 'PCS_counts': counts,
        'decoded': decoded, 'reference_sha256': digest(ROOT / 'tests/regression/pcs/blueprint_ref.txt'),
        'loader_library': library.name, 'loader_library_sha256': digest(library),
        'strict_passed': all(counts[k] == 67 for k in ('post', 'pre', 'seg', 'cap')) and counts['decoded'] == 6}
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0 if report['strict_passed'] else 1)  # Test process only: avoid GPU static teardown.


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['readback', 'desktop', 'child'])
    parser.add_argument('--library', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    if args.mode == 'child':
        child(args.library, args.model, args.report)
        return
    if os.environ.get('GITHUB_ACTIONS') != 'true':
        raise ValueError('Archive/model execution is hosted only')
    out = Path(os.environ['HEAVY_OUT']); scratch = Path(os.environ['HEAVY_SCRATCH'])
    out.mkdir(parents=True, exist_ok=True); scratch.mkdir(parents=True, exist_ok=True)
    pins = json.loads(PINS.read_text())
    report = {'source': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'release_source': pins['tag_commit'], 'tag': pins['tag_name'], 'run': os.environ['GITHUB_RUN_ID'],
              'host': {'system': platform.system(), 'machine': platform.machine(), 'release': platform.release()},
              'passed': False, 'mode': args.mode, 'pins_sha256': digest(PINS), 'assets': []}
    try:
        if args.mode == 'readback':
            # Core7 byte readbacks already passed in the release producer; avoid repeating them.
            report['retained_core7_readback'] = {'run':45378347273, 'job':138504656177, 'passed':True,
                'scope':'Published core7 bytes compared with producer artifacts; not consumer qualification.'}
            app = pins['app_pin']
            data = urllib.request.urlopen(f"https://raw.githubusercontent.com/{app['repository']}/{app['source']}/{app['file']}").read()
            assert hashlib.sha256(data).hexdigest() == app['file_sha256']
            lock = json.loads(data)
            assert lock['version'] == '0.17.21' and lock['source_commit'] == pins['tag_commit']
            for name, value in lock['assets'].items():
                pin = next(a for a in pins['assets'] if a['name'] == name)
                assert value['sha256'] == pin['digest'].removeprefix('sha256:') and value['bytes'] == pin['size']
            report['app_pin'] = {'repository':app['repository'], 'source':app['source'], 'lock_sha256':app['file_sha256'],
                                 'version':lock['version'], 'all_locked_assets_match_release':True, 'count':len(lock['assets'])}
            assets = [a for a in pins['assets'] if a['name'] not in CORE]
        else:
            names = {'Linux':'crispembed-linux-x86_64.tar.gz', 'Darwin':'crispembed-macos-arm64.tar.gz',
                     'Windows':'crispembed-windows-x86_64.zip'}
            assets = [next(a for a in pins['assets'] if a['name'] == names[platform.system()])]
        for pin in assets:
            archive = scratch / pin['name']
            identity = download(pin['browser_download_url'], archive, pin['digest'].removeprefix('sha256:'), pin['size'])
            entry = {'asset_id':pin['id'], 'name':pin['name'], **identity}
            package = scratch / 'installed'
            if pin['name'].endswith('.tar.gz'):
                with tarfile.open(archive) as tar:
                    entry['members'] = [{'name':m.name, 'bytes':m.size} for m in tar.getmembers()]
                    if args.mode == 'desktop':
                        tar.extractall(package, filter='data')
            elif pin['name'].endswith('.zip'):
                with zipfile.ZipFile(archive) as z:
                    assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist())
                    entry['members'] = [{'name':m.filename, 'bytes':m.file_size} for m in z.infolist()]
                    if args.mode == 'desktop': z.extractall(package)
            report['assets'].append(entry)
            if args.mode == 'desktop':
                cli = next(p for p in package.rglob('*') if p.name in ('crispembed', 'crispembed.exe', 'crispembed-cli', 'crispembed-cli.exe'))
                libs = [p for p in package.rglob('*') if p.is_file() and
                        (p.name.startswith('libcrispembed.') and p.suffix != '.a' or p.name == 'crispembed.dll')]
                library = sorted(libs, key=lambda x:len(x.name))[0]
                dirs = {str(p.parent) for p in package.rglob('*') if p.is_file()}
                env = dict(os.environ, PYTHONUTF8='1')
                env['LD_LIBRARY_PATH'] = os.pathsep.join(sorted(dirs))
                env['DYLD_LIBRARY_PATH'] = env['LD_LIBRARY_PATH']
                env['PATH'] = os.pathsep.join(sorted(dirs)) + os.pathsep + env['PATH']
                for flag in ('--help', '--list-models'):
                    proc = subprocess.run([str(cli), flag], env=env, capture_output=True, timeout=90)
                    (out / ('cli-' + flag[2:] + '.stdout')).write_bytes(proc.stdout)
                    (out / ('cli-' + flag[2:] + '.stderr')).write_bytes(proc.stderr)
                    assert proc.returncode == 0
                model = scratch / 'pcs-xlmr-base-q4_k-mixed.gguf'
                report['model'] = {'revision':MODEL_REV, **download(
                    'https://huggingface.co/cstr/pcs-xlmr-base-GGUF/resolve/' + MODEL_REV + '/' + model.name,
                    model, MODEL_SHA, 166638656)}
                env['PCS_FORCE_CPU'] = '1'
                proc = subprocess.run([sys.executable, __file__, 'child', '--library', str(library), '--model',str(model),
                                       '--report',str(out / 'installed-PCS.json')], env=env, capture_output=True, timeout=240)
                (out / 'installed-PCS.stdout').write_bytes(proc.stdout); (out / 'installed-PCS.stderr').write_bytes(proc.stderr)
                assert proc.returncode == 0, 'Installed C API consumer failed; preserve its original log'
                report['consumer'] = json.loads((out / 'installed-PCS.json').read_text())
            archive.unlink()
        report['passed'] = True
    except BaseException as exc:
        report['failure'] = {'type':type(exc).__name__, 'message':str(exc)}
        raise
    finally:
        (out / 'release-consumer.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
