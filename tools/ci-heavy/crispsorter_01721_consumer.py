#!/usr/bin/env python3
"""Run the existing app-module consumer against the immutable v0.17.21 release.

This adapts only task-owned paths and source/version pins; the existing licence,
embedding and decoded-quality assertions are retained verbatim. Hosted only.
"""
import hashlib
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'tools/kaggle/crispsorter-pin-01720-consumer/consumer.py'
SOURCE_SHA = '4d02e537a60acb74a0420f08290ebb57a795430c04a18c83142b374d1bf4a7bb'
APP = '169de567573d50ff4c2e1ad7cdbba57ce3a07dd6'
EMBED = 'e93b58b89dfcf1919097360812c3e40a42b5fe81'


def main():
    if (os.environ.get('GITHUB_ACTIONS') != 'true' or
            os.environ.get('RUNNER_ENVIRONMENT') != 'github-hosted' or
            os.environ.get('GITHUB_REPOSITORY') != 'CrispStrobe/CrispEmbed'):
        raise RuntimeError('Hosted CrispStrobe/CrispEmbed runner required before any heavy work')
    original = SOURCE.read_bytes()
    if hashlib.sha256(original).hexdigest() != SOURCE_SHA:
        raise ValueError('Frozen consumer source differs; review before adapting')
    source = original.decode()
    replacements = {
        "ROOT = Path('/kaggle/temp/pin'); OUT = Path('/kaggle/working/consumer')":
            "ROOT = Path(os.environ['HEAVY_SCRATCH']) / 'crispsorter-01721'; OUT = Path(os.environ['HEAVY_OUT']) / 'consumer'",
        "APP = os.environ.get('APP_COMMIT', 'a43ba113086c52ba44cdc1b9b3ab546fcb6df149')": "APP = '" + APP + "'",
        "EMBED = 'd842065436fddae00a89bbc89db56b92293a1b23'; L = '0.17.20'": "EMBED = '" + EMBED + "'; L = '0.17.21'",
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise ValueError('Unique immutable consumer adapter anchor differs')
        source = source.replace(old, new, 1)
    # Add provenance after build, without changing any existing check or call.
    anchor = "    check('library build+link (crispembed-license-api)', True)"
    if source.count(anchor) != 1:
        raise ValueError('Consumer build evidence anchor differs')
    extra = '''
    report['version'] = L
    report['adapter_source_sha256'] = 'ADAPTER_SOURCE_SHA'
    report['frozen_original_script_sha256'] = 'FROZEN_SCRIPT_SHA'
    report['rustc_version'] = subprocess.check_output(['rustc', '--version'], env=env, text=True).strip()
    report['rustup_bootstrap_sha256'] = hashlib.sha256(inst.read_bytes()).hexdigest()
    report['cargo_lock_sha256'] = hashlib.sha256((probe/'Cargo.lock').read_bytes()).hexdigest()
    shutil.copyfile(probe/'Cargo.lock', OUT/'consumer-Cargo.lock')
    report['rendered_inputs_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (fimg,timg)}
    report['app_module_sha256'] = {str(p.relative_to(app)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in (consent,mcache,oplog) if p.is_file()}
'''.replace('ADAPTER_SOURCE_SHA', hashlib.sha256(Path(__file__).read_bytes()).hexdigest()).replace('FROZEN_SCRIPT_SHA', SOURCE_SHA)
    source = source.replace(anchor, anchor + extra, 1)
    # The old label is descriptive only; its assertion still tests the new L.
    source = source.replace("check('tag v0.17.20 is the pinned commit'", "check('tag v0.17.21 is the pinned commit'", 1)
    out = Path(os.environ['HEAVY_OUT'])
    out.mkdir(parents=True, exist_ok=True)
    (out / 'consumer-adapter.txt').write_text(
        'Frozen app-module consumer assertions retained. Only runtime/app pins, scratch/output paths and provenance added.\n'
        + 'app=' + APP + '\nrelease_source=' + EMBED + '\n')
    namespace = {'__name__': '__main__', '__file__': str(SOURCE)}
    exec(compile(source, str(SOURCE), 'exec'), namespace)
    if not namespace['report']['completed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
