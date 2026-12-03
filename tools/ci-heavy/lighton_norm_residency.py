#!/usr/bin/env python3
"""Hosted transport only for the narrow LightOn RMS placement kernel.

Submit asynchronously, then inspect/fetch the same private kernel separately.
No model bytes, build or inference are executed by this launcher.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['submit-probe', 'status', 'fetch'])
    parser.add_argument('--expected-source', help='Full immutable kernel source for retained report fetch')
    args = parser.parse_args()
    if os.environ.get('GITHUB_ACTIONS') != 'true' or os.environ.get('GITHUB_REPOSITORY') != 'CrispStrobe/CrispEmbed':
        raise RuntimeError('Hosted CrispStrobe/CrispEmbed transport required')
    account = os.environ.get('KAGGLE_ACCOUNT', '')
    token = os.environ.get('KAGGLE_API_TOKEN', '')
    if not account or not token:
        raise RuntimeError('Existing Kaggle provider credentials unavailable; no submission attempted')
    out = Path(os.environ['HEAVY_OUT'])
    scratch = Path(os.environ['HEAVY_SCRATCH']) / 'lighton-norm-residency'
    scratch.mkdir(exist_ok=True)
    env = dict(os.environ, KAGGLE_TOKEN=token)
    spec = importlib.util.spec_from_file_location('lighton_norm_kpush', ROOT / 'tools/kaggle/kpush.py')
    push = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(push)
    cli = push.kaggle_cmd()
    slug = account + '/crispembed-lighton-norm-residency'
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    expected_source = args.expected_source or source
    if not re.fullmatch('[0-9a-f]{40}', expected_source):
        raise ValueError('Full immutable expected kernel source required')
    receipt = {'schema': 'crispembed.lighton.norm-residency.transport.v1', 'action': args.action,
               'source': source, 'expected_kernel_source': expected_source,
               'model_build_or_inference_on_transport_host': False}
    if args.action == 'submit-probe':
        if expected_source != source:
            raise ValueError('Submission must use the current immutable checked-out source')
        target = scratch / 'kernel'
        target.mkdir()
        original = ROOT / 'tools/kaggle/lighton-norm-residency'
        code = (original / 'kernel.py').read_text().replace('__SHA__', source).replace('__PHASE__', 'probe')
        meta = json.loads((original / 'kernel-metadata.example.json').read_text().replace('${KAGGLE_ACCOUNT}', account))
        meta['docker_image_pinning_type'] = 'latest'
        (target / 'kernel.py').write_text(code)
        (target / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
        result = subprocess.run(cli + ['kernels', 'push', '-p', str(target)], env=env, capture_output=True, text=True)
        rc = push.service_result(result, 'LightOn narrow GPU submission')
        version = re.search(r'Kernel version\s+(\d+)', result.stdout + result.stderr, re.I)
        receipt.update(submitted=rc == 0, kernel_version=int(version.group(1)) if version else None,
                       kernel_code_sha256=hashlib.sha256(code.encode()).hexdigest())
    elif args.action == 'status':
        result = subprocess.run(cli + ['kernels', 'status', slug], env=env, capture_output=True, text=True)
        rc = push.service_result(result, 'LightOn narrow GPU status')
        text = result.stdout + result.stderr
        match = re.search(r'\b(complete|running|queued|error|cancelled)\b', text, re.I)
        receipt.update(status=match.group(1).lower() if match else 'unclassified', status_query_success=rc == 0)
    else:
        target = scratch / 'download'
        target.mkdir()
        result = subprocess.run(cli + ['kernels', 'output', slug, '-p', str(target),
                                       '--file-pattern', 'summary.json'], env=env, capture_output=True, text=True)
        rc = push.service_result(result, 'LightOn narrow GPU report fetch')
        if rc == 0:
            paths = list(target.rglob('summary.json'))
            if len(paths) != 1 or paths[0].stat().st_size > 8 * 1024 * 1024:
                raise RuntimeError('Missing or unbounded summary; preserve provider output remotely')
            data = paths[0].read_bytes()
            report = json.loads(data)
            if report.get('sha') != expected_source:
                raise RuntimeError('Provider returned a different source/version; refuse stale report')
            (out / 'lighton-norm-summary.json').write_bytes(data)
            receipt.update(report_sha256=hashlib.sha256(data).hexdigest(), report_bytes=len(data),
                           execution_status=report.get('status'), error_present='error' in report)
            if 'error' in report:
                rc = 1
    (out / (args.action + '.json')).write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2), flush=True)
    return rc


if __name__ == '__main__':
    raise SystemExit(main())
