#!/usr/bin/env python3
"""Bounded development sweep against an already-running *local* OCR server.

Dry-run by default; does not launch servers, provision GPUs, upload datasets,
change model settings, or promote production profiles. The caller must supply
qualified dev gold in a local manifest. After the budget, use the selection
receipt to choose an experiment for independent held-out qualification.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import urlsplit
from select_profile import load_run, select


def local_endpoint(value):
    url = urlsplit(value)
    if url.scheme not in ('http', 'https') or url.username or url.password or url.query or url.fragment:
        raise argparse.ArgumentTypeError('expected local HTTP(S) /v1 endpoint without credentials')
    try:
        local = ipaddress.ip_address(url.hostname or '').is_loopback
    except ValueError:
        local = url.hostname == 'localhost'
    if not local or url.path.rstrip('/') != '/v1':
        raise argparse.ArgumentTypeError('only loopback /v1 endpoints are eligible')
    return value.rstrip('/')


def windows(value):
    try:
        result = sorted({int(x) for x in value.split(',')})
    except ValueError as exc:
        raise argparse.ArgumentTypeError('comma-separated integer windows required') from exc
    if not result or result[0] < 1 or result[-1] > 128:
        raise argparse.ArgumentTypeError('windows must be in [1,128]')
    return result


def plan(args):
    common = [sys.executable, str(Path(__file__).with_name('benchmark.py')), str(args.manifest)]
    flags = ['--endpoint', args.endpoint, '--route', 'chat', '--unit', 'page',
             '--model', args.model, '--model-revision', args.model_revision, '--source-revision', args.source_revision,
             '--backend', args.backend, '--hardware', args.hardware, '--prompt', args.prompt,
             '--max-tokens', str(args.max_tokens), '--limit', str(args.limit), '--warmup', str(args.warmup),
             '--timeout', str(args.request_timeout)]
    if args.paddle_batch_slots:
        flags += ['--paddle-batch-slots', str(args.paddle_batch_slots)]
    if args.gpu_device:
        flags += ['--gpu-device', args.gpu_device]
    if args.model_file:
        flags += ['--model-file', str(args.model_file), '--model-sha256', args.model_sha256]
    max_window = max(args.windows)
    def arm(name, mode, initial, repetition):
        output = args.output / f'{name}-{repetition}'
        return {'profile': name, 'directory': str(output), 'argv': common + [str(output)] + flags +
                ['--mode', mode, '--concurrency', str(initial), '--max-concurrency', str(max_window), '--profile', name]}
    trials = []
    # Interleave candidates over repetitions to reduce thermal/time bias; retain all trials.
    for i in range(args.repeats):
        for w in args.windows:
            trials.append(arm(f'fixed-{w}', 'fixed', w, i))
        if args.adaptive:
            trials.append(arm('adaptive', 'adaptive', 1, i))
    return {'baseline': arm('baseline', 'fixed', 1, 0), 'trials': trials,
            'budget_s': args.budget_s, 'max_pages_per_trial': args.limit}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--endpoint', type=local_endpoint, default='http://127.0.0.1:8080/v1')
    for key in ('model', 'model-revision', 'source-revision', 'backend', 'hardware'):
        p.add_argument('--'+key, required=True)
    p.add_argument('--prompt', default='')
    p.add_argument('--max-tokens', type=int, default=2048)
    p.add_argument('--windows', type=windows, default=windows('1,2,4,8,16,32'))
    p.add_argument('--adaptive', action='store_true')
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--limit', type=int, default=100)
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--request-timeout', type=float, default=300)
    p.add_argument('--budget-s', type=float, default=1800)
    p.add_argument('--paddle-batch-slots', type=int, choices=range(1,17))
    p.add_argument('--gpu-device')
    p.add_argument('--max-vram-mib', type=float)
    p.add_argument('--model-file', type=Path)
    p.add_argument('--model-sha256')
    p.add_argument('--execute', action='store_true')
    args = p.parse_args(argv)
    if not (2 <= args.repeats <= 10 and 1 <= args.limit <= 1000 and 0 <= args.warmup <= args.limit
            and 1 <= args.max_tokens <= 65536 and 0 < args.budget_s <= 86400
            and 0 < args.request_timeout <= args.budget_s):
        p.error('invalid bounded sweep parameters')
    if bool(args.model_file) != bool(args.model_sha256) or (args.max_vram_mib is not None and not args.gpu_device):
        p.error('provide model file/hash together and use GPU telemetry when setting a VRAM limit')
    config = plan(args)
    if not args.execute:
        print(json.dumps(config, indent=2))
        return 0
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'plan.json').write_text(json.dumps(config, indent=2)+'\n')
    start = time.monotonic()
    log = []
    completed = []
    recommendations = None
    status = 'complete'
    for i, item in enumerate([config['baseline'], *config['trials']]):
        remaining = args.budget_s - (time.monotonic() - start)
        if remaining <= 0:
            status = 'budget_exhausted'
            break
        try:
            result = subprocess.run(item['argv'], timeout=remaining, check=False)
        except subprocess.TimeoutExpired:
            log.append({'directory': item['directory'], 'status': 'timeout'})
            status = 'budget_exhausted'
            break
        log.append({'directory': item['directory'], 'returncode': result.returncode})
        path = Path(item['directory'])
        if i == 0:
            try:
                if result.returncode:
                    raise ValueError('baseline benchmark failed')
                load_run(path, .03, args.max_vram_mib)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                status = 'baseline_ineligible'
                log[-1]['reason'] = str(exc)
                break
        else:
            # Missing/failed artifacts must remain in the history and cause the
            # selector to fail closed; never drop failed repetitions.
            completed.append(path)
        (args.output/'trial-log.json').write_text(json.dumps(log,indent=2)+'\n')
    if status == 'complete':
        recommendations = select(Path(config['baseline']['directory']), completed,
                                 min_repeats=args.repeats, max_vram_mib=args.max_vram_mib)
    receipt = {'status': status, 'trials': log, 'recommendation': recommendations,
               'elapsed_s': time.monotonic()-start}
    (args.output/'tuning-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return 0 if recommendations and recommendations['selected_profile'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
