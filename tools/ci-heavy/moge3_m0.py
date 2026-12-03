#!/usr/bin/env python3
"""Hosted complete ViT-L/refiner evaluation, not native runtime qualification.

Uses the pinned Apple-capable implementation unchanged. Checkpoints, source
checkout and package installations belong in HEAVY_SCRATCH, never HEAVY_OUT.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
import urllib.request

LIBRE = '359fc39f9189086c395753df47017a75187b1e48'
OFFICIAL = '74fbce054ebed49800de42d0ad0e83495065719a'
MODEL_REV = '184008f877d7ad1ad4c2cd2182a9bd1f63d0e5be'
MODEL_SHA = '9b41b7b9f65ad80aab7ad686f5e9cc0d1fd33f1964022618dfbcd52fc1fb7925'
IMAGE_PATH = 'example_images/01_HouseIndoor.jpg'
IMAGE_SHA = '3eb519bc68d4262af0c68166ca69e786cac5f6656a1083f4c585c4a94005c859'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    if (os.environ.get('GITHUB_ACTIONS') != 'true' or
            os.environ.get('RUNNER_ENVIRONMENT') != 'github-hosted' or
            os.environ.get('GITHUB_REPOSITORY') != 'CrispStrobe/CrispEmbed'):
        raise RuntimeError('Hosted CrispStrobe/CrispEmbed runner required before any heavy work')
    ap = argparse.ArgumentParser()
    ap.add_argument('--num-tokens', type=int, choices=[64, 1200], default=1200)
    args = ap.parse_args()
    out = Path(os.environ['HEAVY_OUT'])
    scratch = Path(os.environ['HEAVY_SCRATCH']) / 'moge3-m0'
    scratch.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    report = {'schema': 'crispembed.moge3.m0.v1', 'status': 'starting',
              'source_commit': os.environ.get('GITHUB_SHA'), 'platform': platform.platform(),
              'implementation': {'repository': 'LibreYOLO/libreyolo', 'revision': LIBRE},
              'checkpoint': {'repository': 'Ruicheng/moge-3-vitl', 'revision': MODEL_REV,
                             'filename': 'model.pt', 'sha256': MODEL_SHA},
              'input': {'repository': 'microsoft/MoGe', 'revision': OFFICIAL,
                        'path': IMAGE_PATH, 'sha256': IMAGE_SHA},
              'declared_profile': {'dtype': 'float32', 'num_tokens': args.num_tokens,
                                   'input_wh': [256, 192], 'refine_steps': [0, 1, 3]},
              'runs': [], 'limits': [
                  'Third-party complete-model reference, not Microsoft numerical parity.',
                  'Declared lower-range or smoke profile; upstream3600-token maximum is not qualified.',
                  'No native ggml implementation or CPU/Metal backend parity established.',
                  'Single upstream example; no calibrated CrispMesh reconstruction input or mesh-quality gold.',
                  'CPU camera least-squares is part of the upstream implementation; report it explicitly.']}
    def save():
        (out / 'moge3-m0.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    def command(name, argv):
        with (out / (name + '.stdout')).open('wb') as stdout, (out / (name + '.stderr')).open('wb') as stderr:
            subprocess.run(argv, check=True, stdout=stdout, stderr=stderr)
    save()
    try:
        checkout = scratch / 'libreyolo'
        command('clone', ['git', 'clone', '--filter=blob:none', '--no-checkout',
                         'https://github.com/LibreYOLO/libreyolo.git', str(checkout)])
        command('checkout', ['git', '-C', str(checkout), 'checkout', '--detach', LIBRE])
        actual = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
        if actual != LIBRE:
            raise ValueError('Implementation revision differs')
        command('install-libreyolo', [sys.executable, '-m', 'pip', 'install', str(checkout)])
        import numpy as np
        import torch
        from PIL import Image
        from huggingface_hub import hf_hub_download
        from libreyolo.models.moge3.model import LibreMoGe3
        from libreyolo.models.moge3.utils import preprocess_numpy, recover_geometry, pixel_intrinsics
        report['software'] = {'torch': torch.__version__, 'numpy': np.__version__,
                              'python': sys.version, 'mps_built': torch.backends.mps.is_built(),
                              'mps_available': torch.backends.mps.is_available(),
                              'mps_fallback_env': os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')}
        device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        report['selected_device'] = device
        report['camera_solve_device'] = 'cpu'
        if device == 'mps':
            torch.mps.set_per_process_memory_fraction(0.8)
            report['mps_memory_fraction_guard'] = 0.8
            report['mps_recommended_max_memory_bytes'] = torch.mps.recommended_max_memory()
        torch.set_num_threads(2)
        torch.manual_seed(0)
        model_path = Path(hf_hub_download('Ruicheng/moge-3-vitl', 'model.pt', revision=MODEL_REV))
        if sha(model_path) != MODEL_SHA:
            raise ValueError('Immutable model hash differs')
        report['checkpoint']['bytes'] = model_path.stat().st_size
        image_path = scratch / 'input.jpg'
        urllib.request.urlretrieve('https://raw.githubusercontent.com/microsoft/MoGe/' + OFFICIAL + '/' + IMAGE_PATH, image_path)
        if sha(image_path) != IMAGE_SHA:
            raise ValueError('Immutable input hash differs')
        rgb = Image.open(image_path).convert('RGB').resize((256, 192), Image.Resampling.LANCZOS)
        report['input']['rgb_sha256'] = hashlib.sha256(rgb.tobytes()).hexdigest()
        rgb.save(out / 'input.png')
        chw, ratio = preprocess_numpy(np.asarray(rgb), 112)
        if ratio != 1.0 or chw.shape != (3, 192, 256):
            raise ValueError('Original preprocessing geometry differs')
        report['input']['preprocessed_f32_sha256'] = hashlib.sha256(chw.tobytes()).hexdigest()
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
        report['checkpoint']['model_config'] = checkpoint.get('model_config')
        token_range = checkpoint['model_config']['num_tokens_range']
        report['within_checkpoint_token_range'] = token_range[0] <= args.num_tokens <= token_range[1]
        if args.num_tokens != 64 and not report['within_checkpoint_token_range']:
            raise ValueError('Declared qualification budget outside checkpoint range')
        weights = checkpoint.get('model', checkpoint.get('state_dict', checkpoint))
        if not isinstance(weights, dict):
            raise ValueError('Checkpoint state mapping missing')
        wrapper = LibreMoGe3(model_path=None, size='l', device='cpu', task='depth')
        selected = wrapper._prepare_state_dict(weights)
        incompatible = wrapper.model.load_state_dict(selected, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise ValueError('Checkpoint geometry/keys differ from full depth graph')
        report['strict_loaded_tensors'] = len(selected)
        del checkpoint, weights, selected
        gc.collect()
        net = wrapper.model.to(device).float().eval()
        image = torch.from_numpy(chw.copy()).unsqueeze(0).to(device)
        report['model_parameter_devices'] = sorted({str(p.device) for p in net.parameters()})
        report['model_parameter_dtypes'] = sorted({str(p.dtype) for p in net.parameters()})
        report['source_files'] = {name: sha(checkout / name) for name in (
            'libreyolo/models/moge3/model.py', 'libreyolo/models/moge3/nn.py',
            'libreyolo/models/moge3/sparse.py', 'libreyolo/models/moge3/utils.py',
            'libreyolo/models/moge2/nn.py', 'libreyolo/models/moge3/NOTICE')}
        save()
        for steps in (0, 1, 3):
            if device == 'mps':
                torch.mps.synchronize()
            start = time.monotonic()
            with torch.inference_mode():
                raw = net(image, num_tokens=args.num_tokens, refine_steps=steps)
                geometry = recover_geometry(raw['points'], raw['mask'], raw['metric_scale'])
                pixel_k = pixel_intrinsics(geometry['intrinsics'][0], 256, 192)
            if device == 'mps':
                torch.mps.synchronize()
            elapsed = time.monotonic() - start
            arrays = {key: value.detach().cpu().numpy() for key, value in geometry.items()}
            arrays['pixel_intrinsics'] = pixel_k.detach().cpu().numpy()
            arrays['affine_points'] = raw['points'].detach().cpu().numpy()
            arrays['mask_probability'] = raw['mask'].detach().cpu().numpy()
            arrays['metric_scale'] = raw['metric_scale'].detach().cpu().numpy()
            mask = arrays['mask'][0]
            depth = arrays['depth'][0]
            points = arrays['points'][0]
            if not mask.any() or mask.shape != (192, 256):
                raise ValueError('Missing valid depth support')
            if not np.isfinite(depth[mask]).all() or not (depth[mask] > 0).all():
                raise ValueError('Invalid supported depth')
            if not np.isfinite(points[mask]).all() or not np.isposinf(depth[~mask]).all():
                raise ValueError('Invalid point/mask support classes')
            if not np.isfinite(arrays['pixel_intrinsics']).all():
                raise ValueError('Nonfinite recovered camera')
            np.savez_compressed(out / ('refinement-' + str(steps) + '.npz'), **arrays)
            finite = depth[mask]
            report['runs'].append({'refine_steps': steps, 'wall_seconds': elapsed,
                'valid_pixels': int(mask.sum()), 'total_pixels': int(mask.size),
                'depth_valid_min': float(finite.min()), 'depth_valid_max': float(finite.max()),
                'depth_valid_median': float(np.median(finite)),
                'intrinsics_normalized': arrays['intrinsics'].tolist(),
                'intrinsics_pixels': arrays['pixel_intrinsics'].tolist(),
                'arrays': {key: {'shape': list(a.shape), 'dtype': str(a.dtype),
                    'sha256': hashlib.sha256(a.tobytes()).hexdigest(),
                    'nan': int(np.isnan(a).sum()), 'positive_inf': int(np.isposinf(a).sum()),
                    'negative_inf': int(np.isneginf(a).sum())} for key, a in arrays.items()}})
            if device == 'mps':
                report['runs'][-1]['mps_current_allocated_bytes'] = torch.mps.current_allocated_memory()
                report['runs'][-1]['mps_driver_allocated_bytes'] = torch.mps.driver_allocated_memory()
            save()
        report['peak_rss_native_units'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report['peak_rss_units'] = 'bytes' if sys.platform == 'darwin' else 'KiB'
        report['status'] = 'bounded_complete_model_evaluated'
        report['apple_complete_model_executed'] = device == 'mps'
        report['native_runtime_qualified'] = False
        report['reconstruction_quality_qualified'] = False
    except BaseException as error:
        report['status'] = 'failed'
        report['error_type'] = type(error).__name__
        report['error'] = str(error)
        raise
    finally:
        save()
        print('MOGE3_REPORT_JSON ' + json.dumps(report, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
