#!/usr/bin/env python3
"""Closed tiny checkpoint ledger. Numerical imports occur only in hosted caller.

No model execution, artifact generation, tolerance or shape-based matching.
Exact comparisons are admission controls; failed rows retain numerical errors.
"""
import hashlib
import math
import os
from pathlib import Path
import struct
import subprocess

CONVERTER_SHA256 = 'f3137c73bd32083fda1bee43d632e79f8665b425850d4643f64a7a8f73df7240'
BLOCKS = (
    (0, 0, 43, 44, 45, (4, 5)), (1, 0, 47, 48, 49, ()),
    (2, 0, 50, 51, 52, ()), (2, 1, 54, 55, 56, (17, 18)),
    (2, 2, 58, 59, 60, ()), (3, 0, 61, 62, 63, ()),
    (3, 1, 65, 66, 67, (30, 31)), (3, 2, 69, 70, 71, ()),
    (3, 3, 73, 74, 75, ()),
)


def expected_official_names():
    names = set()
    for index in (0, 1):
        names.add(f'conv2d_{index}.w_0')
        for prefix in (f'batch_norm2d_{index}', f'batch_norm1d_{index}'):
            names.update(prefix + '.' + suffix for suffix in ('w_0', 'b_0', 'w_1', 'w_2'))
        names.add(f'conv1d_{index}.w_0')
        names.update(f'linear_{index}.' + suffix for suffix in ('w_0', 'b_0'))
    for _, _, dw, cm1, cm2, se in BLOCKS:
        for number in (dw, cm1, cm2, *se):
            names.update(f'conv2d_{number}.' + suffix for suffix in ('w_0', 'b_0'))
    return names


def unique_names(names, label):
    names = list(names)
    if any(not isinstance(name, str) or not name for name in names) or len(names) != len(set(names)):
        raise ValueError('Duplicate/invalid named inventory: ' + label)
    return set(names)


def closed_inventory(expected, actual, label):
    expected, actual = unique_names(expected, label + ' expected'), unique_names(actual, label + ' actual')
    if expected != actual:
        raise ValueError('Incomplete named inventory: ' + label + '; missing=' + repr(sorted(expected - actual))
                         + '; extra=' + repr(sorted(actual - expected)))


def omitted_zero_bias(payload, shape):
    """Production zero-omission guard, independently testable without NumPy.

    Accept signed zeros numerically, retain exact bytes and negative-zero count.
    The caller must pass actual little-endian F32 bytes, never rounded values.
    """
    if (not shape or any(not isinstance(size, int) or size <= 0 for size in shape)
            or len(payload) != math.prod(shape) * 4):
        raise ValueError('Invalid omitted-bias F32 shape/bytes')
    values = [value[0] for value in struct.iter_unpack('<f', payload)]
    if any(not math.isfinite(value) or value != 0.0 for value in values):
        raise ValueError('Omitted bias must contain only actual finite F32 zeros')
    return {'shape': list(shape), 'dtype': 'float32', 'bytes': len(payload),
            'sha256': hashlib.sha256(payload).hexdigest(), 'finite': True,
            'negative_zero_count': sum(bits[0] == 0x80000000 for bits in struct.iter_unpack('<I', payload)),
            'exact_bytes_to_positive_zero': payload == b'\x00' * len(payload),
            'exact_values_to_zero': True}


def compare_weights(official, safetensors_path, gguf_path):
    """Return JSON-safe ledger; status=failed forbids subsequent forwards.

    official maps original serialized parameter names to loaded CPU ndarrays.
    Native source must be the retained F32 GGUF, never a dequantized substitute.
    """
    # Admission precedes every numerical import, model read or converter import.
    from ppocrv6_paddle_bootstrap import ROOT, admit
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    admit(os.environ, head)
    import numpy as np
    from safetensors.numpy import load_file
    from gguf import GGUFReader, GGMLQuantizationType

    report = {'schema': 1, 'status': 'failed', 'same_weights_proven': False,
              'comparison': 'exact F32 values; signed-zero byte differences explicitly reported; no tolerance',
              'converter_sha256': CONVERTER_SHA256, 'rows': [], 'errors': [], 'zero_bias_omissions': [],
              'limits': ['Checkpoint ledger only; no graph/output/preprocessing parity.',
                         'Deployment folding may change rounding; a nonzero row is retained as failure.',
                         'No fixed GGUF tensor count or inferred six-tensor omission is accepted.']}
    errors = report['errors']
    used_official, used_safe = set(), set()

    def file_sha(path):
        h = hashlib.sha256()
        with Path(path).open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(block)
        return h.hexdigest()

    def info(array):
        a = np.asarray(array)
        return {'shape': list(a.shape), 'dtype': str(a.dtype), 'elements': int(a.size),
                'bytes': int(a.nbytes), 'sha256': hashlib.sha256(a.tobytes(order='C')).hexdigest(),
                'finite': bool(np.isfinite(a).all()),
                'negative_zero_count': int(np.count_nonzero((a == 0) & np.signbit(a)))}

    def compare(label, left, right, sources, transform):
        a, b = np.asarray(left), np.asarray(right)
        row = {'name': label, 'sources': sources, 'transform': transform,
               'left': info(a), 'right': info(b), 'exact': False, 'exact_values': False,
               'exact_bytes': bool(a.shape == b.shape and a.dtype == b.dtype
                                   and a.tobytes(order='C') == b.tobytes(order='C'))}
        if (a.shape == b.shape and a.dtype == b.dtype == np.dtype('float32')
                and np.isfinite(a).all() and np.isfinite(b).all()):
            delta = a.astype(np.float64) - b.astype(np.float64)
            row.update(max_absolute=float(np.max(np.abs(delta))) if delta.size else 0.0,
                       rms=float(np.sqrt(np.mean(delta * delta))) if delta.size else 0.0,
                       exact=bool(np.isfinite(a).all() and np.isfinite(b).all()
                                  and np.array_equal(a, b)))
            row['exact_values'] = row['exact']
        report['rows'].append(row)
        if not row['exact']:
            errors.append('Nonexact checkpoint row: ' + label)

    def original(name):
        used_official.add(name)
        return official[name]

    def safe(name):
        used_safe.add(name)
        return source[name]

    def bn(prefix, original_prefix):
        for suffix, old in [('weight', 'w_0'), ('bias', 'b_0'),
                            ('running_mean', 'w_1'), ('running_var', 'w_2')]:
            name, old_name = prefix + '.' + suffix, original_prefix + '.' + old
            compare(name, original(old_name), safe(name), [old_name, name], 'identity BN vector')

    # Exact operation ordering/dtypes of the frozen converter's _fuse.
    def fold(weight, bias, norm):
        gamma, beta = safe(norm + '.weight'), safe(norm + '.bias')
        mean, var = safe(norm + '.running_mean'), safe(norm + '.running_var')
        scale = gamma / np.sqrt(var + 1e-5)
        shape = [1] * weight.ndim
        shape[0] = scale.shape[0]
        centered = (np.zeros_like(mean) if bias is None else bias) - mean
        return weight * scale.reshape(shape), centered * scale + beta

    def conv(prefix, number, has_bn):
        wname, bname = prefix + '.weight', prefix + '.bias'
        weight = safe(wname)
        bias = safe(bname) if bname in source else None
        if has_bn:
            weight, bias = fold(weight, bias, prefix[:-len('.convolution')] + '.normalization')
        old_w, old_b = 'conv2d_' + str(number) + '.w_0', 'conv2d_' + str(number) + '.b_0'
        compare(wname, original(old_w), weight, [old_w, wname], 'converter F32 Conv/BN fold' if has_bn else 'identity OIHW')
        if bias is None:
            # HF Ref.conv and native apply_conv explicitly use zero when absent.
            # Omission is justified only by an exact all-zero original bias.
            actual_bias = np.asarray(original(old_b))
            if actual_bias.dtype != np.dtype('float32'):
                raise ValueError('Omitted original bias is not actual F32: ' + old_b)
            omission = omitted_zero_bias(actual_bias.astype('<f4', copy=False).tobytes(order='C'), list(actual_bias.shape))
            report['zero_bias_omissions'].append(dict(omission, original=old_b, absent_safetensors=bname))
            bias = np.zeros_like(actual_bias)
            transform = 'explicit absent HF bias = zero; require original bias exactly zero'
        else:
            transform = 'converter F32 folded bias' if has_bn else 'identity bias'
        compare(bname, original(old_b), bias, [old_b, bname], transform)

    def attempt(label, call):
        try:
            call()
        except (KeyError, ValueError, TypeError) as error:
            errors.append(label + ': ' + str(error))

    try:
        converter = Path(__file__).resolve().parents[2] / 'models/convert-ppocrv6-to-gguf.py'
        if file_sha(converter) != CONVERTER_SHA256:
            raise ValueError('Frozen converter source differs')
        source = load_file(str(safetensors_path))
        closed_inventory(expected_official_names(), official, 'original 90 parameters')
        reader = GGUFReader(str(gguf_path))
        unique_names((tensor.name for tensor in reader.tensors), 'GGUF tensor names')
        native = {}
        for tensor in reader.tensors:
            if tensor.name in native or tensor.tensor_type != GGMLQuantizationType.F32:
                raise ValueError('Duplicate/non-F32 GGUF tensor: ' + tensor.name)
            native[tensor.name] = tensor.data
        report['inputs'] = {'safetensors_sha256': file_sha(safetensors_path),
                            'GGUF_sha256': file_sha(gguf_path)}
        report['inventory'] = {'official': {k: info(v) for k, v in sorted(official.items())},
                               'safetensors': {k: info(v) for k, v in sorted(source.items())},
                               'GGUF': {k: info(v) for k, v in sorted(native.items())}}
        if len(official) != 90:
            errors.append('Original loaded parameter count differs from 90')
        # Original stems have unmerged BN; compare their raw constituents.
        for index in (0, 1):
            prefix = 'model.backbone.encoder.convolution.conv' + str(index + 1)
            old_w = 'conv2d_' + str(index) + '.w_0'
            attempt(prefix, lambda p=prefix, o=old_w: compare(p, original(o), safe(p + '.convolution.weight'),
                    [o, p + '.convolution.weight'], 'identity stem OIHW'))
            attempt(prefix + '.BN', lambda p=prefix, i=index: bn(p + '.normalization', 'batch_norm2d_' + str(i)))
            if prefix + '.convolution.bias' in source:
                attempt(prefix + '.bias', lambda p=prefix: compare(p + '.convolution.bias',
                        safe(p + '.convolution.bias'), np.zeros(24 if p.endswith('1') else 48, np.float32),
                        [p + '.convolution.bias'], 'original bias-free stem requires explicit HF bias zero'))
        for stage, block, dw, cm1, cm2, se in BLOCKS:
            prefix = f'model.backbone.encoder.blocks.{stage}.blocks.{block}'
            raw, wrapped = prefix + '.token_conv', prefix + '.token_conv.convolution'
            if (raw + '.weight' in source) == (wrapped + '.weight' in source):
                errors.append('Expected exactly one explicit depthwise spelling: ' + prefix)
            else:
                attempt(prefix + '.DW', lambda r=raw, w=wrapped, n=dw: conv(r if r + '.weight' in source else w, n, r + '.weight' not in source))
            for channel, number in ((1, cm1), (2, cm2)):
                attempt(prefix + f'.CM{channel}', lambda p=prefix, c=channel, n=number: conv(p + f'.channel_conv{c}.convolution', n, True))
            for position, number in zip((0, 2), se):
                attempt(prefix + f'.SE{position}', lambda p=prefix, pos=position, n=number: conv(p + f'.token_squeeze_excitation.convolutions.{pos}', n, False))
        for index in (0, 1):
            old, new = 'conv1d_' + str(index) + '.w_0', 'head.conv' + str(index + 1) + '.weight'
            attempt(new, lambda o=old, n=new: compare(n, original(o), safe(n), [o, n], 'identity OIK'))
            attempt(new + '.BN', lambda i=index: bn('head.norm' + str(i + 1), 'batch_norm1d_' + str(i)))
            old, new = 'linear_' + str(index), 'head.fc' + str(index + 1)
            attempt(new + '.weight', lambda o=old, n=new: compare(n + '.weight', original(o + '.w_0').T,
                    safe(n + '.weight'), [o + '.w_0', n + '.weight'], 'Paddle [in,out] transpose to HF [out,in]'))
            attempt(new + '.bias', lambda o=old, n=new: compare(n + '.bias', original(o + '.b_0'),
                    safe(n + '.bias'), [o + '.b_0', n + '.bias'], 'identity FC bias'))

        # Reproduce the actual converter for every source key, including all
        # tensors outside the expected mapping, so extras cannot disappear.
        from importlib.util import spec_from_file_location, module_from_spec
        spec = spec_from_file_location('frozen_ppocrv6_converter', converter)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        data = {k: v.astype(np.float32, copy=False) for k, v in source.items()}
        converted, consumed = {}, set()
        for name, value in data.items():
            if not name.endswith('.convolution.weight'):
                continue
            stem = name[:-len('convolution.weight')]
            norm = stem + ('normalization.' if stem + 'normalization.weight' in data else 'norm.')
            if all(norm + key in data for key in ('weight', 'bias', 'running_mean', 'running_var')):
                bias_name = stem + 'convolution.bias'
                weight, bias = module._fuse(value, data.get(bias_name), data[norm + 'weight'],
                        data[norm + 'bias'], data[norm + 'running_mean'], data[norm + 'running_var'], 1e-5,
                        1 if 'head.conv_up.convolution.weight' in name else 0)
                converted[name], converted[bias_name] = weight, bias
                consumed.update((name, bias_name, norm + 'weight', norm + 'bias', norm + 'running_mean', norm + 'running_var'))
        converted.update((k, v) for k, v in data.items() if k not in consumed)
        expected_native = {}
        for name, value in sorted(converted.items()):
            short = module._short_name(name[6:] if name.startswith('model.') else name)
            key = 'rec.' + short
            unique_names([*expected_native, key], 'converter output names')
            if value.ndim == 4:
                value = value.reshape(value.shape[0], -1)
            expected_native[key] = value
            if key in native:
                compare(key, value, native[key], [name, key], 'frozen converter F32 output and GGUF row-major storage')
        report['coverage'] = {
            'official_unmapped': sorted(set(official) - used_official),
            'official_referenced_missing': sorted(used_official - set(official)),
            'safetensors_unmapped': sorted(set(source) - used_safe),
            'safetensors_referenced_missing': sorted(used_safe - set(source)),
            'GGUF_unmapped': sorted(set(native) - set(expected_native)),
            'GGUF_expected_missing': sorted(set(expected_native) - set(native)),
        }
        if any(report['coverage'].values()):
            errors.append('Incomplete closed checkpoint coverage')
        if not errors:
            report.update(status='passed', same_weights_proven=True,
                          byte_identical_after_declared_transforms=all(row['exact_bytes'] for row in report['rows']))
    except Exception as error:
        errors.append(type(error).__name__ + ': ' + str(error))
    return report
