#!/usr/bin/env python3
"""Child of the authenticated hosted bootstrap: constructor/parameter load only."""
import json
import os
from pathlib import Path
import sys

from ppocrv6_paddle_bootstrap import FILES, ROOT, admit, authenticate, digest, graph_manifest


def main():
    if len(sys.argv) != 4:
        raise ValueError('Expected authenticated model directory, output, source SHA')
    admit(os.environ, sys.argv[3])
    model, out = Path(sys.argv[1]), Path(sys.argv[2])
    # Reauthenticate all three inputs BEFORE importing Paddle or creating a scope.
    for name, (size, sha) in FILES.items():
        authenticate(model / name, size, sha)
    original = graph_manifest((model / 'inference.json').read_bytes())
    import hashlib
    import numpy as np
    import paddle
    from paddle import inference

    if paddle.__version__ != '3.3.1' or np.__version__ != '1.26.4' or paddle.is_compiled_with_cuda():
        raise ValueError('Unexpected CPU runtime identity')
    paddle.set_device('cpu')
    config = inference.Config(str(model / 'inference.json'), str(model / 'inference.pdiparams'))
    config.disable_gpu()
    config.disable_mkldnn()
    config.set_cpu_math_library_num_threads(2)
    config.switch_ir_optim(False)
    effective = {'use_gpu': config.use_gpu(), 'use_xpu': config.use_xpu(),
                 'oneDNN': config.mkldnn_enabled(), 'ir_optim': config.ir_optim()}
    if any(effective.values()) or paddle.device.get_device() != 'cpu':
        raise ValueError('Effective predictor profile is not isolated CPU/no-oneDNN/no-IR-optim')
    predictor = inference.create_predictor(config)
    predictor_info = {'inputs': predictor.get_input_names(), 'outputs': predictor.get_output_names(),
                      'profile': {'device': 'cpu', 'threads': 2, 'oneDNN': False, 'ir_optim': False},
                      'effective_config': effective, 'custom_device_enable_called': False,
                      'constructor_only': True, 'forward_count': 0}
    # This independent Scope is parameter loading, NOT Executor.run(inference_program).
    paddle.enable_static()
    scope = paddle.static.Scope()
    executor = paddle.static.Executor(paddle.CPUPlace())
    rows = []
    with paddle.static.scope_guard(scope):
        program, feeds, fetches = paddle.static.load_inference_model(str(model / 'inference'), executor)
        params = [v for v in program.list_vars()
                  if v.is_parameter or v.get_defining_op().name() == 'builtin.parameter']
        names = [v.name for v in params]
        if len(names) != 90 or len(set(names)) != 90 or set(names) != set(original['parameters']):
            raise ValueError('Loaded parameter inventory differs from serialized 90')
        for name in sorted(names):
            variable = scope.find_var(name)
            if variable is None:
                raise ValueError('Missing loaded scope parameter: ' + name)
            array = np.array(variable.get_tensor(), copy=True)
            expected = original['parameters'][name]
            if array.dtype != np.dtype('float32') or list(array.shape) != expected['shape'] or not np.isfinite(array).all():
                raise ValueError('Loaded parameter dtype/shape/finite mismatch: ' + name)
            payload = array.tobytes(order='C')
            rows.append({'name': name, 'shape': list(array.shape), 'dtype': str(array.dtype),
                         'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest(),
                         'finite_count': int(np.isfinite(array).sum()), 'elements': int(array.size)})
        softmax = [op for op in program.global_block().ops if op.name() == 'pd_op.softmax']
        if len(softmax) != 1 or softmax[0].attrs()['axis'] != 2:
            raise ValueError('Loaded softmax def-use differs')
        raw = softmax[0].operands_source()[0]
        probability = softmax[0].results()[0]
        if (raw.get_defining_op().name() != 'pd_op.add' or list(raw.shape) != [-1, -1, 6906]
                or list(probability.shape) != list(raw.shape) or len(fetches) != 1
                or fetches[0].get_defining_op().name() != 'pd_op.softmax'):
            raise ValueError('Loaded raw/probability/fetch Values unavailable')
        values = {'serialized_raw_ssa': 310, 'serialized_probability_ssa': 311,
                  'loaded_raw_producer': raw.get_defining_op().name(), 'loaded_probability_producer': probability.get_defining_op().name(),
                  'shape': list(raw.shape), 'dtype': str(raw.dtype), 'softmax_axis': 2,
                  'values_accessible': True, 'values_executed': False}
    for name, (size, sha) in FILES.items():
        authenticate(model / name, size, sha)
    report = {'schema': 1, 'status': 'passed', 'paddle': paddle.__version__, 'numpy': np.__version__,
              'predictor': predictor_info, 'parameter_count': len(rows), 'parameters': rows,
              'pir_values': values, 'feed_names': feeds, 'forward_count': 0,
              'parameter_loading_only': True, 'same_weights_proven': False,
              'output_neutrality_proven': False, 'probe_instrumentation_ready': False,
              'serialized_graph_sha256_after': digest(model / 'inference.json')}
    (out / 'loaded-census.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
