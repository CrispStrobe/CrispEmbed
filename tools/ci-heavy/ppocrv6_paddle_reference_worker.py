#!/usr/bin/env python3
"""Hosted independent Paddle forwards after exact checkpoint/observer admission."""
import ast
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import traceback
import types

from ppocrv6_paddle_bootstrap import ROOT, FILES, admit, authenticate, digest, graph_manifest
from ppocrv6_paddle_reference import PAYLOADS, SOURCES, LINE, LINE_SHA
from ppocrv6_paddle_probe import STAGES, instrument


def emitted_mask(ids):
    return [int(value != 0 and (i == 0 or value != ids[i - 1])) for i, value in enumerate(ids)]


def validate_native_decisions(ids, rows):
    mask = emitted_mask(ids)
    if (len(rows) != len(ids) or any(len(row) != 3 or row[0] != i for i, row in enumerate(rows))
            or [row[1] for row in rows] != ids or [row[2] for row in rows] != mask):
        raise ValueError('Retained logit argmax/CTC emission decision closure failed')
    return mask


def text_metrics(actual, expected):
    def distance(left, right):
        previous = list(range(len(right) + 1))
        for i, x in enumerate(left, 1):
            current = [i]
            for j, y in enumerate(right, 1):
                current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (x != y)))
            previous = current
        return previous[-1]
    errors = distance(actual, expected)
    words, reference_words = actual.split(), expected.split()
    word_errors = distance(words, reference_words)
    return {'characters': len(actual), 'reference_characters': len(expected), 'character_errors': errors,
            'CER': errors / max(len(expected), 1), 'words': len(words), 'word_errors': word_errors,
            'WER': word_errors / max(len(reference_words), 1), 'normalization': 'case-preserving; Unicode code points; whitespace word split'}


def main():
    report = {'schema': 1, 'status': 'failed', 'phase': 'admission', 'trained_forward_count': 0,
              'synthetic_forward_count': 0, 'native_forward_count': 0, 'arms': {}, 'arrays': {}, 'same_weights_proven': False}
    out = None
    try:
        scratch, requested_out, head = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
        admit(os.environ, subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())
        if head != os.environ['GITHUB_SHA']:
            raise ValueError('Worker source identity differs')
        out = requested_out
        def save():
            (out / 'reference-result.json').write_text(json.dumps(report, indent=2) + '\n')
        model = scratch / 'official'
        for name, (size, sha) in FILES.items():
            authenticate(model / name, size, sha)
        for name, (_, _, size, sha) in PAYLOADS.items():
            authenticate(scratch / name, size, sha)
        for name, (_, size, sha) in SOURCES.items():
            authenticate(scratch / name, size, sha)
        if digest(ROOT / LINE) != LINE_SHA:
            raise ValueError('Frozen line image differs')
        serialized = graph_manifest((model / 'inference.json').read_bytes())
        probe_graph, probe_index = instrument((model / 'inference.json').read_bytes())
        (out / 'probe-index.json').write_text(json.dumps(probe_index, indent=2) + '\n')
        import numpy as np
        import cv2
        import paddle
        import yaml
        from gguf import GGUFReader
        from paddle import inference
        from ppocrv6_paddle_archive import STAGES as NATIVE_STAGES, REFERENCE, validate_selected
        from ppocrv6_paddle_weights import compare_weights

        if paddle.__version__ != '3.3.1' or np.__version__ != '1.26.4' or paddle.is_compiled_with_cuda():
            raise ValueError('Runtime identity differs')
        paddle.set_device('cpu')
        paddle.enable_static()
        report['runtime'] = {'paddle': paddle.__version__, 'numpy': np.__version__, 'opencv': cv2.__version__,
                             'python': sys.version, 'threads': 2, 'device': paddle.device.get_device()}
        archive = scratch / 'archive'
        index = json.loads((archive / 'archive-index.json').read_text())
        for name, row in index['members'].items():
            authenticate(archive / name, row['bytes'], row['sha256'])
        arms = validate_selected(archive, index['members'])
        reference = {t.name: np.array(t.data, copy=True).reshape(-1) for t in GGUFReader(str(archive / REFERENCE)).tensors}
        if not set(NATIVE_STAGES['scalar']) <= set(reference):
            raise ValueError('Frozen reference shape/count inventory incomplete')
        for key, count in NATIVE_STAGES['scalar'].items():
            if reference[key].size != count:
                raise ValueError('Frozen reference count differs: ' + key)
        if digest(arms['scalar']['stages']['ppocrv6.input']) != digest(arms['graph']['stages']['ppocrv6.input']):
            raise ValueError('Archived scalar/graph input bytes differ')
        native_input = np.fromfile(arms['scalar']['stages']['ppocrv6.input'], dtype='<f4').reshape(1, 3, 48, 852)
        report['archived_native_decision_closure'] = {}
        for native_arm in arms:
            logits = np.fromfile(arms[native_arm]['logits'], dtype='<f4').reshape(1, 106, 6906)
            if not np.isfinite(logits).all():
                raise ValueError('Nonfinite archived native logits')
            ids = logits[0].argmax(axis=-1).tolist()
            decisions = [list(map(int, row.split('\t'))) for row in arms[native_arm]['decisions'].read_text().splitlines()]
            mask = validate_native_decisions(ids, decisions)
            report['archived_native_decision_closure'][native_arm] = {'ids': ids, 'emitted_mask': mask,
                'decision_file_sha256': digest(arms[native_arm]['decisions']), 'exact_ids_and_mask': True}
        # Load all original tensors into a fresh scope before admitting any forward.
        scope = paddle.static.Scope()
        executor = paddle.static.Executor(paddle.CPUPlace())
        report['phase'] = 'checkpoint-ledger'
        save()
        with paddle.static.scope_guard(scope):
            program, feeds, fetches = paddle.static.load_inference_model(str(model / 'inference'), executor)
            parameters = [v for v in program.list_vars() if v.is_parameter or v.get_defining_op().name() == 'builtin.parameter']
            if len(parameters) != 90 or {v.name for v in parameters} != set(serialized['parameters']):
                raise ValueError('Loaded original inventory differs')
            official = {}
            for variable in parameters:
                array = np.array(scope.find_var(variable.name).get_tensor(), copy=True)
                if (array.dtype != np.dtype('float32') or list(array.shape) != serialized['parameters'][variable.name]['shape']
                        or not np.isfinite(array).all()):
                    raise ValueError('Original parameter invalid: ' + variable.name)
                official[variable.name] = array
            ledger = compare_weights(official, scratch / 'model.safetensors', scratch / 'PP-OCRv6_tiny_rec-f32.gguf')
        (out / 'weight-ledger.json').write_text(json.dumps(ledger, indent=2) + '\n')
        if ledger['status'] != 'passed' or not ledger['same_weights_proven']:
            raise ValueError('Complete exact checkpoint ledger failed; zero trained forwards admitted')
        report['same_weights_proven'] = True
        dictionary = yaml.safe_load((model / 'inference.yml').read_text())['PostProcess']['character_dict']
        dictionary = list(map(str, dictionary))
        dictionary_file = scratch / 'dictionary.txt'
        dictionary_file.write_text('\n'.join(dictionary) + '\n')
        gguf = GGUFReader(str(scratch / 'PP-OCRv6_tiny_rec-f32.gguf'))
        field = gguf.fields['tokenizer.ggml.tokens']
        native_dictionary = [field.parts[i].tobytes().decode('utf-8') for i in field.data]
        if native_dictionary != dictionary + [' '] or len(dictionary) != 6904:
            raise ValueError('Original/GGUF dictionary order differs')
        decoder_tree = ast.parse((scratch / 'rec_postprocess.py').read_text())
        classes = [n for n in decoder_tree.body if isinstance(n, ast.ClassDef) and n.name in ('BaseRecLabelDecode', 'CTCLabelDecode')]
        if len(classes) != 2:
            raise ValueError('Original CTC class inventory differs')
        namespace = {'np': np, 'paddle': paddle, 'os': os, 're': re}
        exec(compile(ast.Module(body=classes, type_ignores=[]), 'authenticated-original-CTC', 'exec'), namespace)
        decoder = namespace['CTCLabelDecode'](character_dict_path=str(dictionary_file), use_space_char=True)
        preprocess_tree = ast.parse((scratch / 'predict_rec.py').read_text())
        recognizer = next(n for n in preprocess_tree.body if isinstance(n, ast.ClassDef) and n.name == 'TextRecognizer')
        method = next(n for n in recognizer.body if isinstance(n, ast.FunctionDef) and n.name == 'resize_norm_img')
        pre_namespace = {'np': np, 'cv2': cv2, 'math': math}
        exec(compile(ast.Module(body=[method], type_ignores=[]), 'authenticated-original-preprocess', 'exec'), pre_namespace)
        image = cv2.imread(str(ROOT / LINE), cv2.IMREAD_COLOR)
        if image is None or list(image.shape) != [45, 799, 3] or image.dtype != np.uint8:
            raise ValueError('Frozen official image decode differs')
        pre_context = types.SimpleNamespace(rec_image_shape=[3, 48, 320], rec_algorithm='SVTR_LCNet', use_onnx=False)
        ratio = max(320.0 / 48, image.shape[1] / float(image.shape[0]))
        official_input = pre_namespace['resize_norm_img'](pre_context, image, ratio)[None]
        inputs = {'archived-native-input': native_input, 'official-image': official_input}
        def dump_array(path, array):
            if array.dtype not in (np.dtype('float32'), np.dtype('float64')):
                raise ValueError('Unexpected captured array dtype')
            array.tofile(path)
            report['arrays'][str(path.relative_to(out))] = {'shape': list(array.shape), 'dtype': str(array.dtype),
                'bytes': path.stat().st_size, 'sha256': digest(path)}
        def metrics(a, b):
            if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError('No flattened comparison across shapes/nonfinite arrays')
            x, y = a.astype(np.float64).reshape(-1), b.astype(np.float64).reshape(-1)
            delta = x - y
            nx, ny = float(np.linalg.norm(x)), float(np.linalg.norm(y))
            return {'count': x.size, 'shape': list(a.shape), 'cosine': float(np.dot(x, y) / max(nx * ny, 1e-30)),
                    'max_absolute': float(np.abs(delta).max()), 'MAE': float(np.abs(delta).mean()),
                    'rms': float(np.sqrt(np.mean(delta ** 2))), 'left_norm': nx, 'right_norm': ny,
                    'left_min': float(x.min()), 'left_max': float(x.max()), 'right_min': float(y.min()), 'right_max': float(y.max()),
                    'byte_equal': a.dtype == b.dtype and a.tobytes() == b.tobytes()}
        if list(official_input.shape) != [1, 3, 48, 852] or official_input.dtype != np.float32:
            raise ValueError('Original resize source geometry differs from frozen native comparison')
        report['preprocessing'] = {'original_method_sha256': SOURCES['predict_rec.py'][2], 'max_wh_ratio': ratio,
                                  'context': vars(pre_context), 'comparison_to_native_input': metrics(official_input, native_input),
                                  'byte_equal': official_input.tobytes() == native_input.tobytes()}
        for name, array in inputs.items():
            dump_array(out / (name + '.input.f32'), array)
        frozen = {'input_sha256': {name: digest(out / (name + '.input.f32')) for name in inputs},
                  'probe_sha256': __import__('hashlib').sha256(json.dumps(probe_graph).encode()).hexdigest(),
                  'weight_ledger_sha256': digest(out / 'weight-ledger.json'), 'profile': {'CPU': 2, 'oneDNN': False, 'IR_optim': False},
                  'stage_keys': {k: list(v) for k, v in NATIVE_STAGES.items()}, 'max_trained_forwards': 6,
                  'neutrality': 'byte-exact final probabilities and original CTC output per arm; stop first failure',
                  'cosine_floor': 0.999, 'logit_cosine_floor': 0.9999, 'text': 'Die nächste Sitzung beginnt am Donnerstag um neun Uhr.'}
        (out / 'forward-admission.json').write_text(json.dumps(frozen, indent=2) + '\n')
        # One synthetic primitive execution proves assign owns pre-mutation data.
        report['phase'] = 'synthetic-snapshot-ownership'
        save()
        mini, startup = paddle.static.Program(), paddle.static.Program()
        with paddle.static.program_guard(mini, startup):
            x = paddle.static.data(name='snapshot_ownership_input', shape=[1, 2], dtype='float32')
            copied = paddle.assign(x)
            mutated = paddle.assign(x + 1.0, output=x)
        source = np.array([[2.0, -3.0]], dtype=np.float32)
        with paddle.static.scope_guard(paddle.static.Scope()):
            report['synthetic_forward_count'] += 1
            observed = executor.run(mini, feed={'snapshot_ownership_input': source.copy()}, fetch_list=[copied, mutated, x])
        report['synthetic_ownership'] = {'source': source.tolist(), 'observed': [np.asarray(value).tolist() for value in observed], 'passed': False}
        if (observed[0].tobytes() != source.tobytes() or observed[1].tobytes() != (source + 1).tobytes()
                or observed[2].tobytes() != (source + 1).tobytes()):
            raise ValueError('Producer-time assign ownership / borrowed alias negative control failed')
        report['synthetic_ownership'].update(passed=True, snapshot_preserved=True, late_alias_observed_mutation=True)
        probe = scratch / 'probe'
        probe.mkdir(exist_ok=True)
        (probe / 'inference.json').write_text(json.dumps(probe_graph))
        # Exact immutable original parameters; no rewritten/regenerated weights.
        (probe / 'inference.pdiparams').symlink_to(model / 'inference.pdiparams')
        def configuration():
            config = inference.Config(str(model / 'inference.json'), str(model / 'inference.pdiparams'))
            config.disable_gpu()
            config.disable_mkldnn()
            config.set_cpu_math_library_num_threads(2)
            config.switch_ir_optim(False)
            effective = {'GPU': config.use_gpu(), 'XPU': config.use_xpu(), 'oneDNN': config.mkldnn_enabled(), 'IR_optim': config.ir_optim()}
            if any(effective.values()):
                raise ValueError('Effective predictor profile differs')
            return config
        report['phase'] = 'original-and-probe-constructors'
        save()
        predictor = inference.create_predictor(configuration())
        on_scope = paddle.static.Scope()
        with paddle.static.scope_guard(on_scope):
            on_program, on_feeds, on_fetches = paddle.static.load_inference_model(str(probe / 'inference'), executor)
            if len(on_fetches) != 17 or len(on_feeds) != 1:
                raise ValueError('Owning-fetch inventory differs')
            on_parameters = [v for v in on_program.list_vars()
                             if v.is_parameter or v.get_defining_op().name() == 'builtin.parameter']
            if len(on_parameters) != 90 or {v.name for v in on_parameters} != set(official):
                raise ValueError('Probe loaded parameter inventory differs')
            for variable in on_parameters:
                actual = np.array(on_scope.find_var(variable.name).get_tensor(), copy=True)
                if (actual.shape != official[variable.name].shape or actual.dtype != official[variable.name].dtype
                        or actual.tobytes() != official[variable.name].tobytes()):
                    raise ValueError('Probe loaded parameter bytes differ: ' + variable.name)
        report['probe_parameter_census'] = {'count': 90, 'byte_equal_to_original': True}
        def describe(probabilities):
            if (probabilities.shape != (1, 106, 6906) or not np.isfinite(probabilities).all()
                    or probabilities.min() < 0 or probabilities.max() > 1):
                raise ValueError('Original probability inventory/finite/range invalid')
            decoded = decoder(probabilities.copy())
            ids = probabilities[0].argmax(axis=-1).tolist()
            return {'text': decoded[0][0], 'CTC_emission_probability_mean': float(decoded[0][1]), 'ids': ids,
                    'emitted_mask': emitted_mask(ids), 'quality': text_metrics(decoded[0][0], frozen['text'])}
        def neutral(left, right, name):
            if left.shape != right.shape or left.dtype != right.dtype or left.tobytes() != right.tobytes() or describe(left) != describe(right):
                raise ValueError('Strict final probability/ID/text neutrality failed: ' + name)
        def forward(phase, callable_forward):
            if report['trained_forward_count'] >= 6:
                raise ValueError('Trained forward bound exceeded')
            report['phase'] = phase
            report['trained_forward_count'] += 1
            save()
            result = callable_forward()
            return result
        for arm, input_array in inputs.items():
            arm_report = {'status': 'failed', 'input_sha256': frozen['input_sha256'][arm], 'neutrality': False}
            report['arms'][arm] = arm_report
            folder = out / arm
            folder.mkdir(exist_ok=True)
            def predictor_forward():
                names = predictor.get_input_names()
                output_names = predictor.get_output_names()
                if len(names) != 1 or len(output_names) != 1:
                    raise ValueError('Original predictor feed/output inventory differs')
                predictor.get_input_handle(names[0]).copy_from_cpu(input_array.copy())
                predictor.run()
                return predictor.get_output_handle(output_names[0]).copy_to_cpu().copy()
            original_probs = forward(arm + ':original-predictor', predictor_forward)
            dump_array(folder / 'original-probabilities.f32', original_probs)
            arm_report['original'] = describe(original_probs)
            def executor_forward():
                with paddle.static.scope_guard(scope):
                    return np.array(executor.run(program, feed={feeds[0]: input_array.copy()}, fetch_list=fetches)[0], copy=True)
            off_probs = forward(arm + ':Executor-OFF', executor_forward)
            dump_array(folder / 'off-probabilities.f32', off_probs)
            arm_report['off'] = describe(off_probs)
            neutral(original_probs, off_probs, arm + ':predictor/Executor-OFF')
            def observer_forward():
                with paddle.static.scope_guard(on_scope):
                    return [np.array(value, copy=True) for value in executor.run(on_program, feed={on_feeds[0]: input_array.copy()}, fetch_list=on_fetches)]
            values = forward(arm + ':Executor-owning-fetch-ON', observer_forward)
            dump_array(folder / 'on-probabilities.f32', values[0])
            # Preserve raw unqualified snapshots even when the neutrality gate fails.
            snapshots = {row['name']: value for row, value in zip(probe_index, values[1:])}
            for name, value in snapshots.items():
                dump_array(folder / (name + '.f32'), value)
            arm_report['on'] = describe(values[0])
            neutral(original_probs, values[0], arm + ':Executor-owning-fetch-ON')
            arm_report['neutrality'] = True
            neutral(original_probs, snapshots['probabilities'], arm + ':producer-time-probability-copy')
            if snapshots['input'].tobytes() != input_array.tobytes():
                raise ValueError('Input snapshot differs')
            arm_report['native_comparisons'] = {}
            failures = []
            if arm_report['original']['text'] != frozen['text']:
                failures.append(arm + ':exact-German-text')
            for native_arm, stage_counts in NATIVE_STAGES.items():
                stage_results = {}
                first_nonexact = None
                first_budget_failure = None
                for name in STAGES:
                    key = 'ppocrv6.' + name
                    if key not in stage_counts:
                        continue
                    count = stage_counts[key]
                    actual = snapshots[name]
                    template = next(row['type']['D'][1] for row in probe_index if row['name'] == name)
                    shape = list(template)
                    shape[0] = 1
                    fixed = math.prod(d for d in shape if d > 0)
                    if shape.count(-1) != 1:
                        raise ValueError('Expected exactly one dynamic nonbatch axis: ' + name)
                    if count % fixed:
                        raise ValueError('Nonintegral frozen semantic shape: ' + name)
                    shape[shape.index(-1)] = count // fixed
                    if list(actual.shape) != shape:
                        raise ValueError('Semantic shape/layout differs: ' + key)
                    native = np.fromfile(arms[native_arm]['stages'][key], dtype='<f4').reshape(shape)
                    result = metrics(actual, native)
                    stage_results[key] = result
                    if not result['byte_equal'] and first_nonexact is None:
                        first_nonexact = {'stage': key, 'metrics': result}
                    if result['cosine'] < (0.9999 if name == 'logits' else 0.999):
                        failures.append(native_arm + ':' + key)
                        if first_budget_failure is None:
                            first_budget_failure = {'stage': key, 'metrics': result}
                native_logits = np.fromfile(arms[native_arm]['logits'], dtype='<f4').reshape(1, 106, 6906)
                logits64 = native_logits.astype(np.float64)
                stable = np.exp(logits64 - logits64.max(axis=-1, keepdims=True))
                stable /= stable.sum(axis=-1, keepdims=True)
                native_decoded = describe(stable)
                stage_results['derived_native_probabilities'] = metrics(original_probs, stable)
                stage_results['native_decoded_from_retained_logits'] = native_decoded
                stage_results['first_nonexact_stage'] = first_nonexact
                stage_results['first_budget_failure'] = first_budget_failure
                stage_results['argmax_id_difference_count'] = sum(a != b for a, b in zip(arm_report['original']['ids'], native_decoded['ids']))
                stage_results['cross_backbone_CTC_mean_absolute_difference'] = abs(arm_report['original']['CTC_emission_probability_mean'] - native_decoded['CTC_emission_probability_mean'])
                if native_decoded['text'] != frozen['text']:
                    failures.append(native_arm + ':archived-native-text')
                arm_report['native_comparisons'][native_arm] = stage_results
            arm_report['failures'] = failures
            arm_report['status'] = 'failed' if failures else 'passed'
            save()
            if failures:
                raise ValueError('Unchanged stage budget failed: ' + ','.join(failures))
        for name, (size, sha) in FILES.items():
            authenticate(model / name, size, sha)
        report.update(status='passed', phase='complete', limits=['One frozen line / CPU profile only; no page/other-backend/calibration qualification.',
                      'Official-image input preprocessing and native-input operator-isolation remain separately attributed.',
                      'Cross-backbone probability/CTC-mean drift is reported, not covered by native same-logit 1e-6 contract.'])
    except BaseException as error:
        report.update(error=type(error).__name__ + ': ' + str(error), traceback=traceback.format_exc())
    finally:
        if out is not None:
            (out / 'reference-result.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2))
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    sys.exit(main())
