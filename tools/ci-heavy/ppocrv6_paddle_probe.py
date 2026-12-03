"""Pure serialized-PIR producer-time assign/fetch instrumentation."""
import copy
import json
from ppocrv6_paddle_bootstrap import graph_manifest

# Bound to inference.json b5b14770..., not an arbitrary model or positional tap.
STAGES = {
    'input': (91, 'data', [], ''),
    'stem1_pre': (93, 'batch_norm_', [92, 87, 86, 89, 88], '/PPLCNetV4/Sequential/Conv2D_BN/BatchNorm2D/'),
    'stem1': (99, 'gelu', [93], '/PPLCNetV4/Sequential/GELU/'),
    'stem2': (101, 'batch_norm_', [100, 82, 81, 84, 83], '/PPLCNetV4/Sequential/Conv2D_BN_1/BatchNorm2D/'),
    'block0_dw': (110, 'add', [107, 109], '/PPLCNetV4/Sequential_1/LCNetV4Block/Sequential/RepDWConv/Conv2D/'),
    'block0_cm1': (128, 'gelu', [127], '/PPLCNetV4/Sequential_1/LCNetV4Block/Sequential_1/GELU/'),
    'stage1': (133, 'add', [123, 132], '/PPLCNetV4/Sequential_1/LCNetV4Block/'),
    'stage2': (147, 'add', [137, 146], '/PPLCNetV4/Sequential_2/LCNetV4Block/'),
    'stage3': (201, 'add', [191, 200], '/PPLCNetV4/Sequential_3/LCNetV4Block_2/'),
    'stage4': (269, 'add', [259, 268], '/PPLCNetV4/Sequential_4/LCNetV4Block_3/'),
    'head_conv1': (290, 'hardswish', [284], '/MultiHead/CTCHead/Sequential/Hardswish/'),
    'head_conv2_pre': (298, 'squeeze', [296, 297], '/MultiHead/CTCHead/Sequential/Conv1D_1/'),
    'head_norm2': (299, 'batch_norm_', [298, 6, 5, 8, 7], '/MultiHead/CTCHead/Sequential/BatchNorm1D_1/'),
    'head_input': (306, 'transpose', [305], '/MultiHead/CTCHead/'),
    'logits': (310, 'add', [309, 1], '/MultiHead/CTCHead/Linear_1/'),
    'probabilities': (311, 'softmax', [310], '/MultiHead/CTCHead/'),
}
GRAPH_STAGES = set(STAGES) - {'block0_dw', 'block0_cm1', 'head_conv2_pre', 'head_norm2', 'probabilities'}


def instrument(data):
    graph_manifest(data)
    original = json.loads(data)
    result = copy.deepcopy(original)
    ops = result['program']['regions'][0]['blocks'][0]['ops']
    source_ops = copy.deepcopy(ops)
    producers = {}
    for op in ops:
        output = op.get('O', [])
        for value in [output] if isinstance(output, dict) else output:
            producers[value['%']] = (op, value)
    taps = {}
    for name, (ssa, kind, operands, scope) in STAGES.items():
        op, value = producers[ssa]
        attrs = {a['N']: a['AT']['D'] for a in op.get('A', [])} if op['#'] != 'p' else {}
        if (op['#'] != '1.' + kind or [v['%'] for v in op.get('I', [])] != operands
                or attrs.get('struct_name', '') != scope):
            raise ValueError('Semantic producer differs: ' + name)
        taps[ssa] = (name, value)
    new_ops, added, fetches, index = [], [], [], []
    next_id = max(producers) + 1
    for op in ops:
        new_ops.append(op)
        output = op.get('O', [])
        for value in [output] if isinstance(output, dict) else output:
            if value['%'] not in taps:
                continue
            name, _ = taps[value['%']]
            copied = copy.deepcopy(value)
            copied['%'] = next_id
            assigned = {'#': '1.assign', 'I': [{'%': value['%']}], 'O': [copied],
                        'A': [], 'OA': [{'N': 'persistable', 'AT': {'#': '0.a_array', 'D': [{'#': '0.a_bool', 'D': True}]}}]}
            new_ops.append(assigned)
            added.append(assigned)
            fetch_value = copy.deepcopy(copied)
            fetch_value['%'] = next_id + 1
            fetch = {'#': '1.fetch', 'I': [{'%': next_id}], 'O': [fetch_value],
                     'A': [{'N': 'name', 'AT': {'#': '0.a_str', 'D': 'ppocr_paddle_reference_' + name}},
                           {'N': 'col', 'AT': {'#': '0.a_i32', 'D': len(fetches) + 1}}],
                     'OA': [{'N': 'persistable', 'AT': {'#': '0.a_array', 'D': [{'#': '0.a_bool', 'D': True}]}}]}
            fetches.append(fetch)
            index.append({'name': name, 'source_ssa': value['%'], 'snapshot_ssa': next_id,
                          'fetch_ssa': next_id + 1, 'type': copy.deepcopy(value['TT']),
                          'producer': copy.deepcopy(op)})
            next_id += 2
    new_ops.extend(fetches)
    if len(index) != 16 or [op for op in new_ops if op not in added + fetches] != source_ops:
        raise ValueError('Probe changed original graph or omitted a producer')
    result['program']['regions'][0]['blocks'][0]['ops'] = new_ops
    return result, index
