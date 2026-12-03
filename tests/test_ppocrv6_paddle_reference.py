#!/usr/bin/env python3
"""Pure schema/control tests: never import numeric frameworks or download payloads."""
import ast
import copy
import importlib.util
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools/ci-heavy'))
import ppocrv6_paddle_probe as probe


def fixture():
    def value(number, shape):
        return {'%': number, 'TT': {'D': [{'#': '0.t_f32'}, shape]}}
    ops = [{'#': 'p', 'A': [0, 1, 1, 'linear_1.b_0' if n == 1 else 'p' + str(n)],
            'O': value(n, [6906] if n == 1 else [1])} for n in range(1, 91)]
    for name, (ssa, kind, operands, scope) in probe.STAGES.items():
        attrs = [{'N': 'struct_name', 'AT': {'D': scope}}] if scope else []
        if name == 'probabilities':
            attrs.append({'N': 'axis', 'AT': {'D': 2}})
        shape = [-1, -1, 6906] if name in ('logits', 'probabilities') else [-1, 1, -1]
        ops.append({'#': '1.' + kind, 'I': [{'%': i} for i in operands], 'A': attrs, 'O': [value(ssa, shape)]})
    ops.append({'#': '1.fetch', 'I': [{'%': 311}], 'O': [value(312, [-1, -1, 6906])]})
    return {'base_code': {'version': 3}, 'program': {'regions': [{'blocks': [{'ops': ops}]}]}}


class Controls(unittest.TestCase):
    def test_exact_original_operations_and_producer_time_snapshots(self):
        original = fixture()
        transformed, rows = probe.instrument(json.dumps(original))
        self.assertEqual(len(rows), 16)
        ops = transformed['program']['regions'][0]['blocks'][0]['ops']
        source = original['program']['regions'][0]['blocks'][0]['ops']
        snapshot_ids = {row['snapshot_ssa'] for row in rows}
        fetch_ids = {row['fetch_ssa'] for row in rows}
        def output(op):
            return [op['O']] if isinstance(op['O'], dict) else op['O']
        original_ops = [op for op in ops if output(op)[0]['%'] not in snapshot_ids | fetch_ids]
        self.assertEqual(original_ops, source)
        for row in rows:
            index = next(i for i, op in enumerate(ops) if output(op)[0]['%'] == row['source_ssa'])
            snapshot = ops[index + 1]
            self.assertEqual(snapshot['#'], '1.assign')
            self.assertEqual(snapshot['I'], [{'%': row['source_ssa']}])
            self.assertEqual(snapshot['O'][0]['%'], row['snapshot_ssa'])
            self.assertTrue(snapshot['OA'][0]['AT']['D'][0]['D'])
        all_ids = [v['%'] for op in ops for v in output(op)]
        self.assertEqual(len(set(all_ids)), len(all_ids))
        self.assertEqual(len(probe.GRAPH_STAGES), 11)

    def test_semantic_mapping_rejects_wrong_scope_or_def_use(self):
        for change in ('scope', 'operand'):
            data = fixture()
            target = next(op for op in data['program']['regions'][0]['blocks'][0]['ops'] if isinstance(op.get('O'), list) and op['O'][0]['%'] == 101)
            if change == 'scope':
                target['A'][0]['AT']['D'] += 'wrong'
            else:
                target['I'][0]['%'] = 99
            with self.subTest(change=change), self.assertRaises(ValueError):
                probe.instrument(json.dumps(data))

    def test_reference_lock_extends_bootstrap_exactly(self):
        base = json.loads((ROOT / 'tools/ci-heavy/ppocrv6_paddle_bootstrap.lock.json').read_text())
        new = json.loads((ROOT / 'tools/ci-heavy/ppocrv6_paddle_reference.lock.json').read_text())
        self.assertEqual(new['wheels'][:15], base['wheels'])
        self.assertEqual(len(new['wheels']), 19)
        self.assertEqual(len({x['name'] for x in new['wheels']}), 19)

    def test_case_preserving_quality_negative(self):
        import ppocrv6_paddle_reference_worker as worker
        self.assertEqual(worker.emitted_mask([0, 3, 3, 0, 3, 4, 4, 0]), [0, 1, 0, 0, 1, 1, 0, 0])
        self.assertEqual(worker.validate_native_decisions([0, 3, 3], [[0, 0, 0], [1, 3, 1], [2, 3, 0]]), [0, 1, 0])
        for rows in ([[0, 0, 0], [1, 4, 1], [2, 3, 0]], [[0, 0, 0], [1, 3, 1], [2, 3, 1]]):
            with self.assertRaises(ValueError):
                worker.validate_native_decisions([0, 3, 3], rows)
        measured = worker.text_metrics('Die nachste Sitzung', 'Die nächste Sitzung')
        self.assertEqual(measured['character_errors'], 1)
        self.assertEqual(measured['word_errors'], 1)
        self.assertEqual(worker.text_metrics('', 'a')['CER'], 1.0)

    def test_closed_single_job_and_guarded_numeric_imports(self):
        workflow = (ROOT / '.github/workflows/ppocrv6-paddle-reference.yml').read_text()
        self.assertEqual(workflow.count('runs-on:'), 1)
        self.assertEqual(workflow.count('GH_TOKEN:'), 1)
        self.assertIn("if: github.event_name == 'workflow_dispatch'", workflow)
        self.assertNotIn('secrets.', workflow)
        worker = (ROOT / 'tools/ci-heavy/ppocrv6_paddle_reference_worker.py').read_text()
        tree = ast.parse(worker)
        numeric = [node for node in ast.walk(tree) if isinstance(node, ast.Import) and any(n.name in ('numpy', 'paddle', 'cv2', 'yaml') for n in node.names)]
        self.assertTrue(numeric)
        self.assertGreater(min(n.lineno for n in numeric), next(n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'admit'))
        launcher = (ROOT / 'tools/ci-heavy/ppocrv6_paddle_reference.py').read_text()
        self.assertIn("if k not in ('GH_TOKEN', 'GITHUB_TOKEN', 'HF_TOKEN')", launcher)
        self.assertNotIn('cmake', launcher)
        self.assertNotIn('confidence_resume', launcher)
        self.assertIn("if report['trained_forward_count'] >= 6", worker)
        self.assertIn('Complete exact checkpoint ledger failed; zero trained forwards admitted', worker)


if __name__ == '__main__':
    unittest.main()
