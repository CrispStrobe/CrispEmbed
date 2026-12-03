#!/usr/bin/env python3
"""Small stdlib controls; no trained payloads or numeric packages."""
import ast
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / 'tools/ci-heavy/ppocrv6_paddle_bootstrap.py'
spec = importlib.util.spec_from_file_location('bootstrap', PATH)
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)


def graph():
    def value(number, shape):
        return {'%': number, 'TT': {'D': [{'#': '0.t_f32'}, shape]}}
    ops = [{'#': 'p', 'A': [0, 1, 1, 'linear_1.b_0' if n == 1 else 'p' + str(n)],
            'O': value(n, [6906] if n == 1 else [1])} for n in range(1, 91)]
    ops.extend([
        {'#': '1.add', 'I': [{'%': 309}, {'%': 1}], 'O': [value(310, [-1, -1, 6906])]},
        {'#': '1.softmax', 'I': [{'%': 310}], 'O': [value(311, [-1, -1, 6906])],
         'A': [{'N': 'axis', 'AT': {'D': 2}}]},
        {'#': '1.fetch', 'I': [{'%': 311}], 'O': [value(312, [-1, -1, 6906])]}
    ])
    return {'base_code': {'version': 3}, 'program': {'regions': [{'blocks': [{'ops': ops}]}]}}


class Controls(unittest.TestCase):
    def test_graph_def_use_and_exact_census(self):
        self.assertEqual(b.graph_manifest(json.dumps(graph()))['parameter_count'], 90)
        for mutate in ('duplicate-name', 'missing', 'wrong-input', 'wrong-axis', 'wrong-shape'):
            data = graph()
            ops = data['program']['regions'][0]['blocks'][0]['ops']
            if mutate == 'duplicate-name':
                ops[1]['A'][3] = ops[0]['A'][3]
            elif mutate == 'missing':
                del ops[2]
            elif mutate == 'wrong-input':
                ops[-2]['I'][0]['%'] = 309
            elif mutate == 'wrong-axis':
                ops[-2]['A'][0]['AT']['D'] = 1
            else:
                ops[-2]['O'][0]['TT']['D'][1] = [-1, 6906]
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                b.graph_manifest(json.dumps(data))

    def test_admission_rejects_before_side_effects(self):
        env = {'GITHUB_ACTIONS': 'true', 'RUNNER_ENVIRONMENT': 'github-hosted',
               'GITHUB_REPOSITORY': 'CrispStrobe/CrispEmbed', 'GITHUB_EVENT_NAME': 'workflow_dispatch',
               'GITHUB_SHA': 'a' * 40, 'PADDLE_REVIEWED_SHA': 'a' * 40}
        b.admit(env, 'a' * 40)
        for key in env:
            with self.subTest(key=key), self.assertRaises(ValueError):
                b.admit(dict(env, **{key: 'invalid'}), 'a' * 40)

    def test_no_forward_or_native_acquisition(self):
        child = (ROOT / 'tools/ci-heavy/ppocrv6_paddle_census.py').read_text()
        tree = ast.parse(child)
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        self.assertFalse(any(isinstance(n.func, ast.Attribute) and n.func.attr in ('run', 'Clone', 'clone') for n in calls))
        self.assertNotIn('import torch', child)
        self.assertNotIn('.gguf', PATH.read_text())
        self.assertNotIn('safetensors/', PATH.read_text())
        imports = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                   and any(x in ast.unparse(n) for x in ('numpy', 'paddle\n', 'from paddle import'))]
        self.assertTrue(imports)
        self.assertGreater(min(n.lineno for n in imports), child.splitlines().index('    admit(os.environ, sys.argv[3])') + 1)

    def test_locked_wheel_closure(self):
        lock = json.loads(PATH.with_suffix('.lock.json').read_text())
        self.assertEqual(len(lock['wheels']), 15)
        self.assertEqual(len({x['name'] for x in lock['wheels']}), 15)
        for row in lock['wheels']:
            self.assertTrue(row['url'].startswith('https://files.pythonhosted.org/'))
            self.assertTrue(row['url'].endswith('/' + row['filename']))
            self.assertRegex(row['sha256'], '^[0-9a-f]{64}$')
            self.assertGreater(row['bytes'], 0)

    def test_workflow_closed(self):
        text = (ROOT / '.github/workflows/ppocrv6-paddle-bootstrap.yml').read_text()
        self.assertIn("if: github.event_name == 'workflow_dispatch'", text)
        self.assertIn('needs: source-controls', text)
        self.assertNotIn('secrets.', text)
        self.assertNotIn('actions: read', text)
        self.assertIn('if: always()', text)
        self.assertIn('persist-credentials: false', text)
        self.assertNotIn('ci:full', text)


if __name__ == '__main__':
    unittest.main()
