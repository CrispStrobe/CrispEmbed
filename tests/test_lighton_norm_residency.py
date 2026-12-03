#!/usr/bin/env python3
"""Bounded source and transport controls for the hosted LightOn norm probe."""
import ast
import hashlib
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
BASE = 'bb0e7a7eb5d1315c9baa4941bd5e5a09415653b3'
ALIASES = ('vision_input_rms_norm', 'decoder_input_rms_norm', 'decoder_final_rms_norm',
           'decode_input_rms_norm', 'decode_final_rms_norm')


class Controls(unittest.TestCase):
    def test_graph_aliases_do_not_change_original_arithmetic(self):
        source = (ROOT / 'src/lightonocr.cpp').read_text()
        original = subprocess.check_output(['git', 'show', BASE + ':src/lightonocr.cpp'], cwd=ROOT, text=True)
        for name in ALIASES:
            self.assertEqual(source.count('"' + name + '"'), 1)
        stripped = ''.join(line for line in source.splitlines(keepends=True)
                           if not any('"' + name + '"' in line for name in ALIASES))
        self.assertEqual(hashlib.sha256(stripped.encode()).hexdigest(),
                         hashlib.sha256(original.encode()).hexdigest())

    def test_probe_is_only_two_lighton_engines_and_eight_tokens(self):
        source = (ROOT / 'tools/kaggle/lighton-norm-residency/kernel.py').read_text()
        tree = ast.parse(source)
        assignments = {n.targets[0].id: n.value for n in tree.body
                       if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)}
        self.assertEqual(ast.literal_eval(assignments['ONLY']), ['lighton2-1b', 'lighton3-1b'])
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and
                 isinstance(n.func, ast.Name) and n.func.id == 'run_case']
        self.assertEqual(len(calls), 1)
        self.assertEqual(ast.literal_eval(calls[0].args[-2]), 8)
        self.assertIn('AB not admitted until misplaced-op source attribution is recorded', source)
        self.assertIn('if name not in models or summary["models"][name]["sha256"] != digest:', source)

    def test_id_driver_uses_existing_test_only_abi(self):
        source = (ROOT / 'tools/kaggle/lighton-norm-residency/id_driver.cpp').read_text()
        self.assertIn('lightonocr_test_generated_ids(context, &ids_count, true)', source)
        self.assertIn('AB_CONF_BITS', source)
        self.assertIn('AB_EOS', source)
        self.assertIn('AB_CAP', source)
        self.assertIn('core_util::clean_exit', source)


if __name__ == '__main__':
    unittest.main()
