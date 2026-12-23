#!/usr/bin/env python3
"""Model-free controls for production ledger admission and omission validators."""
import builtins
import hashlib
import importlib.util
import os
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools/ci-heavy'))
spec = importlib.util.spec_from_file_location('weights_under_test', ROOT / 'tools/ci-heavy/ppocrv6_paddle_weights.py')
weights = importlib.util.module_from_spec(spec)
spec.loader.exec_module(weights)


class WeightLedgerControls(unittest.TestCase):
    def test_explicit_original_inventory_has_all_semantic_groups(self):
        names = weights.expected_official_names()
        self.assertEqual(len(names), 90)
        self.assertEqual(sum(name.startswith('conv2d_') for name in names), 68)
        self.assertEqual(sum(name.startswith('batch_norm') for name in names), 16)
        self.assertIn('conv2d_43.b_0', names)  # deployed RepDW, not a second BN fold
        self.assertIn('conv2d_4.b_0', names)   # original SE bias must be accounted
        self.assertIn('linear_1.w_0', names)  # explicit [80,6906] transpose row
        self.assertNotIn('conv2d_0.b_0', names)  # bias-free unmerged stem
        self.assertEqual(sum(name.startswith('linear_') for name in names), 4)

    def test_missing_and_shape_ambiguous_substitution_rejected(self):
        expected = weights.expected_official_names()
        for actual in (expected - {'conv2d_4.b_0'},
                       (expected - {'conv2d_4.b_0'}) | {'unrecognized_same_shape_bias'}):
            with self.assertRaisesRegex(ValueError, 'Incomplete named inventory'):
                weights.closed_inventory(expected, actual, 'official')

    def test_duplicate_and_converter_name_collision_rejected(self):
        for names in (['a', 'a'], ['rec.bb.blk.0.b.0.dw.weight'] * 2):
            with self.assertRaisesRegex(ValueError, 'Duplicate/invalid'):
                weights.unique_names(names, 'actual converter/native path')

    def test_positive_and_negative_zero_are_distinguished_in_receipt(self):
        positive = weights.omitted_zero_bias(struct.pack('<ff', 0.0, 0.0), [2])
        negative = weights.omitted_zero_bias(struct.pack('<ff', 0.0, -0.0), [2])
        self.assertEqual(positive['negative_zero_count'], 0)
        self.assertEqual(negative['negative_zero_count'], 1)
        self.assertTrue(positive['exact_bytes_to_positive_zero'])
        self.assertFalse(negative['exact_bytes_to_positive_zero'])
        self.assertTrue(negative['exact_values_to_zero'])
        self.assertNotEqual(positive['sha256'], negative['sha256'])
        self.assertEqual(negative['sha256'], hashlib.sha256(struct.pack('<II', 0, 0x80000000)).hexdigest())

    def test_nonzero_and_smallest_subnormal_omission_rejected(self):
        for payload in (struct.pack('<f', 1.0), struct.pack('<I', 1), struct.pack('<I', 0x80000001)):
            with self.assertRaisesRegex(ValueError, 'actual finite F32 zeros'):
                weights.omitted_zero_bias(payload, [1])

    def test_all_nonfinite_omissions_rejected(self):
        for value in (float('nan'), float('inf'), -float('inf')):
            with self.assertRaisesRegex(ValueError, 'actual finite F32 zeros'):
                weights.omitted_zero_bias(struct.pack('<f', value), [1])

    def test_wrong_shape_and_partial_f32_rejected(self):
        for payload, shape in ((b'\0' * 3, [1]), (b'\0' * 8, [1]), (b'', []), (b'', [0])):
            with self.assertRaisesRegex(ValueError, 'shape/bytes'):
                weights.omitted_zero_bias(payload, shape)

    def test_unhosted_or_wrong_sha_rejected_before_numeric_import(self):
        original_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name.split('.')[0] in ('numpy', 'gguf', 'safetensors'):
                raise AssertionError('Numerical import before hosted admission')
            return original_import(name, *args, **kwargs)

        head = 'a' * 40
        wrong_sha = {'GITHUB_ACTIONS': 'true', 'RUNNER_ENVIRONMENT': 'github-hosted',
                     'GITHUB_REPOSITORY': 'CrispStrobe/CrispEmbed',
                     'GITHUB_EVENT_NAME': 'workflow_dispatch', 'GITHUB_SHA': head,
                     'PADDLE_REVIEWED_SHA': 'b' * 40}
        for env in ({}, wrong_sha):
            with patch.dict(os.environ, env, clear=True), patch.object(weights.subprocess, 'check_output', return_value=head), \
                    patch('builtins.__import__', side_effect=guarded_import):
                with self.assertRaises(ValueError):
                    weights.compare_weights({}, '/nonexistent.safetensors', '/nonexistent.gguf')


if __name__ == '__main__':
    unittest.main()
