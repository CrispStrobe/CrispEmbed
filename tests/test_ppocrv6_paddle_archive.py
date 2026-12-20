#!/usr/bin/env python3
"""Synthetic archive admission/extraction controls; no models or numeric imports."""
import copy
import hashlib
import importlib.util
import io
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest import mock
import warnings
import zipfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('archive_helper', ROOT / 'tools/ci-heavy/ppocrv6_paddle_archive.py')
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def metadata():
    run = {'id': a.RUN, 'head_sha': a.SOURCE, 'event': 'workflow_dispatch', 'run_attempt': 1,
           'status': 'completed', 'conclusion': 'failure',
           'path': '.github/workflows/ppocrv6-confidence.yml', 'workflow_id': 439183441,
           'repository': {'full_name': 'CrispStrobe/CrispEmbed'},
           'head_repository': {'full_name': 'CrispStrobe/CrispEmbed'}}
    artifact = {'id': a.ARTIFACT, 'name': 'ppocrv6-confidence-' + str(a.RUN),
                'size_in_bytes': a.ZIP_BYTES, 'digest': 'sha256:' + a.ZIP_SHA,
                'expired': False, 'workflow_run': {'id': a.RUN, 'head_sha': a.SOURCE}}
    return run, artifact


def bundle(entries):
    data = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        with zipfile.ZipFile(data, 'w') as archive:
            for name, payload in entries:
                archive.writestr(name, payload)
    data.seek(0)
    return zipfile.ZipFile(data)


class Controls(unittest.TestCase):
    def test_exact_metadata_and_failed_producer_boundary(self):
        run, artifact = metadata()
        a.verify_metadata(run, artifact)
        for target, key in [('run', k) for k in ('id', 'head_sha', 'run_attempt', 'event', 'status', 'conclusion', 'path', 'workflow_id')] + [
                ('artifact', k) for k in ('id', 'name', 'size_in_bytes', 'digest', 'expired')]:
            r, ar = copy.deepcopy(run), copy.deepcopy(artifact)
            (r if target == 'run' else ar)[key] = 'wrong'
            with self.subTest(target=target, key=key), self.assertRaises(ValueError):
                a.verify_metadata(r, ar)
        artifact['workflow_run']['head_sha'] = '0' * 40
        with self.assertRaises(ValueError):
            a.verify_metadata(run, artifact)

    def test_admission_precedes_network_and_output(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(a.urllib.request, 'build_opener') as network:
            destination = Path(folder) / 'new-arrays'
            with self.assertRaises(ValueError):
                a.acquire(destination, 'synthetic-not-a-credential', Path(folder))
            network.assert_not_called()
            self.assertFalse(destination.exists())

    def test_signed_redirect_carries_no_authorization(self):
        request = a.signed_request('https://example.invalid/blob?synthetic-signature=1')
        self.assertIsNone(request.get_header('Authorization'))
        for url in ('http://example.invalid/blob', 'https://user:password@example.invalid/blob', 'file:///tmp/blob'):
            with self.subTest(url=url), self.assertRaises(ValueError):
                a.signed_request(url)

    def test_closed_selection_never_restores_unselected_executable(self):
        payload = b'four'
        specs = {'scalar-on-panels/input.f32': {'max_bytes': 4, 'bytes': 4,
                                               'sha256': hashlib.sha256(payload).hexdigest()}}
        with tempfile.TemporaryDirectory() as folder, bundle([
                ('scalar-on-panels/input.f32', payload), ('candidate-diagnostic-natives.tar.gz', b'never'),
                ('native/program', b'never'), ('../unselected', b'never')]) as archive:
            records = a.extract_closed(archive, folder, specs)
            self.assertEqual(set(records), set(specs))
            self.assertEqual((Path(folder) / 'scalar-on-panels/input.f32').read_bytes(), payload)
            self.assertFalse((Path(folder) / 'candidate-diagnostic-natives.tar.gz').exists())
            self.assertFalse((Path(folder) / 'native').exists())

    def test_missing_duplicate_symlink_traversal_size_hash_rejected(self):
        cases = []
        cases.append(('missing', [], {'array': {'max_bytes': 4}}))
        cases.append(('duplicate', [('array', b'x'), ('array', b'x')], {'array': {'max_bytes': 4}}))
        link = zipfile.ZipInfo('array'); link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        cases.append(('symlink', [(link, b'target')], {'array': {'max_bytes': 10}}))
        cases.append(('traversal', [('../array', b'x')], {'../array': {'max_bytes': 4}}))
        cases.append(('oversized', [('array', b'12345')], {'array': {'max_bytes': 4}}))
        cases.append(('wrong-size', [('array', b'12')], {'array': {'max_bytes': 4, 'bytes': 4}}))
        cases.append(('wrong-sha', [('array', b'1234')], {'array': {'max_bytes': 4, 'sha256': '0' * 64}}))
        for name, entries, specs in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as folder, bundle(entries) as archive:
                with self.assertRaises(ValueError):
                    a.extract_closed(archive, folder, specs)

    def test_frozen_inventory_and_no_executable_selection(self):
        self.assertEqual({k: len(v) for k, v in a.STAGES.items()}, {'scalar': 15, 'graph': 11})
        specs = a.specifications()
        for arm, stages in a.STAGES.items():
            arrays = {name for name in specs if name.startswith(arm + '-on-panels/') and name.endswith('.f32')}
            self.assertEqual(len(arrays), len(stages))
            self.assertEqual(specs[arm + '-on-panels/caller-000000.logits.f32']['bytes'], 106 * 6906 * 4)
        self.assertFalse(any(name.endswith(('.tar.gz', '.so', '.py', '.exe')) for name in specs))


if __name__ == '__main__':
    unittest.main()
