"""Qualification-domain routing must neither omit changed code nor rerun doc-only models."""
import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location('release_mobile_select', Path(__file__).resolve().parents[1] /
                                            'tools/ci-heavy/release_mobile_select.py')
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


class Selection(unittest.TestCase):
    def test_opened_and_incomplete_detection_fail_closed(self):
        self.assertTrue(all(MOD.select('pull_request', {'action': 'opened'}, []).values()))
        self.assertTrue(all(MOD.select('pull_request', {'action': 'synchronize'}, None).values()))

    def test_ios_dispatch_does_not_repeat_model_consumers(self):
        self.assertEqual(MOD.select('workflow_dispatch', {'inputs': {'scope': 'ios'}}),
                         {'release': False, 'ios': True, 'android': False})

    def test_source_domain_controls(self):
        event = {'action': 'synchronize'}
        mobile = MOD.select('pull_request', event, ['tools/ci-heavy/arabic_morph_mobile.py',
                                                  '.github/workflows/release-mobile-qualification.yml'])
        self.assertEqual(mobile, {'release': False, 'ios': True, 'android': True})
        release = MOD.select('pull_request', event, ['tools/ci-heavy/release_01721_pins.json'])
        self.assertEqual(release, {'release': True, 'ios': False, 'android': False})
        self.assertTrue(all(MOD.select('pull_request', event, ['unknown-source.c']).values()))
        self.assertTrue(all(MOD.select('pull_request', event, ['tools/ci-heavy/release_mobile_select.py']).values()))

    def test_report_only_does_not_execute_models(self):
        self.assertFalse(any(MOD.select('pull_request', {'action':'synchronize'},
                            ['docs/validation/release-mobile-20261203/README.md',
                             'tests/results/releases/current-report.json']).values()))


if __name__ == '__main__': unittest.main()
