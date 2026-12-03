"""Bounded stdlib controls for the closed PP-OCR hosted dispatch."""
from pathlib import Path
import os
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
SELECTOR = 'tools/ci-heavy/ppocrv6_qualification.py'


class ClosedWorkflowControls(unittest.TestCase):
    def setUp(self):
        self.workflow = (ROOT / '.github/workflows/heavy-cpu.yml').read_text()
        self.job = self.workflow.split('  ppocrv6_qualification:\n', 1)[1]

    def test_generic_job_keeps_ordinary_permissions(self):
        ordinary = self.workflow.split('  ocr_evidence:\n', 1)[0]
        self.assertIn("inputs.script != '" + SELECTOR + "'", ordinary)
        self.assertNotIn('actions: read', ordinary)
        self.assertNotIn('GH_TOKEN:', ordinary)

    def test_token_is_only_on_exact_helper_step(self):
        self.assertIn("if: inputs.script == '" + SELECTOR + "'", self.job)
        self.assertIn('      contents: read\n      actions: read\n', self.job)
        before, helper = self.job.split('      - name: Execute only the exact immutable-reference PP-OCR helper\n', 1)
        helper, after = helper.split('      - name: PP-OCR summary\n', 1)
        self.assertNotIn('GH_TOKEN:', before + after)
        self.assertEqual(helper.count('GH_TOKEN:'), 1)
        self.assertIn('run: timeout 85m python -u ' + SELECTOR, helper)
        for forbidden in ('secrets.', 'HF_TOKEN', 'KAGGLE', 'contents: write', 'actions: write'):
            self.assertNotIn(forbidden, self.job)
        self.assertIn('persist-credentials: false', self.job)

    def test_fixed_profile_and_packages(self):
        self.assertIn('runs-on: ubuntu-latest', self.job)
        self.assertIn('CRISPEMBED_BUILD_MODE: portable', self.job)
        self.assertIn('timeout-minutes: 90', self.job)
        self.assertIn('python -m pip install numpy==2.2.6 pillow==11.3.0 gguf==0.17.1 pyyaml==6.0.2', self.job)
        self.assertEqual(self.job.count('pip install'), 1)
        self.assertIn('retention-days: 90', self.job)

    def test_actual_admission_shell_rejects_input_overrides(self):
        block = self.job.split('        run: |\n', 1)[1].split('      - uses:', 1)[0]
        shell = '\n'.join(line.removeprefix('          ') for line in block.splitlines())
        valid = dict(os.environ, PPOCR_INPUT_ARGS='', PPOCR_INPUT_PIP='',
                     PPOCR_INPUT_RUNNER='ubuntu-latest', PPOCR_INPUT_MODE='portable')
        self.assertEqual(subprocess.run(['bash', '-e', '-c', shell], env=valid).returncode, 0)
        for key, value in (('PPOCR_INPUT_ARGS', '--other'), ('PPOCR_INPUT_PIP', 'torch'),
                           ('PPOCR_INPUT_RUNNER', 'macos-14'), ('PPOCR_INPUT_MODE', 'native')):
            with self.subTest(key=key):
                env = dict(valid, **{key: value})
                self.assertNotEqual(subprocess.run(['bash', '-e', '-c', shell], env=env).returncode, 0)


if __name__ == '__main__':
    unittest.main()
