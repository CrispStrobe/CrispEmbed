"""Stdlib-only manifest, admission and output-neutrality controls; no models."""
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    path = ROOT / 'tools/ci-heavy' / (name + '.py')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare = load('ppocrv6_confidence_compare')
overlay = load('ppocrv6_confidence_overlay')


class ConfidenceControls(unittest.TestCase):
    def panel(self, folder, caller=0):
        path = Path(folder)
        (path / f'caller-{caller:06d}.logits.f32').write_bytes(struct.pack('<6f', 1, 0, 0, 0, 1, 0))
        (path / f'caller-{caller:06d}.decisions.tsv').write_text('0\t0\t0\n1\t1\t1\n')
        return f'{caller}\tscalar\t2\t3\n'

    def test_complete_panel_inventory(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'panels.tsv').write_text(self.panel(folder))
            rows = compare.inventory(folder, 1)
            self.assertEqual(rows[0]['bytes'], 24)
            self.assertEqual(rows[0]['decisions'], [[0, 0, 0], [1, 1, 1]])
            self.assertEqual(len(rows[0]['sha256']), 64)

    def test_duplicate_missing_and_unindexed_callers_rejected(self):
        for mode in ('duplicate', 'missing', 'unindexed', 'incomplete', 'timesteps', 'row-width'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                row = self.panel(folder)
                (root / 'panels.tsv').write_text(row + row if mode == 'duplicate' else row)
                count = 2 if mode == 'missing' else 1
                if mode == 'unindexed':
                    self.panel(folder, 8)
                if mode == 'incomplete':
                    (root / 'caller-000000.logits.f32').write_bytes(b'bad')
                if mode == 'timesteps':
                    (root / 'caller-000000.decisions.tsv').write_text('0\t0\t0\n0\t1\t1\n')
                if mode == 'row-width':
                    (root / 'caller-000000.decisions.tsv').write_text('0\t0\n1\t1\t1\n')
                with self.assertRaises(ValueError):
                    compare.inventory(folder, count)

    def test_only_explicit_recognition_score_can_differ(self):
        original = b'PAGE 1 0.9\nTEXT 61\nREGION 1 2 3 4 0.9 0.9 -1 61\n'
        on = original.replace(b'-1 61', b'0.8 61')
        compare.neutral(original, original, on)
        for changed in (on.replace(b'TEXT 61', b'TEXT 62'), on.replace(b'1 2 3 4', b'1 2 3 5'),
                        on.replace(b'0.9 0.9', b'0.9 0.8'), on + b'EXTRA\n'):
            with self.assertRaises(ValueError):
                compare.neutral(original, original, changed)
        with self.assertRaises(ValueError):
            compare.neutral(original, on, on)

    def test_mean_row_inventory_rejects_duplicates_and_page_rows(self):
        line = b'TEXT 61\n'
        compare.neutral(line, line, line + b'CTC_MEAN 0.9\n')
        for on in (line, line + b'CTC_MEAN 0.9\nCTC_MEAN 0.9\n', line + b'CTC_MEAN 0.9 extra\n'):
            with self.assertRaises(ValueError):
                compare.neutral(line, line, on)
        page = b'REGION 1 2 3 4 0.9 0.9 -1 61\n'
        with self.assertRaises(ValueError):
            compare.neutral(page, page, page + b'CTC_MEAN 0.9\n')

    def test_observer_covers_actual_decisions_and_unique_payloads(self):
        source = (ROOT / 'src/ppocrv6_ocr.cpp').read_text()
        observed = overlay.overlay(source)
        self.assertEqual(observed.count('ppocrv6_conf_decision(t, best,'), 4)
        self.assertEqual(observed.count('ppocrv6_conf_scope caller_scope(i);'), 1)
        for branch in ('scalar', 'svtr', 'single-graph', 'fused-graph'):
            self.assertIn('ppocrv6_conf_panel("' + branch + '"', observed)
        self.assertIn('"wbx"', observed)
        self.assertNotIn('ppocrv6_conf_panel(', source)

    def test_frozen_fifteen_and_eleven_stage_inventories_are_required(self):
        frozen = json.loads((ROOT / 'docs/validation/ppocrv6-qualification-20261203/qualified-report.json').read_text())
        for arm, expected_count in (('scalar', 15), ('graph', 11)):
            keys = set(frozen['line'][arm]['stages'])
            self.assertEqual(len(keys), expected_count)
            for mode in ('complete', 'missing', 'unexpected'):
                with self.subTest(arm=arm, mode=mode), tempfile.TemporaryDirectory() as folder:
                    root = Path(folder)
                    for key in keys:
                        if key != 'ppocrv6.logits':
                            (root / (key + '.f32')).write_bytes(b'1234')
                    caller = root / 'caller-000000.logits.f32'
                    caller.write_bytes(b'1234')
                    if mode == 'missing':
                        (root / 'ppocrv6.stem1.f32').unlink()
                    if mode == 'unexpected':
                        (root / 'ppocrv6.unexpected.f32').write_bytes(b'1234')
                    if mode == 'complete':
                        self.assertEqual(set(compare.stage_inventory(root, caller, keys)), keys)
                    else:
                        with self.assertRaisesRegex(ValueError, 'stage inventory differs'):
                            compare.stage_inventory(root, caller, keys)

    def test_separate_workflow_has_closed_capture_and_no_repository_secrets(self):
        workflow = (ROOT / '.github/workflows/ppocrv6-confidence.yml').read_text()
        free, capture = workflow.split('\n  capture:\n', 1)
        self.assertNotIn('GH_TOKEN:', free)
        self.assertNotIn('actions: read', free)
        # Match the entire job guard, including the repository's draft-PR
        # exclusion. A substring could also match a broader OR condition.
        expected = ("if: \"${{ (github.event_name == 'workflow_dispatch' && inputs.capture) "
                    '&& github.event.pull_request.draft != true }}"')
        self.assertEqual(capture.splitlines()[0].strip(), expected)
        self.assertIn('needs: model-free', capture)
        self.assertIn('test "$PPOCR_REVIEWED_SHA" = "$GITHUB_SHA"', capture)
        self.assertIn('runs-on: ubuntu-latest', capture)
        self.assertIn('CRISPEMBED_BUILD_MODE: portable', capture)
        self.assertIn('      contents: read\n      actions: read\n', capture)
        before, helper = capture.split('      - name: Exact reviewed confidence protocol and authenticated retained reference\n', 1)
        helper, after = helper.split('      - uses: actions/upload-artifact@v4', 1)
        self.assertNotIn('GH_TOKEN:', before + after)
        self.assertEqual(helper.count('GH_TOKEN:'), 1)
        self.assertIn('timeout 85m python -u tools/ci-heavy/ppocrv6_confidence_qualification.py', helper)
        for forbidden in ('secrets.', 'HF_TOKEN', 'KAGGLE', 'contents: write', 'actions: write', 'inputs.args', 'inputs.pip'):
            self.assertNotIn(forbidden, workflow)


if __name__ == '__main__':
    unittest.main()
