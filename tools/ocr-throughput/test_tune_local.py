import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from tune_local import main, local_endpoint, windows

class SweepTests(unittest.TestCase):
    def args(self, output):
        return ['gold.jsonl',str(output),'--model','model','--model-revision','rev','--source-revision','src',
                '--backend','cpu','--hardware','local','--windows','1,4','--adaptive','--repeats','2']

    def test_dry_run_no_side_effects(self):
        with tempfile.TemporaryDirectory() as root:
            output=Path(root)/'out'
            with patch('subprocess.run') as run, contextlib.redirect_stdout(io.StringIO()) as stream:
                self.assertEqual(main(self.args(output)),0)
            run.assert_not_called()
            self.assertFalse(output.exists())
            plan=json.loads(stream.getvalue())
            self.assertEqual(len(plan['trials']),6)
            self.assertEqual(plan['baseline']['profile'],'baseline')
            self.assertEqual([x['profile'] for x in plan['trials']][:3],['fixed-1','fixed-4','adaptive'])

    def test_local_and_bounds(self):
        for url in ('https://example.org/v1','http://127.0.0.1:8080/other','http://x@localhost/v1','http://localhost/v1?q=1'):
            with self.assertRaises(Exception):
                local_endpoint(url)
        self.assertEqual(local_endpoint('http://[::1]:8080/v1'),'http://[::1]:8080/v1')
        self.assertEqual(windows('4,1,1'),[1,4])
        with self.assertRaises(Exception): windows('129')

    def test_budget_failure_has_receipt(self):
        with tempfile.TemporaryDirectory() as root:
            output=Path(root)/'out'
            with patch('subprocess.run',side_effect=subprocess.TimeoutExpired([],1)):
                self.assertEqual(main(self.args(output)+['--execute']),2)
            receipt=json.loads((output/'tuning-receipt.json').read_text())
            self.assertEqual(receipt['status'],'budget_exhausted')
            self.assertIsNone(receipt['recommendation'])

    def test_failed_baseline_stops(self):
        with tempfile.TemporaryDirectory() as root:
            output=Path(root)/'out'
            with patch('subprocess.run',return_value=subprocess.CompletedProcess([],1)) as run:
                self.assertEqual(main(self.args(output)+['--execute']),2)
                self.assertEqual(run.call_count,1)
            self.assertEqual(json.loads((output/'tuning-receipt.json').read_text())['status'],'baseline_ineligible')

if __name__ == '__main__': unittest.main()
