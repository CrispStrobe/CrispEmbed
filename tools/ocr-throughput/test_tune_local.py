import contextlib
import io
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import threading
from http.server import ThreadingHTTPServer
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

    @unittest.skipUnless(importlib.util.find_spec('test_benchmark'), 'benchmark harness PR required')
    def test_complete_real_mock_sweep(self):
        import benchmark
        from test_benchmark import MockOCR
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)
            rows=[]
            for i in range(6):
                image=p/f'{i}.png'; image.write_bytes(b'ok')
                rows.append(dict(id=str(i), image=image.name, sha256=benchmark.digest(b'ok'),
                                 reference='ab cd', **{'class':'mock'}))
            manifest=p/'dev.jsonl'; manifest.write_text('\n'.join(map(json.dumps,rows)))
            srv=ThreadingHTTPServer(('127.0.0.1',0),MockOCR); srv.calls=0; srv.paddle=True
            th=threading.Thread(target=srv.serve_forever,daemon=True); th.start()
            self.addCleanup(th.join,2)
            self.addCleanup(srv.server_close)
            self.addCleanup(srv.shutdown)
            out=p/'sweep'
            code=main([str(manifest),str(out),'--endpoint',f'http://127.0.0.1:{srv.server_port}/v1',
                       '--model','mock','--model-revision','test','--source-revision','test-engine',
                       '--backend','crispembed-cpu','--hardware','local','--windows','1,2','--limit','6',
                       '--paddle-batch-slots','2',
                       '--repeats','2','--budget-s','25','--request-timeout','4','--execute'])
            receipt=json.loads((out/'tuning-receipt.json').read_text())
            self.assertEqual(code,0)
            self.assertEqual(receipt['status'],'complete')
            self.assertIn(receipt['recommendation']['selected_profile'], ('fixed-1','fixed-2'))
            self.assertEqual(srv.calls,35)
            summary=json.loads((out/'baseline-0'/'summary.json').read_text())
            self.assertEqual(summary['completion_evidence_counts'], {'verified_eos':6})
            self.assertEqual(summary['paddle_batch']['measured']['decoded_tokens'],6)

if __name__ == '__main__': unittest.main()
