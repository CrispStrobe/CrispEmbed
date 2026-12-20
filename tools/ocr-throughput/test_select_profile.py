import json
from pathlib import Path
import random
import tempfile
import unittest
from select_profile import bounded_distance, select


def full_distance(a, b):
    prev = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        curr = [i]
        for j, y in enumerate(b, 1):
            curr.append(min(prev[j]+1, curr[-1]+1, prev[j-1]+(x != y)))
        prev = curr
    return prev[-1]


class SelectorTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.base = self.make("base", "serial", 4)

    def tearDown(self):
        self.temp.cleanup()

    def make(self, name, profile, elapsed, *, tweak=None, row_tweak=None):
        dest = self.root / name
        dest.mkdir()
        s = dict(schema_version=1, unit="page", endpoint_kind="chat", model="test-model",
                 model_revision="abc123", source_revision="def456", manifest_sha256="1"*64,
                 selected_ids_sha256="2"*64, backend="CPU test", hardware="simulated",
                 prompt="OCR:", max_tokens=2048, timeout_s=30, input_bytes=2048, warmup_requests=1,
                 mode="fixed", concurrency=1 if profile == "serial" else 4, max_concurrency=8,
                 requests=2, profile=profile, elapsed_s=elapsed, failed=0, truncated=0,
                 unknown_finish=0, prompt_rejected=0, succeeded=2, good=2,
                 good_rows_per_s=2/elapsed, quality=dict(reference_count=2, matched_reference_count=2))
        rows = [dict(id=str(n), sha256=str(n)*64, **{"class": "historical" if n==1 else "printed"},
                     reference="Historical ſ is different. "*8, text="Historical ſ is different. "*8,
                     error=None, truncated=False, finish_reason="stop", prompt_applied=True,
                     allow_empty=False, empty=False) for n in (1, 2)]
        if tweak:
            tweak(s)
        if row_tweak:
            row_tweak(rows)
        (dest / "summary.json").write_text(json.dumps(s), encoding="utf-8")
        (dest / "records.jsonl").write_text("\n".join(json.dumps(r) for r in rows)+"\n", encoding="utf-8")
        return dest

    def test_distance_equivalence(self):
        rng = random.Random(9843)
        for _ in range(500):
            a = ''.join(rng.choices('abaſs', k=rng.randrange(15)))
            b = ''.join(rng.choices('abaſs', k=rng.randrange(15)))
            for k in range(6):
                self.assertEqual(min(k+1, full_distance(a,b)), bounded_distance(a,b,k))

    def test_median_wins_not_outlier(self):
        runs = [self.make(f'a{i}', 'a', t) for i,t in enumerate((.1, 2, 2))]
        runs += [self.make(f'b{i}', 'b', t) for i,t in enumerate((1.1, 1.2, 1.3))]
        result = select(self.base,runs)
        self.assertEqual(result['selected_profile'], 'b')
        self.assertEqual(result['eligible'][0]['repeats'],3)

    def test_quality_fail_invalidates_repeat(self):
        runs=[self.make(f'a{i}','a',1) for i in range(3)]
        runs+=[self.make('bad','a',.1,row_tweak=lambda rows:rows[0].update(text='invented'))]
        self.assertIsNone(select(self.base,runs)['selected_profile'])

    def test_timing_and_identity_rejected(self):
        for i, updates in enumerate(({'hardware':'different'}, {'prompt':'different'},
                                     {'manifest_sha256':'3'*64}, {'good_rows_per_s':1000},
                                     {'elapsed_s':float('nan')}, {'unknown_finish':1})):
            run=self.make(f'bad{i}',f'p{i}',.1,tweak=lambda s:s.update(updates))
            result=select(self.base,[run],min_repeats=2)
            self.assertTrue(result['rejected'])
            self.assertIsNone(result['selected_profile'])

    def test_per_page_and_record_gates(self):
        for i, updates in enumerate(({'text':'','empty':True}, {'finish_reason':None},
                                     {'truncated':True}, {'sha256':'8'*64}, {'reference':'other'},
                                     {'class':'different'}, {'id':'2'}, {'reference':None})):
            run=self.make(f'badrow{i}',f'r{i}',.1,row_tweak=lambda rows:rows[0].update(updates))
            self.assertTrue(select(self.base,[run])['rejected'])

    def test_regression_even_under_absolute_ceiling(self):
        def change(rows):
            rows[0]['text']='X'+rows[0]['text'][2:]
        run=self.make('changed','a',1,row_tweak=change)
        result=select(self.base,[run])
        self.assertIn('regression',result['rejected'][0]['reason'])

    def test_minimum_and_duplicate_paths(self):
        run=self.make('once','a',1)
        self.assertIsNone(select(self.base,[run])['selected_profile'])
        with self.assertRaises(ValueError):
            select(self.base,[run,run])

    def test_fail_closed_missing_vram(self):
        with self.assertRaises(ValueError):
            select(self.base,[],max_vram_mib=1024)

    def test_native_step_cap_heuristic_is_not_verified_eos(self):
        run=self.make('heuristic','a',1,row_tweak=lambda rows:rows[0].update(completion_evidence='crispembed_step_cap_heuristic'))
        self.assertIn('unverified native EOS',select(self.base,[run])['rejected'][0]['reason'])
        run=self.make('native','a',1,tweak=lambda s:s.update(backend='crispembed-cuda'))
        self.assertIn('unverified native EOS',select(self.base,[run])['rejected'][0]['reason'])

    def test_bare_verified_eos_label_or_corrupted_terminal_rejected(self):
        for i, fields in enumerate(({}, {"finish_reason_provenance":"crispembed_paddle_terminal",
                                          "status":"eos","eos_verified":True,"terminal_token":2,
                                          "token_ids":[3,4],"completion_tokens":2})):
            run=self.make(f'spoof{i}','a',1,row_tweak=lambda rows:rows[0].update(
                completion_evidence='verified_eos', **fields))
            self.assertIn('terminal evidence',select(self.base,[run])['rejected'][0]['reason'])

    def test_no_candidate_for_unknown_layout(self):
        run=self.make('layout','a',1,tweak=lambda s:s.update(endpoint_kind='pipeline'))
        self.assertTrue(select(self.base,[run])['rejected'])


if __name__ == '__main__':
    unittest.main()
