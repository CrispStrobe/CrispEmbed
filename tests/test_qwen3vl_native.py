"""Checks for the native Qwen3-VL 2B page run. A stand-in CLI replaces the model; nothing is downloaded."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

LANE = Path(__file__).parent / "results/ocr-portfolio/qwen3vl/20261222"
sys.path.insert(0, str(LANE))
import native  # noqa: E402
import native_run  # noqa: E402
import pages  # noqa: E402
import replay  # noqa: E402

REFS = json.loads((LANE / "followup-cases.json").read_text(encoding="utf-8"))["references"]
CHANGED = "table.png"  # the stand-in Q4_K file writes one other token here

CLI = '''#!%s -S
import json, os, sys
refs, changed, hidden = json.loads(open(%r).read())
page = os.path.basename(sys.argv[sys.argv.index("--ocr") + 1])
ids, (_, h, w) = list(refs[page]["tokens"]), refs[page]["grid"]
forced = os.environ.get("CRISPEMBED_QWEN2VL_FORCE_IDS")
given = 1024
if forced:
    ids = [int(i) for i in open(forced).read().split()]
    given = len(ids)
    ids = ids[:ids.index(151645) + 1]
elif page == changed and "q4_k" in sys.argv[2]:
    ids[5] = 7
dump = os.environ.get("CRISPEMBED_QWEN2VL_STAGE_DUMP")
if dump:
    open(dump + "/c0_prefill_final_norm.f32", "wb").write(bytes(4 * hidden * 9))
    open(dump + "/c0_decode%%d_logits.f32" %% (len(ids) - 1), "wb").close()
print("qwen2vl_ocr: 10x20 \\u2192 30x40, %%d patches (%%dx%%d)" %% (h * w, h, w), file=sys.stderr)
for i, t in enumerate(ids):
    print("  gen[%%d]: token=%%d score=1.00 (cached)" %% (i, t), file=sys.stderr)
print("  [time] generate 12ms", file=sys.stderr)
print("  backend KV cache: 28 layers, max_seq=%%d, 1.0 MB (f16 on CPU)" %% (9 + given), file=sys.stderr)
print("text of", len(ids), ids[5])
'''


def reference_rows(rows):
    first = json.loads((LANE / "followup.json").read_text())["references"]
    for r in [r for r in native_run.read(rows.path) if r["kind"] == "case" and r["mode"] == "free"]:
        rows.add("decoded", quant=r["quant"], page=r["page"], same=True, edits=dict(count=0, first=[]))
    for p, r in REFS.items():
        rows.add("inputs", page=p, grid=r["grid"], prompt_tokens=9, **{k: first[p][k] for k in ("input_ids_sha256", "pixel_values_sha256")})
        rows.add("reference", page=p, exact=True, differences=0, positions=len(r["tokens"]), seconds=1.0)


def fake_run(folder, seconds=1e6):
    """Drive the real case loop and real subprocesses with the stand-in CLI."""
    folder = Path(folder)
    (folder / "out").mkdir()
    (folder / "scratch").mkdir()
    (folder / "refs.json").write_text(json.dumps([REFS, CHANGED, 4 * native_run.HIDDEN // 4]))
    cli = folder / "cli"
    cli.write_text(CLI % (sys.executable, str(folder / "refs.json")))
    cli.chmod(0o755)
    rows = native_run.Rows(folder / "out/native.jsonl")

    def reference(command, **_):
        reference_rows(rows)
        return mock.Mock(returncode=0)

    def compare(dump, _, count):
        return dict(positions=count, cos_min=1.0, cos_first=1.0, flips=0, first_flips=[])

    with mock.patch.multiple(native_run, fetch=lambda: ({q: f"{q}.gguf" for q in native_run.QUANTS}, "source"), compare=compare,
                             image=lambda _, p: p, truth=lambda *_: "text of"), \
            mock.patch.object(native_run.sp, "run", reference), contextlib.redirect_stdout(io.StringIO()):
        native_run.run(cli, folder, folder / "scratch", folder / "out", seconds, "python")
    return native_run.read(rows.path)


@unittest.skipUnless(sys.platform.startswith("linux"), "Runner uses /proc, wait4 and process groups")
class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.rows = fake_run(cls.tmp.name)

    def cases(self, mode):
        return [(r["quant"], r["page"]) for r in self.rows if r["kind"] == "case" and r["mode"] == mode]

    def test_run_covers_every_page_q8_first(self):
        self.assertEqual(native_run.check(self.rows), ([], [], []))
        self.assertEqual(self.cases("free"), [(q, p) for q in ("q8_0", "q4_k") for p in REFS])
        self.assertEqual(len(REFS), 8)
        # Only the page whose tokens changed needs a second, forced run for matched logits.
        self.assertEqual(self.cases("forced"), [("q4_k", CHANGED)])

    def test_matched_settings_reach_the_process(self):
        for r in self.rows:
            if r["kind"] == "case" and r["mode"] != "shipped":
                self.assertEqual({k: r["env"][k] for k in native_run.MATCHED}, {k: v[0] for k, v in native_run.MATCHED.items()})
                self.assertEqual(r["args"], ["--ocr-prompt", replay.PAGE_PROMPT, "--ocr-max-tokens", "1024"])
        env, args = native_run.profile("shipped")
        self.assertEqual((env, args), ({"CRISPEMBED_QWEN2VL_MAX_PIXELS": "1000000"}, []))

    def test_check_rejects_or_reports_faults(self):
        def broken(change):
            rows = copy.deepcopy(self.rows)
            change(rows, next(r for r in rows if r["kind"] == "case" and r["mode"] == "free"))
            return native_run.check(rows)

        self.assertTrue(broken(lambda rows, r: r["env"].update(CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM="3"))[0])
        self.assertTrue(broken(lambda rows, r: r["env"].update(CRISPEMBED_QWEN2VL_FORCE_IDS="x"))[0])
        self.assertTrue(broken(lambda rows, r: r.update(eos=False))[0])
        self.assertTrue(broken(lambda rows, r: r.update(text=" "))[0])
        self.assertTrue(broken(lambda rows, r: rows.pop())[0])
        self.assertTrue(broken(lambda rows, r: rows.append(rows.pop(3)))[0])
        self.assertTrue(broken(lambda rows, r: r.update(grid=[1, 2, 2]))[2])
        self.assertTrue(broken(lambda rows, r: r.update(prompt_tokens=8))[2])

    def test_short_budget_is_reported_as_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad, missing, _ = native_run.check(fake_run(tmp, seconds=100))
        self.assertEqual(bad, [])
        self.assertIn("case: free q8_0 de_prose.png", missing)

    def test_reduce_keeps_hashes_not_transcripts(self):
        log = Path(self.tmp.name) / "out/native.jsonl"
        receipt = Path(self.tmp.name) / "receipt.json"
        outputs = {str(p.relative_to(log.parent)): pages.sha(p.read_bytes()) for p in log.parent.rglob("*") if p.is_file()}
        receipt.write_text(json.dumps(dict(base="b", outputs=outputs)))
        data = native_run.reduce(log, receipt)
        text = native_run.write(data)
        self.assertEqual(json.loads(text), json.loads(json.dumps(data)))
        self.assertNotIn("text of", text)
        self.assertTrue(data["complete"])
        by = {(c["quant"], c["page"]): c for c in data["cases"] if c["mode"] == "free"}
        self.assertEqual(by["q4_k", CHANGED]["first_difference"], 5)
        self.assertTrue(by["q8_0", CHANGED]["exact"])
        self.assertEqual([len(t.splitlines()) for t in native_run.tables(data)], [10, 10, 18])
        # A forced run must keep the cache length of the free run it is compared with.
        shift = [r["score_shift"] for r in data["logits"] if r["source"] == "forced"]
        self.assertEqual(shift, [dict(kv_slots=[1033, 1033], steps=5, changed=0, max=0.0)])
        receipt.write_text(json.dumps(dict(outputs=dict(outputs, **{"native.jsonl": "0"}))))
        with self.assertRaises(ValueError):
            native_run.reduce(log, receipt)

    def test_log_parser_and_ban(self):
        with self.assertRaises(ValueError):
            native_run.parse("  gen[0]: token=1 score=0\n  gen[2]: token=1 score=0\n")
        self.assertEqual(native_run.ban_step([1, 2, 3, 1, 2, 3]), 5)
        self.assertIsNone(native_run.ban_step([1, 2, 3, 1, 2, 4]))
        self.assertEqual([native_run.differs_at([1, 2], x) for x in ([1, 2], [1, 3], [1])], [None, 1, 1])

    def test_time_limit_kills_the_process(self):
        code, _, seconds, _ = native_run.execute(["sleep", "30"], {}, Path(self.tmp.name) / "slow.log", 0.3)
        self.assertEqual(code, -9)
        self.assertLess(seconds, 10)

    def test_upload_is_private_and_checked(self):
        self.assertIn("\nOVERLAY = {}\n", (LANE / "native.py").read_text())
        self.assertEqual(native.OVERLAY, {})
        self.assertLessEqual(native.BUDGET, 90 * 60)
        for name in native.FILES:
            self.assertTrue((LANE.parents[4] / name).is_file(), name)
        meta = json.loads((LANE.parents[4] / "tools/kaggle/ocr-portfolio-cpu/kernel-metadata.template.json").read_text())
        self.assertEqual((meta["is_private"], meta["enable_gpu"]), ("true", "false"))


if __name__ == "__main__":
    unittest.main()
