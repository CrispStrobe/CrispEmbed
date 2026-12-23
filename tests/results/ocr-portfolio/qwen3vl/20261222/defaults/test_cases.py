"""Checks for the second native Qwen3-VL 2B run. A stand-in CLI replaces the model; nothing is downloaded.

    PYTHONNOUSERSITE=1 python -m unittest discover -s tests/results/ocr-portfolio/qwen3vl/20261222/defaults
"""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cases  # noqa: E402
import kernel  # noqa: E402
import native_run  # noqa: E402
import pages  # noqa: E402

REFS = native_run.plan()["references"]
VOCAB = 8
# Q4_K logits depend on the cache length here, Q8_0 logits do not.
CLI = '''#!%s -S
import array, json, os, sys
refs, vocab = json.loads(open(%r).read())
arg = lambda name, other: sys.argv[sys.argv.index(name) + 1] if name in sys.argv else other
page = os.path.basename(arg("--ocr", ""))
page = "simple_form.png" if page == "resized.png" else page
ids, (_, h, w) = list(refs[page]["tokens"]), refs[page]["grid"]
cap = int(arg("--ocr-max-tokens", 2048))
forced = os.environ.get("CRISPEMBED_QWEN2VL_FORCE_IDS")
if forced:
    ids = [int(i) for i in open(forced).read().split()]
    cap = min(cap, len(ids))
    ids = ids[:ids.index(151645) + 1]
elif os.environ.get("CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM") != "0":
    ids[3] = 7
dump = os.environ.get("CRISPEMBED_QWEN2VL_STAGE_DUMP")
if dump:
    for i in range(len(ids)):
        row = array.array("f", [ids[i - 1] %% 7 if i else 1.0] * vocab)
        row[1] += (9 + cap) / 1000 if "q4_k" in sys.argv[2] else 0
        name = "c0_decode%%d_logits.f32" %% i if i else "c0_prefill_logits_last.f32"
        open(os.path.join(dump, name), "wb").write(row.tobytes())
print("qwen2vl_ocr: 10x20 \\u2192 30x40, %%d patches (%%dx%%d)" %% (h * w, h, w), file=sys.stderr)
print("  backend KV cache: 28 layers, max_seq=%%d, 1.0 MB (f16 on CPU)" %% (9 + cap), file=sys.stderr)
for i, t in enumerate(ids):
    print("  gen[%%d]: token=%%d score=1.00 (cached)" %% (i, t), file=sys.stderr)
print("Total 48.04" if ids[3] != 7 else "Total 36.04")
'''


def fake_run(folder, seconds=1e6):
    folder = Path(folder)
    for name in ("out", "scratch"):
        (folder / name).mkdir()
    (folder / "refs.json").write_text(json.dumps([REFS, VOCAB]))
    (folder / "page").write_bytes(b"x")
    cli = folder / "cli"
    cli.write_text(CLI % (sys.executable, str(folder / "refs.json")))
    cli.chmod(0o755)
    commands = []

    def image(_, page):
        (folder / page).write_bytes(b"x")
        return folder / page

    def step(command, **_):
        commands.append(command)
        return mock.Mock(returncode=0)

    with mock.patch.multiple(native_run, fetch=lambda: ({q: f"{q}.gguf" for q in native_run.QUANTS}, "source"), VOCAB=VOCAB,
                             image=image, truth=lambda *_: "Total 48.04"), \
            mock.patch.object(cases, "resize_form", lambda _, target: Path(target).write_bytes(b"x")), \
            mock.patch.object(cases.sp, "run", step), contextlib.redirect_stdout(io.StringIO()):
        cases.run(cli, folder, folder / "scratch", folder / "out", seconds, "python")
    rows = native_run.read(folder / "out/defaults.jsonl")
    for r in rows:
        if r["kind"] == "setup":
            r["images_sha256"].update(native_run.plan()["images_sha256"])
    return rows, commands


@unittest.skipUnless(sys.platform.startswith("linux"), "Runner needs /proc and POSIX process controls")
class Cases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.rows, cls.commands = fake_run(cls.tmp.name)
        cls.by = {r["case"]: r for r in cls.rows if r["kind"] == "case"}

    def test_plan_has_the_cases_the_first_run_skipped_first(self):
        plan = cases.plan()
        self.assertEqual(len({cases.key(c) for c in plan}), len(plan))
        self.assertEqual([c["group"] for c in plan[:13]], ["repeat"] + ["missing"] * 9 + ["ban"] + ["unset"] * 2)
        first = json.loads((HERE.parent / "native.json").read_text())
        had = {(c["quant"], c["page"]) for c in first["cases"] if c["mode"] == "shipped"}
        free = {(c["quant"], c["page"]) for c in first["cases"] if c["mode"] == "free" and c["ban_step"] is not None}
        self.assertEqual({(c["quant"], c["page"]) for c in plan if c["group"] == "missing"}, free - had)

    def test_each_control_changes_one_setting(self):
        by = {(c["group"], c["name"], c["quant"], c["page"]): c for c in cases.plan()}
        a, b = by["repeat", "shipped", "q8_0", cases.RECEIPT], by["ban", "shipped-ban0", "q8_0", cases.RECEIPT]
        self.assertEqual((a["env"], a["args"]), ({cases.PIXELS: "1000000"}, []))
        self.assertEqual((b["env"], b["args"]), ({cases.PIXELS: "1000000", cases.BAN: "0"}, []))
        base = by["form", "matched", "q4_k", cases.FORM]
        differ = {n: (set(base["env"]) ^ set(by["form", n, "q4_k", cases.FORM]["env"]), base["args"] != by["form", n, "q4_k", cases.FORM]["args"])
                  for n in ("ban-default", "guard-default", "prompt-short")}
        self.assertEqual(differ, {"ban-default": ({cases.BAN}, False), "guard-default": ({cases.GUARD}, False), "prompt-short": (set(), True)})
        self.assertEqual(self.by["unset-unset-q4_k-simple_form"]["env"], {})

    def test_run_is_complete_and_capacity_is_told_apart(self):
        bad, missing, notes = cases.check(self.rows)
        self.assertEqual((bad, missing), ([], []))
        self.assertEqual(set(self.by), {cases.key(c) for c in cases.plan()})
        self.assertTrue(all(" from the first run" in n for n in notes), notes)
        got = {(r["quant"], r["page"], *r["pair"]): r for r in self.rows if r["kind"] == "capacity"}
        self.assertEqual(len(got), 15)
        q4 = lambda *pair: got["q4_k", cases.RECEIPT, *pair]
        for pair in (("free", "free-again"), ("free", "forced"), ("free-short", "forced-short")):
            self.assertEqual(q4(*pair)["identical"], q4(*pair)["positions"], pair)
            self.assertEqual(*q4(*pair)["kv_slots"])
        for pair in (("free", "free-short"), ("free", "forced-short")):
            self.assertEqual((q4(*pair)["identical"], q4(*pair)["first_different"]), (0, 0))
        self.assertEqual(q4("free", "free-short")["kv_slots"], [9 + 1024, 9 + 203])
        self.assertEqual(len(self.commands), 1)
        self.assertEqual(list((Path(self.tmp.name) / "scratch").glob("capacity-*[!s]")), [])

    def test_check_rejects_faults(self):
        def broken(change):
            rows = copy.deepcopy(self.rows)
            change(rows, {r["case"]: r for r in rows if r["kind"] == "case"})
            return cases.check(rows)

        name = "missing-shipped-q4_k-table"
        self.assertTrue(broken(lambda rows, by: by[name]["env"].update({cases.BAN: "0"}))[0])
        self.assertTrue(broken(lambda rows, by: by["unset-unset-q8_0-simple_form"]["env"].update({cases.PIXELS: "1000000"}))[0])
        self.assertTrue(broken(lambda rows, by: by[name].update(eos=False))[0])
        self.assertTrue(broken(lambda rows, by: by[name].update(grid=[1, 2, 2]))[0])
        self.assertTrue(broken(lambda rows, by: by["pixels-forced-native-q4_k-simple_form"]["tokens"].pop())[0])
        self.assertTrue(broken(lambda rows, by: rows.pop())[0])

    def test_short_budget_reports_missing_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad, missing, _ = cases.check(fake_run(tmp, seconds=200)[0])
        self.assertEqual(bad, [])
        self.assertIn("no result: missing-shipped-q8_0-table", missing)
        self.assertNotIn("no result: missing-shipped-q4_k-simple_form", missing)

    def test_reduce_reports_the_amount_change(self):
        log = Path(self.tmp.name) / "rows.jsonl"
        log.write_text("".join(json.dumps(r) + "\n" for r in self.rows))
        receipt = Path(self.tmp.name) / "receipt.json"
        receipt.write_text(json.dumps(dict(outputs={"defaults.jsonl": pages.sha(log.read_bytes())})))
        with mock.patch.object(native_run, "truth", lambda *_: "Total 48.04"):
            data = cases.reduce(log, receipt, "")
        self.assertEqual(json.loads(cases.write(data)), json.loads(json.dumps(data)))
        got = {c["name"]: c["amounts"]["changed"] for c in data["cases"] if c["group"] in ("repeat", "ban")}
        self.assertEqual(got, {"shipped": [[["48.04"], ["36.04"]]], "shipped-ban0": []})
        self.assertEqual(data["ban_receipt"]["first"], [["48.04", "36.04"]])  # ban off, then default
        self.assertEqual(len(cases.tables(data)), 3)

    def test_pixel_step_needs_the_right_layout(self):
        import numpy as np
        from PIL import Image
        import torch
        _, h, w = REFS[cases.FORM]["grid"]
        rng = np.random.default_rng(0)
        want = torch.from_numpy(rng.integers(0, 256, (h * w, 1536)).astype(np.float32) / 127.5 - 1)
        batch = dict(pixel_values=want, image_grid_thw=torch.tensor([[1, h, w]]), input_ids=torch.ones(1, 4, dtype=torch.long),
                     attention_mask=torch.ones(1, 4, dtype=torch.long))
        tokens = REFS[cases.FORM]["tokens"]

        def model(pixel_values, input_ids, attention_mask, logits_to_keep, **_):
            self.assertEqual(input_ids.shape, attention_mask.shape)
            self.assertEqual(input_ids[0, 4:].tolist(), tokens[:-1])
            return types.SimpleNamespace(logits=(torch.eye(VOCAB)[torch.arange(logits_to_keep) % VOCAB] + pixel_values.mean())[None])

        fake = types.SimpleNamespace(__version__="0", AutoProcessor=mock.Mock(), Qwen3VLForConditionalGeneration=mock.Mock())
        fake.Qwen3VLForConditionalGeneration.from_pretrained.return_value.eval.return_value = model
        with tempfile.TemporaryDirectory() as tmp:
            for quant in native_run.QUANTS:
                for name in ("native", "resized"):
                    folder = Path(tmp) / f"pixels-forced-{name}-{quant}-simple_form"
                    folder.mkdir()
                    got = want.numpy() + (0.1 if name == "native" else 0)
                    (folder / "patches.bin").write_bytes(np.array([h * w, 1536, h, w], np.int32).tobytes() + got.astype(np.float32).tobytes())
                    for i in range(len(tokens)):
                        np.ones(VOCAB, np.float32).tofile(folder / (f"c0_decode{i}_logits.f32" if i else "c0_prefill_logits_last.f32"))
            photo = Path(tmp) / "form.png"
            Image.new("RGB", (4, 4)).save(photo)
            with mock.patch.dict(sys.modules, transformers=fake), mock.patch.object(native_run, "VOCAB", VOCAB), \
                    mock.patch.object(native_run, "image", lambda *_: photo), contextlib.redirect_stdout(io.StringIO()), \
                    mock.patch.object(cases.replay, "adapter", lambda *_: dict(inputs=lambda _: batch)):
                cases.pixels(tmp, tmp, "", "source")
            torch.set_grad_enabled(True)
            rows = native_run.read(Path(tmp) / "defaults.jsonl")
        patches = {r["source"]: r for r in rows if r["kind"] == "patches"}
        self.assertEqual(patches["resized"]["max_levels"], 0)
        self.assertGreater(patches["resized"]["swapped_mean_levels"], 10)
        self.assertAlmostEqual(patches["native"]["mean_levels"], 12.75, places=2)
        pairs = [tuple(r["pair"]) for r in rows if r["kind"] == "pixel_logits"]
        self.assertEqual(len(pairs), 8)
        again = next(r for r in rows if r.get("pair") == ["original/original", "original/original again"])
        self.assertEqual((again["max_abs"], again["below_097"]), (0, []))

    def test_upload_reuses_the_reviewed_worker(self):
        source = (HERE.parent / "native.py").read_text()
        for old, new in kernel.SWAPS:
            self.assertEqual(source.count(old), 1)
        self.assertTrue(kernel.native.BUDGET <= 90 * 60)
        for name in kernel.FILES:
            self.assertTrue((HERE.parents[5] / name).is_file(), name)


if __name__ == "__main__":
    unittest.main()
