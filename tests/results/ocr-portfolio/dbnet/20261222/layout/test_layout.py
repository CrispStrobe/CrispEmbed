"""Tests of the table rule, the scorer, the worker and the packer. Runs no model.

  python3 -m unittest test_layout
"""
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import table_rule
import rule
import layouts
import layout_score as ls

sys.path.insert(0, str(ls.LANE / "runner"))
import layout_kaggle
import layout_run

PAGES = ls.load(ls.HERE / "pages.json")
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()


def two_columns(top, rows=8):
    """Two columns of 80-wide lines, in reading order."""
    return [[x, top + 20 * k, x + 80, top + 20 * k + 10] for x in (0, 120) for k in range(rows)]


class Rule(unittest.TestCase):
    def test_identities(self):
        for seed in range(20):
            for name, case in layouts.cases(seed).items():
                boxes = case["boxes"]
                self.assertEqual(table_rule.order(boxes), rule.order(boxes), name)
                self.assertEqual(table_rule.order(boxes, range(len(boxes))), ls.evaluate.rows_order(boxes), name)
        for seed in range(200):
            r = random.Random(seed)
            boxes = [[x, y, x + r.randint(0, 90), y + r.randint(0, 14)] for x, y in
                     ((r.randint(0, 200), r.randint(0, 200)) for _ in range(r.randint(0, 60)))]
            table = r.sample(range(len(boxes)), len(boxes) // 3)
            self.assertEqual(sorted(table_rule.order(boxes, table)), list(range(len(boxes))))
            self.assertEqual(table_rule.order(boxes), rule.order(boxes))
            self.assertEqual(table_rule.order(boxes, range(len(boxes))), ls.evaluate.rows_order(boxes))

    def test_table_above_prose(self):
        table, prose = two_columns(0), [[a, b + 300, c, d + 300] for a, b, c, d in two_columns(0)]
        boxes = table + prose
        members = table_rule.members(boxes, [[0, 0, 200, 160]])
        self.assertEqual(members, set(range(16)))
        got = table_rule.order(boxes, members)
        self.assertEqual(got[:4], [0, 8, 1, 9])          # table row by row
        self.assertEqual(got[16:], list(range(16, 32)))  # prose column by column
        self.assertNotEqual(rule.order(boxes)[:4], got[:4])

    def test_known_limit_table_in_one_column(self):
        boxes = two_columns(0)
        self.assertEqual(rule.order(boxes), list(range(16)))
        got = table_rule.order(boxes, table_rule.members(boxes, [[0, 60, 80, 100]]))
        self.assertNotEqual(got, list(range(16)))


class Protocol(unittest.TestCase):
    def test_frozen_inputs(self):
        for name, want in PAGES["sources"].items():
            self.assertEqual(sha(ls.ROOT / name), want, name)
        self.assertEqual(subprocess.run([sys.executable, "-B", str(ls.HERE / "freeze_pages.py"), "--check"]).returncode, 0)
        self.assertEqual(len(PAGES["pages"]), 47)
        self.assertEqual([p["name"] for p in PAGES["pages"][:2]], PAGES["keys"])
        self.assertTrue(all(p["licence"] == "Public domain" for p in PAGES["pages"] if p["set"] == "wikisource"))

    def test_model_pin_is_the_registered_hash(self):
        self.assertIn(PAGES["layout_model"]["sha256"], (ls.ROOT / "examples/cli/model_hashes.h").read_text())


class Measures(unittest.TestCase):
    def test_word_inversions(self):
        texts = ["Two,", "one", "the", "the", "three"]
        self.assertEqual(ls.word_inversions("One the two three four", texts, range(5)), (1, 3))
        self.assertEqual(ls.word_inversions("One the two three four", texts, [1, 0, 2, 3, 4]), (0, 3))

    def test_blocks_and_coverage(self):
        blocks = [dict(bbox=[0, 0, 10, 10]), dict(bbox=None), dict(bbox=[5, 0, 20, 10])]
        self.assertEqual(ls.block_order(blocks, [[0, 0, 4, 4], [6, 0, 8, 4], [14, 0, 16, 4], [40, 0, 44, 4]]), [0, None, 2, None])
        boxes = [[0, y, 10, y + 10] for y in range(0, 100, 10)]
        for bottom, want in ((100, "found"), (70, "partial"), (30, "missed")):
            self.assertEqual(ls.coverage(boxes, [[0, 0, 10, bottom]], [[0, 0, 10, 100]])["result"], want)
        self.assertEqual(ls.coverage(boxes, [[0, 0, 10, 100]], [[0, 0, 10, 50]])["false"], 5)


def fake_capture(find_tables=True):
    """Earlier boxes and text, or gold words in block boxes, with gold tables as the layout.
    Made up, to run the scorer. Never written to a file."""
    corpus = {p["id"]: p for p in ls.load(ls.ROOT / "docs/ocr-gold-corpus-v1.json")["pages"]}
    before = ls.gate_import.unpack(ls.load(ls.LANE / "hosted/gate-capture.json"))["pages"]
    out = dict(source={}, blocked={}, skipped=[], layout={}, boxes={}, pipeline={}, no_layout={})
    for page in PAGES["pages"]:
        name = page["name"]
        areas = page["tables"] or [] if find_tables else []
        out["layout"][name] = [dict(ms=1, regions=[["table", 0.9, *a] for a in areas] + [["text", 0.1, 0, 0, 9, 9]])] * 2
        if page["set"] == "wikisource":
            boxes = ls.order_score.simulate(corpus[name])[0]
            texts = [f"word{i}" for i in range(len(boxes))]
        elif "on" in before.get(name, dict(arms={}))["arms"]:
            regions = before[name]["arms"]["on"]["regions"]
            boxes = [[x, y, x + w, y + h] for x, y, w, h, _ in (r["box"] for r in regions)]
            texts = [r["text"] for r in regions]
        else:
            continue
        if page["route"] == "boxes":
            out["boxes"][name] = dict(boxes=[[a, b, c - a, d - b, 1] for a, b, c, d in boxes])
            continue
        out["pipeline"][name] = dict(
            rc=0, ms=1, stage_ms=1, peak_kb=1, boxes=boxes, text=texts, reading_order=ls.evaluate.rows_order(boxes),
            layout=[dict(label="table", confidence=0.9, box=a) for a in areas], not_comparable=None,
            in_table=sorted(table_rule.members(boxes, areas)))
    return out


class Scorer(unittest.TestCase):
    def test_found_and_missed_tables(self):
        good = ls.score(fake_capture())
        self.assertEqual(good["missing"], ["commons_test_ocr_document pipeline"])
        self.assertEqual(good["verdict"]["failed_checks"], [])
        self.assertEqual(good["verdict"]["contributor_table"], "found")
        key = good["simulated"]["en-2col-eb1911-v25-5"]["inversions"]
        self.assertEqual((key["rows"], key["rule"]), (730, 14491))  # order/README.md
        self.assertEqual(key["table_rule"], 730)
        ls.summary(good)
        bad = ls.score(fake_capture(False))
        self.assertEqual((bad["verdict"]["contributor_table"], bad["verdict"]["result"]), ("missed", "refuted"))
        self.assertEqual(bad["simulated"]["en-2col-eb1911-v25-5"]["inversions"]["table_rule"], 14491)

    def test_worse_table_page_refutes(self):
        page = dict(role="table", edits=dict(rows=5, rule=6, table_rule=6), word_inversions=dict(rows=0, rule=0, table_rule=0),
                    checks={})
        report = dict(captured=dict(a=page), captured_boxes={}, simulated={}, missing=[])
        self.assertTrue(ls.verdict(report)["refuted"])
        page["role"] = "two_column"
        self.assertFalse(ls.verdict(report)["refuted"])


REVIEW = dict(
    schema="crispembed.ocr.review", schema_version=1, reading_order=[0],
    geometry=dict(ls.collect.SPACES, input_width=9, input_height=9, recognition_width=9, recognition_height=9,
                  coordinates_valid_for_input=True, cleanup_applied=False),
    capabilities=dict(layout_configured=True), stages=[dict(elapsed_ms=2.0)],
    regions=[dict(bbox=[1, 1, 2, 2], text="a")], layout=[])
TOOL = """#!{python}
import json, sys
a = sys.argv[1:]
if a[0] == "regions":
    print(json.dumps(dict(init_ms=1, peak_kb=1)))
    for i in range(len(a) - 3):
        for _ in range(2):
            print(json.dumps(dict(page=i, ms=1, peak_kb=1, regions=[])))
elif a[0] == "boxes":
    for i in range(len(a) - 2):
        print(json.dumps(dict(page=i, ms=1, peak_kb=1, boxes=[[1, 1, 2, 2, 0.9]])))
else:
    open(a[5], "w").write({review!r})
    print(json.dumps(dict(ms=3, peak_kb=1, regions=1)))
"""


class Worker(unittest.TestCase):
    """The whole worker with a stand-in tool, stand-in downloads and no build."""

    def run_worker(self, folder, drift=()):
        out, scratch, synth = (folder / n for n in ("out", "scratch", "synth"))
        for p in (out, scratch, synth, scratch / "build"):
            p.mkdir()
        tool = scratch / "build/det01-layout"
        tool.write_text(TOOL.format(python=sys.executable, review=json.dumps(REVIEW)))
        tool.chmod(0o755)
        want = {p["name"]: p["sha256"] for p in PAGES["pages"]}
        gate = {p.get("synth"): p["sha256"] for p in ls.load(ls.LANE / "gate_pages.json")["pages"]}
        models = dict(layout_run.EXPECTED["models"], **{PAGES["layout_model"]["file"]: PAGES["layout_model"]["sha256"]})
        real = layout_run.sha

        def fake_sha(path):
            path = Path(path)
            return ("0" * 64 if path.stem in drift else want.get(path.stem) if path.parent.name == "pages" else
                    gate.get(path.name) or models.get(path.name) or real(path))
        opened = lambda *a, **k: mock.MagicMock(__enter__=lambda s: mock.Mock(read=lambda n: b"x"))
        hub = mock.Mock(hf_hub_download=lambda repo, name, revision: str(scratch / name))
        env = dict(HEAVY_OUT=str(out), HEAVY_SCRATCH=str(scratch), SYNTH_PAGES=str(synth), GATE_SECONDS="9000",
                   GATE_COMMIT="c", GATE_BASE="b")
        with mock.patch.dict(os.environ, env), mock.patch.object(layout_run, "sha", fake_sha), \
                mock.patch.object(layout_run.urllib.request, "urlopen", opened), mock.patch.object(layout_run.time, "sleep"), \
                mock.patch.object(layout_run.sp, "check_call") as build, mock.patch.dict(sys.modules, huggingface_hub=hub), \
                mock.patch("builtins.print"):
            try:
                layout_run.main()
            finally:
                self.built = build.called
        return out

    @unittest.skipUnless(hasattr(os, 'wait4'), 'Hosted worker measures subprocesses with wait4')
    def test_complete_run_and_import(self):
        with tempfile.TemporaryDirectory() as t:
            out = self.run_worker(Path(t), drift=("en-nature-1836-12",))
            raw = ls.load(out / "layout-raw.json")
            self.assertTrue(raw["complete"])
            self.assertEqual(list(raw["blocked"]), ["en-nature-1836-12"])
            self.assertEqual((len(raw["layout"]), len(raw["boxes"]), len(raw["pipeline"]), len(raw["no_layout"])), (46, 8, 38, 3))
            (out / "receipt.json").write_text(json.dumps(dict(outputs={p.name: sha(p) for p in out.iterdir()})))
            data, _ = ls.compact(out)
            self.assertEqual(data["pipeline"]["columns"]["boxes"], [[1, 1, 3, 3]])
            (out / "layout-raw.json").write_text("{}")
            with self.assertRaises(SystemExit):
                ls.compact(out)

    def test_blocked_counterexample_stops_before_the_build(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaisesRegex(SystemExit, "counterexample"):
                self.run_worker(Path(t), drift=(PAGES["keys"][1],))
            self.assertFalse(self.built)


class Packer(unittest.TestCase):
    def test_patch(self):
        source = layout_kaggle.patch((ls.LANE / "runner/kaggle_run.py").read_text())
        compile(source, "worker", "exec")
        self.assertIn("layout/layout_run.py", source)
        with self.assertRaises(SystemExit):
            layout_kaggle.patch(source)


if __name__ == "__main__":
    unittest.main()
