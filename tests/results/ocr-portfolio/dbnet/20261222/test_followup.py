"""Checks of the follow-up runner, packer and evidence. No model and no network.

Run: python3 -m unittest discover -s tests/results/ocr-portfolio/dbnet/20261222 -v
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

LANE = Path(__file__).resolve().parent
sys.path[:0] = [str(LANE), str(LANE / "runner")]
import followup_import  # noqa: E402
import followup_kaggle  # noqa: E402
import followup_run  # noqa: E402
import fragments  # noqa: E402
import gate_import  # noqa: E402

FAKE = '''#!{python}
import json, os, struct, sys
a = sys.argv[1:]
gate = os.environ.get("CRISPEMBED_OCR_DET_SCORE_UNDILATED")
if a[0] == "detect":
    open(a[3], "wb").write(struct.pack("6f", *[.5] * 6))
    print(json.dumps(dict(map=[3, 2])))
    print(json.dumps(dict(x=0, y=0, w=2, h=1, score=.6)))
elif a[0] == "post":
    print(json.dumps(dict(x=0, y=0, w=2, h=1, score=.6 + .1 * int(a[-1]))))
elif a[0] == "pipeline":
    for arm in a[4:]:
        print(json.dumps(dict(arm=arm.split(":")[0], ms=1, peak_kb=2, regions=1)))
        print(json.dumps(dict(x=0, y=0, w=2, h=1, score=.6, rec=.9, text_hex=b"ab".hex())))
        for _ in range(2):
            print(json.dumps(dict(detector=1, ms=1, boxes=[])))
elif gate != "0":
    print(json.dumps(dict(text=str(gate), regions=[dict(bbox=[0, 0, 2, 1], confidence=.9, engine_score=.6, text="ab")])))
'''


def frozen():
    return json.loads((LANE / "gate_pages.json").read_text(encoding="utf-8"))["pages"]


def run(tmp_path):
    tool = tmp_path / "tool"
    tool.write_text(FAKE.replace("{python}", sys.executable))
    tool.chmod(0o755)
    pages, result = [p for p in frozen() if p["kind"] != "synthetic" or p["name"] == "synth_00_noise"], {}
    followup_run.capture(tool, tool, "det", "rec", {p["name"]: p["name"] for p in frozen()}, pages, tmp_path, tmp_path,
                         lambda: 9999, result)
    return result


class Followup(unittest.TestCase):
    def folder(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        return Path(t.name)

    @unittest.skipUnless(hasattr(os, "wait4") and hasattr(os, "killpg"), "POSIX worker resource accounting")
    def test_the_capture_runs_every_planned_arm(self):
        plan = [("simple_form", ("unset", "on")), ("invoice_grid", ("unset", "on", "zero"))]
        tmp_path = self.folder()
        with mock.patch.object(followup_run, "PLAN", plan), mock.patch.dict(
                "os.environ", CRISPEMBED_OCR_DET_SCORE_UNDILATED="leaked"):
            result = run(tmp_path)
        assert set(result["large"]["arms"]) == {"unset", "on", "rollback"}
        assert [len(p["arms"]) for p in result["large"]["processes"]] == [1, 2]
        assert all(p["rc"] == 0 and p["peak_kb"] > 0 for p in result["large"]["processes"])
        assert {k: {a: r["text"] for a, r in v.items()} for k, v in result["cli"].items()} == dict(
            simple_form=dict(unset="None", on="1"), invoice_grid=dict(unset="None", on="1", zero=""))
        assert not result["cli"]["invoice_grid"]["zero"]["review"]
        page = result["candidates"]["simple_form"]
        assert page["map"] == [3, 2] and page["same_geometry"] and page["boxes"] == [[0, 0, 2, 1, .6, .7]]
        assert json.loads((tmp_path / "followup-capture.json").read_text(encoding="utf-8")) == result

    @unittest.skipUnless(hasattr(os, "wait4") and hasattr(os, "killpg"), "POSIX worker resource accounting")
    def test_a_process_that_exceeds_its_limit_is_killed(self):
        tmp_path = self.folder()
        got = followup_run.measure([sys.executable, "-c", "import time; time.sleep(60)"], None, tmp_path / "o", tmp_path / "e", 1)
        assert got["rc"] == -9 and got["seconds"] < 30

    def test_the_plan_covers_every_page_once(self):
        names = [n for n, _ in followup_run.PLAN]
        assert sorted(names) == sorted(p["name"] for p in frozen())
        assert names[:4] == ["simple_form", "commons_example_receipt", "receipt_historical", "invoice_grid"]

    def test_the_packer_only_changes_the_name_and_runner(self):
        old = (LANE / "runner/kaggle_run.py").read_text(encoding="utf-8")
        new = followup_kaggle.patch(old)
        pairs = [(a, b) for a, b in zip(old.splitlines(), new.splitlines()) if a != b]
        assert len(old.splitlines()) == len(new.splitlines()) and len(pairs) == 3
        with self.assertRaises(SystemExit):
            followup_kaggle.patch(new)


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report, cls.receipt = (followup_import.load(f"followup-{n}.json") for n in ("report", "receipt"))
        cls.capture = followup_import.unpacked(followup_import.load("followup-capture.json"))
        cls.traced = followup_import.load("followup-fragments.json")

    def test_report_and_summary_reproduce(self):
        files = followup_import.results(self.capture, followup_import.load("followup-large-fragments.json"))
        for name, text in files.items():
            self.assertEqual((followup_import.OUT / name).read_text(encoding="utf-8"), text)

    def test_nothing_is_missing(self):
        self.assertEqual(self.report["missing"], [])
        self.assertEqual(len(self.report["cli"]), 29)
        self.assertEqual(set(self.capture["large"]["arms"]), {"unset", "on", "rollback"})

    def test_setup_matches_the_gate_run_and_a_difference_is_named(self):
        old, before = followup_import.load("gate-capture.json")["source"], followup_import.load("gate-receipt.json")
        self.assertEqual(followup_import.same_setup(self.capture["source"], old, self.receipt, before), [])
        other = dict(self.capture["source"], runtime_sha256="0")
        self.assertEqual(followup_import.same_setup(other, old, self.receipt, before), ["runtime_sha256"])

    def test_matching_controls(self):
        got = self.report["controls"]
        self.assertEqual((got["detector_boxes_equal"], got["detector_pages"]), (28, 28))
        self.assertTrue(all(got["cli_text_equal"].values()))
        checks = self.report["large"]["row"]["checks"]
        self.assertTrue(all(checks[k] for k in ("off_identical", "on_identical", "off_uses_option", "on_uses_option")))
        self.assertTrue(all(c["zero_equals_unset"] for c in self.report["cli"].values() if "zero_equals_unset" in c))

    def test_a_moved_box_breaks_the_control(self):
        old = gate_import.unpack(followup_import.load("gate-capture.json"))["pages"]
        changed = json.loads(json.dumps(self.capture))
        changed["candidates"]["columns"]["detector"][0][0] += 0.01
        self.assertEqual(followup_import.controls(changed, old)["detector_boxes_differ"], ["columns"])

    def test_noise_harm_is_boxes_without_text(self):
        harm = [b for n, p in self.traced["pages"].items() if n.endswith("_noise") for b in p["added"] if b["cost"] > 0]
        self.assertEqual((len(harm), sum(b["ink"] == 0 for b in harm)), (15, 13))
        empty = [c["no_text"] for c in self.traced["candidates"].values()]
        self.assertEqual([sum(c[k] for c in empty) for k in ("count", "default", "gate")], [61, 0, 13])


class Fragments(unittest.TestCase):
    def test_strokes_and_specks(self):
        page = np.full((40, 60), 255, np.uint8)
        page[5:17, 10] = 0
        page[30, 40] = page[31, 41] = 0
        self.assertEqual(fragments.stroke(page, [5, 2, 20, 20], 1), 12)
        self.assertEqual(fragments.stroke(page, [5, 2, 20, 20], 0.5), 6)
        self.assertEqual(fragments.stroke(page, [35, 25, 15, 10], 1), 2)
        self.assertEqual(fragments.stroke(255 - page, [5, 2, 20, 20], 1), 12)
        left = fragments.despeckle(page) < 0.5
        self.assertFalse(left[30:32].any())
        self.assertTrue(left[6:16, 10].all())

    def test_wrong_seed_is_refused(self):
        with self.assertRaises(SystemExit):
            fragments.text_ink(np.full((40, 60), 128, np.uint8), 1)


if __name__ == "__main__":
    unittest.main()
