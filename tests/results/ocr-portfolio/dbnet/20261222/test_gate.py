"""Run: python3 -m unittest discover -s tests/results/ocr-portfolio/dbnet/20261222 -v"""
import copy
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess as sp
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "runner")]
import evaluate as ev  # noqa: E402
import gate_import  # noqa: E402
import gate_run  # noqa: E402
import gate_score as gs  # noqa: E402

NAME = "CRISPEMBED_OCR_DET_SCORE_UNDILATED"
FROZEN = json.loads((ev.HERE / "gate_pages.json").read_text(encoding="utf-8"))
LABELS = json.loads((ev.HERE / "labels.json").read_text(encoding="utf-8"))


def region(x, y, text, w=20, h=10):
    return dict(box=[x, y, w, h, 0.9], rec=0.8, text=text)


def arm(regions, other=()):
    """`other` are the boxes of the opposite gate state."""
    boxes = lambda rows: dict(ms=1.0, boxes=[r["box"] for r in rows])
    return dict(ms=10.0, peak_kb=2048, regions=list(regions)), boxes(regions), boxes(other)


def run_of(off, on, names=("unset", "on", "zero", "rollback")):
    out = {}
    for n in names:
        data, own, rest = arm(on, off) if n in gs.ON else arm(off, on)
        out[n] = dict(data, detector=[rest, own] if n in gs.ON else [own, rest])
    return out


class Text(unittest.TestCase):
    def test_distance_matches_plain_dynamic_programming(self):
        def slow(a, b):
            row = list(range(len(b) + 1))
            for i, x in enumerate(a, 1):
                last, row[0] = row[0], i
                for j, y in enumerate(b, 1):
                    last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
            return row[-1]
        r = random.Random(1)
        for _ in range(400):
            a, b = ("".join(r.choices("abcé ", k=r.randrange(90))) for _ in "ab")
            self.assertEqual(gs.distance(a, b), slow(a, b))

    def test_empty_output_costs_the_page(self):
        s = gs.text_score("Total 12\nCash", "")
        self.assertEqual((s["edits"], s["characters"], s["matched"], s["extra"]), (13, 13, 0, 0))

    def test_case_and_line_breaks_do_not_count_but_fragments_and_order_do(self):
        s = gs.text_score("Total 12\nCash", "TOTAL\n12 CASH")
        self.assertEqual((s["edits"], s["extra"], s["in_order"]), (0, 0, 3))
        self.assertGreater(s["edits_exact_case"], 0)
        s = gs.text_score("a b c", "c a b x")
        self.assertEqual((s["matched"], s["extra"], s["in_order"]), (3, 1, 2))

    def test_repeated_words_match_once_each(self):
        s = gs.text_score("a a b", "a a a")
        self.assertEqual((s["matched"], s["extra"]), (2, 1))

    def test_assembly_uses_the_pipeline_row_order(self):
        self.assertEqual(gs.assembled([region(50, 12, "b"), region(10, 40, "c"), region(10, 10, " a ")]), "a\nb\nc")


class Checks(unittest.TestCase):
    off, on = [region(10, 10, "a")], [region(10, 10, "a"), region(40, 10, "b")]

    def test_rollback_and_option(self):
        c = gs.checks(dict(arms=run_of(self.off, self.on)))
        self.assertTrue(all(c[k] for k in ("off_identical", "on_identical", "off_uses_option", "on_uses_option",
                                           "option_changes_boxes")))
        self.assertEqual(c["off_arms"], ["unset", "zero", "rollback"])

    def test_sticky_gate_fails(self):
        run = run_of(self.off, self.on)
        run["rollback"]["regions"] = copy.deepcopy(self.on)
        c = gs.checks(dict(arms=run))
        self.assertFalse(c["off_identical"] or c["off_uses_option"])

    def test_gate_without_effect_fails(self):
        run = run_of(self.off, self.on)
        run["on"]["regions"] = [region(11, 10, "a")]
        self.assertFalse(gs.checks(dict(arms=run))["on_uses_option"])

    def test_region_without_text_is_counted_not_hidden(self):
        run = run_of(self.off, self.on)
        run["on"]["regions"] = self.on[1:]
        c = gs.checks(dict(arms=run))
        self.assertTrue(c["on_uses_option"])
        self.assertEqual(c["on_regions_without_text"], [1])


class Report(unittest.TestCase):
    def test_every_missing_page_and_arm_is_named(self):
        r = gs.score(FROZEN, LABELS, dict(source={}, pages={}))
        self.assertEqual(len(r["missing"]), sum(len(p["arms"]) for p in FROZEN["pages"]))

    def test_perfect_and_empty_outputs(self):
        pages = {}
        for p in FROZEN["pages"]:
            words = LABELS["pages"].get(p["name"], {}).get("words")
            on = ([region(w["box"][0], w["box"][1], w["text"], w["box"][2] - w["box"][0], w["box"][3] - w["box"][1])
                   for w in words] if words else [region(5, 5 + 20 * i, t) for i, t in enumerate(p["text"].split("\n"))])
            pages[p["name"]] = dict(arms=run_of([], on, [a.split(":")[0] for a in p["arms"]]))
        r = gs.score(FROZEN, LABELS, dict(source={}, pages=pages))
        self.assertEqual((r["missing"], r["totals"]["synthetic"]["pages"]), ([], 20))
        total = r["totals"]["synthetic"]["arms"]
        self.assertEqual((total["on"].get("edits", 0), total["unset"]["edits"]), (0, total["on"]["characters"]))
        words = r["pages"]["commons_example_receipt"]["arms"]
        self.assertEqual((words["on"]["words"]["coverage"]["found"], words["unset"]["words"]["coverage"]["found"]), (70, 0))
        self.assertIn("Gate checks failed: none. Missing arms: none.", gs.summary(r))

    def test_capture_parser_drops_an_interrupted_arm(self):
        head = dict(arm="on", ms=1, peak_kb=1, regions=1)
        row = dict(x=1, y=2, w=3, h=4, score=0.5, rec=0.6, text_hex="c3a9")
        det = [dict(detector=s, ms=1, boxes=[]) for s in (False, True)]
        lines = [json.dumps(x) for x in (head, row, *det, dict(head, arm="zero"), row, det[0])]
        arms = gate_run.parse(lines)
        self.assertEqual((list(arms), arms["on"]["regions"][0]["text"]), (["on"], "é"))


class Frozen(unittest.TestCase):
    def test_pages_are_unique_and_repository_images_match(self):
        pages = FROZEN["pages"]
        self.assertEqual(len({p["sha256"] for p in pages}), 29)
        self.assertEqual(sum("synth" in p for p in pages), 20)
        for p in pages:
            if "image" in p:
                self.assertEqual(ev.hashlib.sha256((ev.ROOT / p["image"]).read_bytes()).hexdigest(), p["sha256"])

    def test_labels_and_text_agree_on_the_labelled_pages(self):
        text = {p["name"]: p["text"] for p in FROZEN["pages"]}
        for name, page in LABELS["pages"].items():
            self.assertEqual(sorted(w["text"] for w in page["words"]), sorted(text[name].split()))

    def test_every_page_has_off_on_and_rollback(self):
        for p in FROZEN["pages"]:
            names = [a.split(":")[0] for a in p["arms"]]
            self.assertEqual((names[:2], "rollback" in names), (["unset", "on"], True))
            self.assertLessEqual(set(names), set(gs.OFF + gs.ON))


class Source(unittest.TestCase):
    source = (ev.ROOT / "src/ocr_pipeline.cpp").read_text(encoding="utf-8")

    def test_gate_is_off_by_default_and_read_on_every_call(self):
        body = self.source[self.source.index("run_raw("):self.source.index("detect_rgb_ex(")]
        self.assertEqual(self.source.count(NAME), 1)
        self.assertRegex(body, rf'if \(core_env::on\("{NAME}"\)\) detector_options\.score_undilated = true;')
        self.assertNotRegex(body, r"static[^\n]*" + NAME)

    def test_only_the_ocr_pipeline_reads_the_gate(self):
        found = sp.run(["git", "grep", "-l", NAME, "--", "src", "examples"], cwd=ev.ROOT, text=True, capture_output=True)
        self.assertEqual(found.stdout.split(), ["src/ocr_pipeline.cpp"])

    def test_defaults_and_inpainting_are_unchanged(self):
        header = (ev.ROOT / "src/ocr_detect.h").read_text(encoding="utf-8")
        self.assertRegex(header, r"bool score_undilated = false;")
        self.assertRegex(header, r"float max_upscale = 1\.0f;")
        inpaint = (ev.ROOT / "examples/cli/inpaint_cli.cpp").read_text(encoding="utf-8")
        self.assertTrue(re.search(r'explicitly_off\("CRISPEMBED_INPAINT_TEXT_MASK_SCORE_UNDILATED"\)', inpaint))


class Hosted(unittest.TestCase):
    """The committed hosted run: hosted/gate-*."""

    @classmethod
    def setUpClass(cls):
        load = lambda name: json.loads((gate_import.OUT / name).read_text(encoding="utf-8"))
        cls.capture, cls.report = gate_import.unpack(load("gate-capture.json")), load("gate-report.json")
        cls.receipt = load("gate-receipt.json")

    def test_capture_is_the_kernel_output_and_scores_reproduce(self):
        digest = hashlib.sha256(gs.dump(self.capture).encode()).hexdigest()
        self.assertEqual(digest, self.receipt["outputs"]["gate-capture.json"])
        for name, text in gate_import.results(self.capture).items():
            self.assertEqual(text, (gate_import.OUT / name).read_text(encoding="utf-8"), name)
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), self.receipt["outputs"][name])

    def test_kernel_ran_the_committed_lane_files(self):
        lane = ev.HERE.relative_to(ev.HERE.parents[4]).as_posix() + "/"
        files = {k: v for k, v in self.receipt["overlay"].items() if k.startswith(lane)}
        self.assertEqual(len(files), len(self.receipt["overlay"]) - 1)  # the other one is the runtime file
        for name, digest in files.items():
            self.assertEqual(hashlib.sha256((ev.HERE / name[len(lane):]).read_bytes()).hexdigest(), digest, name)
        self.assertEqual(self.receipt["overlay"]["src/ocr_pipeline.cpp"], self.capture["source"]["runtime_sha256"])

    def test_only_the_large_page_is_missing(self):
        large = FROZEN["pages"][-1]["name"]
        for page in FROZEN["pages"][:-1]:
            run = self.capture["pages"][page["name"]]
            self.assertEqual((run["rc"], set(run["arms"])), (0, {a.split(":")[0] for a in page["arms"]}), page["name"])
        self.assertNotIn(large, self.capture["pages"])
        self.assertEqual(self.report["missing"], [f"{large} {arm}" for arm in ("unset", "on", "rollback")])

    def test_only_the_form_has_a_complete_cli_comparison(self):
        runs = {n: set(p["cli"]) for n, p in self.capture["pages"].items() if p.get("cli")}
        self.assertEqual(runs, {"simple_form": {"unset", "on", "zero"}, "commons_example_receipt": {"unset"}})

    def test_off_states_and_on_states_agree_on_every_page(self):
        for name, page in self.capture["pages"].items():
            arms = {a: d["regions"] for a, d in page["arms"].items()}
            for arm, regions in arms.items():
                same = "on" if arm in ("on", "on_again", "option", "cap1_on") else "unset"
                self.assertEqual(regions, arms[same], f"{name} {arm}")
            self.assertNotEqual(arms["on"], arms["unset"], name)


if __name__ == "__main__":
    unittest.main()
