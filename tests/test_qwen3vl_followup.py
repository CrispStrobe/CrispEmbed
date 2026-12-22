"""Checks for the follow-up job that fills missing Qwen3-VL 2B page rows. No model weights are read."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

LANE = Path(__file__).parent / "results/ocr-portfolio/qwen3vl/20261222"
sys.path.insert(0, str(LANE))
sys.path.insert(0, str(Path(__file__).parent))
import followup  # noqa: E402
import recipes  # noqa: E402
import replay  # noqa: E402
import test_qwen3vl_replay as base  # noqa: E402

FIRST = json.loads((LANE / "pages.json").read_text(encoding="utf-8"))


class Logits(list):
    """Token choices standing in for logits."""
    def cpu(self):
        return self

    def argmax(self, _):
        return SimpleNamespace(tolist=lambda: list(self))


def fake_log(plan, left=lambda: 1e6, wrong=None):
    """Run the case loop with a stand-in model whose finished rows are those of the first job."""
    refs = {p: r["tokens"] for p, r in plan["references"].items()}
    state = dict(arm=None)
    text = io.StringIO()
    replay.EMITTED.clear()

    def inputs(page):
        state["page"] = page
        array = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: SimpleNamespace(tobytes=page.encode)))
        return dict(page=page, input_ids=array, pixel_values=array,
                    image_grid_thw=[SimpleNamespace(tolist=lambda: plan["references"][page]["grid"])])

    def compare(saved, _):
        old = FIRST["arms"].get(state["arm"], {}).get(state["page"])
        row = {k: v for k, v in (old or FIRST["arms"]["q8_0"][state["page"]]).items() if k != "text"}
        return dict(row, positions=len(saved))

    def score(batch, ids):
        state["page"] = batch["page"]
        return Logits([1, *ids[1:]] if wrong == batch["page"] else ids)

    def greedy(batch, cap, prefix=()):
        return refs[batch["page"]][len(prefix):]

    names = {id(rules): arm for arm, rules in recipes.PAGE_ARMS.items()}
    with contextlib.redirect_stdout(text), mock.patch.object(replay, "compare_logits", compare):
        replay.emit("inputs", **{k: plan[k] for k in ("code_sha256", "images_sha256", "weight_files_sha256", "prompt", "max_pixels", "cap")})
        replay.emit("setup", seconds=1, **plan["setup"])
        replay.emit("weights", worst_relative_error=plan["worst_relative_error"])
        replay.emit("fox_reference", exact=True, logits=plan["fox_logits"])
        replay.emit("fox_restored", identical=True)
        followup.case_rows(plan, list(refs), inputs, lambda ids: f"text {ids}", greedy, score,
                           lambda rules, act: state.update(arm=names[id(rules)]), left)
        replay.emit("done", counts=replay.count(replay.EMITTED), seconds=2)
    return text.getvalue() + "\nWORKER EXIT 0\n"


def edit(log, change):
    """Change rows and keep the completion row consistent, so that only the change itself can be found."""
    rows = followup.read_rows(log)
    rows = [r for r in rows[:-1] if change(r) is not False]
    done = dict(kind="done", counts=replay.count([r["kind"] for r in rows]), seconds=2)
    return "".join(f"ROW {json.dumps(r)}\n" for r in [*rows, done]) + "WORKER EXIT 0\n"


class Manifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = followup.cases_file()

    def test_missing_rows_are_the_skipped_ones(self):
        missing = {(c["kind"], c["arm"], c["page"]) for c in self.plan["cases"] if c["role"] == "missing"}
        skipped = {({"text": "text", "logits": "page"}[r["step"]], r["arm"], r["page"]) for r in FIRST["skipped"]}
        self.assertEqual(missing, skipped)
        self.assertEqual((len(missing), sum(k == "text" for k, *_ in missing)), (32, 5))
        self.assertEqual([c["role"] for c in self.plan["cases"][:5]], ["missing"] * 5)
        self.assertEqual({(c["kind"], c["arm"], c["start"]) for c in self.plan["cases"][:5]}, {("text", "q8_0", 0)})

    def test_controls_repeat_finished_rows(self):
        controls = [c for c in self.plan["cases"] if c["role"] == "control"]
        self.assertEqual(len(controls), 8)
        for c in controls:
            old = FIRST["arms"][c["arm"]][c["page"]]
            if c["kind"] == "text":
                self.assertEqual(c["start"], old["text"]["start"])
                self.assertFalse(old["text"]["exact"])

    def test_pins(self):
        plan = self.plan
        self.assertEqual({k: FIRST[k] for k in plan["first_job"]}, plan["first_job"])
        self.assertEqual(plan["code_sha256"]["recipes.py"], followup.sha((LANE / "recipes.py").read_bytes()))
        self.assertEqual((plan["weight_files_sha256"], plan["prompt"]), (replay.SHA, replay.PAGE_PROMPT))
        self.assertEqual({k: v for k, v in plan["images_sha256"].items() if k in replay.FORMS}, replay.FORMS)
        for page, ref in plan["references"].items():
            self.assertEqual(followup.sha(ref["tokens"]), FIRST["pages"][page]["tokens_sha256"])
            self.assertEqual(ref["tokens_sha256"], FIRST["pages"][page]["tokens_sha256"])

    def test_another_log_is_refused(self):
        with self.assertRaisesRegex(ValueError, "not the one"):
            followup.manifest(LANE / "HANDOFF.md", LANE / "HANDOFF.md")


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = followup.cases_file()
        cls.log = fake_log(cls.plan)

    def rejects(self, log, reason):
        with self.assertRaisesRegex(ValueError, reason):
            followup.check(log, self.plan)

    def test_complete_run(self):
        counts = followup.check(self.log, self.plan)[-1]["counts"]
        self.assertEqual((counts["page_reference"], counts["text"], counts["page"]), (8, 6, 34))

    def test_it_is_not_a_complete_page_run(self):
        with self.assertRaisesRegex(ValueError, "page: missing"):
            replay.check(self.log, list(FIRST["pages"]))

    def test_short_runs(self):
        self.rejects(fake_log(self.plan, left=lambda: 80), "skipped")
        clock = iter([1e6] * 30)
        self.rejects(fake_log(self.plan, left=lambda: next(clock, 0)), "skipped")
        self.rejects(self.log.replace("WORKER EXIT 0", "WORKER EXIT 1"), "worker exit")
        self.rejects(self.log.splitlines()[0], "completion row")

    def test_another_reference(self):
        self.rejects(fake_log(self.plan, wrong="table.png"), "does not reproduce the reference")

    def test_changed_rows(self):
        def at(kind, **new):
            return lambda r: r.update(new) if r["kind"] == kind else None
        self.rejects(edit(self.log, at("setup", torch="2.15.0")), "setup differs")
        self.rejects(edit(self.log, at("inputs", images_sha256={})), "images_sha256 differs")
        self.rejects(edit(self.log, at("inputs", code_sha256={})), "code_sha256 differs")
        self.rejects(edit(self.log, at("weights", worst_relative_error={})), "weights differs")
        self.rejects(edit(self.log, at("page_reference", regenerated=False)), "regeneration differs")
        self.rejects(edit(self.log, at("text", eos=False)), "eos differs")
        for role in ("missing", "control"):
            for kind in ("page", "text"):
                seen = []
                drop = lambda r: False if r["kind"] == kind and r["role"] == role and not seen and not seen.append(1) else None
                self.rejects(edit(self.log, drop), "cases differs")

    def test_unplanned_or_repeated_rows(self):
        rows = followup.read_rows(self.log)
        extra = next(r for r in rows if r["kind"] == "page")
        for row, reason in ((dict(extra, arm="mix-down"), "cases differs"), (extra, "repeated")):
            body = [*rows[:-1], row]
            done = dict(kind="done", counts=replay.count([r["kind"] for r in body]))
            self.rejects("".join(f"ROW {json.dumps(r)}\n" for r in [*body, done]) + "WORKER EXIT 0\n", reason)


class Merge(unittest.TestCase):
    def setUp(self):
        self.plan = followup.cases_file()
        arms = {}
        for c in self.plan["cases"]:
            if c["role"] == "missing":
                tokens = FIRST["pages"][c["page"]]["tokens"]
                row = arms.setdefault(c["arm"], {}).setdefault(c["page"], {})
                row.update({"text": dict(exact=True, cer=0.0)} if c["kind"] == "text" else dict(positions=tokens, cos_min=1.0, cos_first=1.0, flips=0))
        controls = [dict(kind=c["kind"], arm=c["arm"], page=c["page"], differs=[]) for c in self.plan["cases"] if c["role"] == "control"]
        self.second = dict(first_job=self.plan["first_job"], setup=dict(self.plan["setup"]), contradictions=[], controls=controls, arms=arms)

    def test_complete(self):
        before = copy.deepcopy(FIRST)
        logits, texts = followup.merged(FIRST, self.second, self.plan)
        self.assertEqual((len(logits), len(texts)), (72, 24))
        self.assertEqual(sum(r["job"] == 2 for r in logits.values()), 27)
        self.assertEqual(sum(r["job"] == 2 for r in texts.values()), 5)
        self.assertEqual(FIRST, before)
        self.assertFalse(FIRST["complete"])

    def refuses(self, reason):
        with self.assertRaisesRegex(ValueError, reason):
            followup.merged(FIRST, self.second, self.plan)

    def test_gaps(self):
        del self.second["arms"]["q8_0"]["table.png"]
        self.refuses("still missing.*table.png")

    def test_contradictions(self):
        self.second["controls"][0]["differs"] = ["flips"]
        self.refuses("controls disagree")

    def test_dropped_control(self):
        self.second["controls"].pop()
        self.refuses("control is missing")

    def test_overlap_and_versions(self):
        self.second["arms"]["q8_0"]["de_prose.png"] = dict(positions=220)
        self.refuses("in both jobs")
        self.second["setup"]["torch"] = "2.15.0"
        self.refuses("different versions")
        self.second["first_job"] = dict(self.plan["first_job"], log_sha256="0")
        self.refuses("another first job")

    def test_control_tolerance(self):
        old = FIRST["arms"]["q8_0"]["simple_form.png"]
        new = {k: copy.deepcopy(v) for k, v in old.items() if k != "text"}
        self.assertEqual(followup.compare(old, new), ([], 0))
        self.assertEqual(followup.compare(old, dict(new, cos_min=new["cos_min"] + 1e-6))[0], [])
        self.assertEqual(followup.compare(old, dict(new, cos_min=new["cos_min"] + 3e-6))[0], ["values"])
        self.assertEqual(followup.compare(old, dict(new, flips=2))[0], ["flips"])
        self.assertEqual(followup.compare(old, dict(new, first_flips=[[18, 61492, 64, 0.252]]))[0], ["first_flips"])


class Bundle(unittest.TestCase):
    def test_only_the_page_loop_is_new(self):
        files = {"replay.py": "print('old')\n", "recipes.py": "", "data.json": json.dumps(dict(fox=False, images={}))}
        plan = followup.cases_file()
        with tempfile.TemporaryDirectory() as folder:
            first, out = Path(folder) / "first.py", Path(folder) / "out.py"
            first.write_text(f"for name, text in {files!r}.items():\n    pass\nx = ['replay.py', '--run', 'data.json']\n")
            with self.assertRaisesRegex(ValueError, "not the first job"):
                followup.bundle(out, first)
            plan["first_job"]["bundle_sha256"] = followup.sha(first.read_bytes())
            with mock.patch.object(followup, "cases_file", lambda: plan):
                followup.bundle(out, first)
            got = followup.bundled(out)
            self.assertIn("x = ['followup.py', '--run', 'data.json']", out.read_text())
        self.assertEqual({n: got[n] for n in ("replay.py", "recipes.py")}, {n: files[n] for n in ("replay.py", "recipes.py")})
        self.assertEqual(json.loads(got["data.json"])["followup"], plan)


@unittest.skipIf(base.torch is None, "needs torch, transformers and gguf")
class Toy(unittest.TestCase):
    def test_both_jobs_agree_on_a_toy_model(self):
        """The first job's loop and the case loop inside replay.measure, on one random model."""
        runner = base.Runner()
        with mock.patch.object(replay, "CAP", 6), mock.patch.multiple(
                recipes, PAGE_REQUIRED=("q4_k",), PAGE_TEXT=("q4_k",), PAGE_EXTRA=()):
            first = {r["kind"]: r for r in runner.measure(**runner.toy())}
        ref = first["page_reference"]
        cases = [dict(kind="text", arm="q4_k", page="page.png", role="missing", start=0),
                 dict(kind="page", arm="q4_k", page="page.png", role="control")]
        plan = dict(references={"page.png": dict(tokens=ref["tokens"])}, regenerate=["page.png"], cases=cases)
        with mock.patch.object(replay, "CAP", 6), mock.patch.object(
                replay, "page_rows", followup.functools.partial(followup.case_rows, plan)):
            rows = runner.measure(**runner.toy())
        second = {r["kind"]: r for r in rows}
        self.assertNotIn("error", second)
        self.assertEqual(second["page_reference"]["tokens"], ref["tokens"])
        self.assertTrue(second["page_reference"]["regenerated"])
        self.assertEqual(len(second["page_reference"]["pixel_values_sha256"]), 64)
        self.assertEqual(second["page"]["logits"], first["page"]["logits"])
        self.assertEqual(second["text"]["tokens"], first["text"]["tokens"])
        self.assertEqual(second["done"]["counts"]["cases_done"], 1)


@unittest.skipUnless((LANE / "followup.json").exists(), "no follow-up yet")
class Receipt(unittest.TestCase):
    def test_tables_match_the_handoff(self):
        text = (LANE / "HANDOFF.md").read_text(encoding="utf-8")
        second = json.loads((LANE / "followup.json").read_text(encoding="utf-8"))
        self.assertEqual(second["cases_sha256"], followup.sha((LANE / "followup-cases.json").read_bytes()))
        for table in followup.tables(FIRST, second, followup.cases_file()):
            self.assertIn(table, text)


if __name__ == "__main__":
    unittest.main()
