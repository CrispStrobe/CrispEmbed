"""Checks for the paired trigram run. A stand-in CLI replaces the model; nothing is downloaded.

    PYTHONNOUSERSITE=1 python -m unittest discover -s tests/results/ocr-portfolio/qwen3vl/20261222/trigram
"""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kernel  # noqa: E402
import native  # noqa: E402
import native_run  # noqa: E402
import pages  # noqa: E402
import pairs  # noqa: E402

LABEL = "Cup 1.99 a b\nCup 1.99 a b\nTotal 3.98"
# Words 1 2 3 repeat, so the ban first forbids token 5. simple_form has no repeat, table loops without the ban.
CLI = '''#!%s -S
import os, sys
page = os.path.basename(sys.argv[sys.argv.index("--ocr") + 1])
ban = os.environ.get("CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM", "3") != "0"
ids, text = [1, 2, 3, 1, 2, 3, 9, 151645], "Cup 1.99 a b\\nCup 1.99 a b\\nTotal 3.98"
if ban:
    ids[5], text = 4, "Cup 1.99 a b\\nCup 1.89 a b\\nTotal 3.98"
if page.startswith("simple_form"):
    ids, text = [1, 2, 3, 151645], "form"
if page.startswith("table") and not ban:
    ids = [1, 2, 3] * 67
    print("qwen2vl_ocr: stopped after 201 tokens: the last 200 repeat a 3-token cycle (CRISPEMBED_VLM_REPEAT_STOP=0 disables)", file=sys.stderr)
print("qwen2vl_ocr: 10x20 \\u2192 32x64, 8 patches (4x2)", file=sys.stderr)
print("  backend KV cache: 28 layers, max_seq=2100, 1.0 MB (f16 on CPU)", file=sys.stderr)
for i, t in enumerate(ids):
    print("  gen[%%d]: token=%%d score=1.00 (cached)" %% (i, t), file=sys.stderr)
print(text)
'''


def fake_run(folder, seconds=1e6, lost=()):
    folder = Path(folder)
    (folder / "out").mkdir()
    cli = folder / "cli"
    cli.write_text(CLI % sys.executable)
    cli.chmod(0o755)

    def image(item, _):
        if item["page"] in lost:
            raise FileNotFoundError(item["page"])
        path = folder / (item["page"] if "." in item["page"] else item["page"] + ".png")
        path.write_bytes(b"x")
        return path

    with mock.patch.multiple(pairs, weights=lambda: "q8_0.gguf", image=image, label=lambda *_: LABEL), \
            contextlib.redirect_stdout(io.StringIO()):
        pairs.run(cli, folder, folder, folder / "out", seconds, "python")
    return native_run.read(folder / "out/trigram.jsonl")


@unittest.skipUnless(sys.platform.startswith("linux"), "worker simulation requires /proc and wait4")
class Pairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.rows = fake_run(cls.tmp.name)
        # The stand-in pages have no real bytes or labels, so the pins are replaced for the check only.
        plan = pairs.protocol()
        for p in plan["pages"]:
            p.update(image_sha256=pages.sha(b"x"), label_sha256=pages.sha(LABEL.encode()))
        patch = mock.patch.multiple(pairs, protocol=lambda: copy.deepcopy(plan), earlier=dict)
        patch.start()
        cls.addClassCleanup(patch.stop)

    def reduced(self, rows):
        with tempfile.TemporaryDirectory() as tmp:
            log, receipt = Path(tmp) / "trigram.jsonl", Path(tmp) / "receipt.json"
            log.write_text("".join(json.dumps(r) + "\n" for r in rows))
            receipt.write_text(json.dumps(dict(outputs={"trigram.jsonl": pages.sha(log.read_bytes())})))
            return pairs.reduce(log, receipt)

    def test_arms_differ_in_the_ban_only(self):
        for g in pairs.plan():
            arms = [pairs.arm(ban) for _, ban in g["arms"]]
            for env, args in arms:
                self.assertEqual(({k: v for k, v in env.items() if k != pairs.BAN}, args), (native_run.profile("shipped")[0], []))
        self.assertEqual({pairs.arm(b)[0].get(pairs.BAN) for g in pairs.plan() if g["group"] == "pair" for _, b in g["arms"]}, {None, "0"})
        order = [g["arms"][0][0] for g in pairs.plan() if g["group"] == "pair"]
        self.assertEqual((order.count("ban3"), order.count("ban0")), (8, 8))

    def test_run_is_complete_and_reduced(self):
        self.assertEqual(pairs.check(self.rows), ([], [], []))
        data = self.reduced(self.rows)
        by = {p["page"]: p for p in data["pairs"]}
        self.assertEqual((len(by), len(data["repeats"])), (16, 3))
        self.assertTrue(all(not p["faults"] for p in by.values()))
        self.assertTrue(all(r["same_as_first"] for r in data["repeats"]))
        p = by[pairs.RECEIPT]
        self.assertEqual((p["ban_step"], p["first_difference"], p["ban0"]["cer"]), (5, 5, 0))
        self.assertEqual([p[a]["amounts"]["correct"] for a in ("ban3", "ban0")], [2, 3])
        self.assertEqual([p[a]["repeats"] for a in ("ban3", "ban0")], [dict(extra=0, lost=2), dict(extra=0, lost=0)])
        self.assertTrue(by[pairs.FORM]["identical"])
        self.assertEqual((by["table.png"]["ban0"]["stop"], by["table.png"]["ban0"]["cycle"]), ("guard", [200, 3]))
        self.assertEqual((data["decision"]["recommend"], data["decision"]["failed"]), ("keep 3", ["ends: table.png"]))
        self.assertEqual(json.loads(pairs.write(data)), json.loads(json.dumps(data)))
        self.assertIn("table.png", pairs.tables(json.loads(pairs.write(data)))[0])

    def test_a_pair_with_another_cause_is_not_valid(self):
        case = lambda rows, name: next(r for r in rows if r.get("case") == name)
        for change in (dict(kv_slots=2101), dict(grid=[1, 2, 4]), dict(tokens=[1, 7, 3, 1, 2, 4, 9, 151645])):
            rows = copy.deepcopy(self.rows)
            case(rows, "pair-table-ban3").update(change)
            faults = {p["page"]: p["faults"] for p in self.reduced(rows)["pairs"]}
            self.assertTrue(faults.pop("table.png"))
            self.assertFalse(any(faults.values()))

    def test_check_rejects_faults(self):
        def bad(change):
            rows = copy.deepcopy(self.rows)
            change(rows, {r["case"]: r for r in rows if r["kind"] == "case"})
            return pairs.check(rows)

        name = "pair-commons_example_receipt-ban3"
        self.assertTrue(bad(lambda rows, by: by[name]["env"].update({pairs.BAN: "0"}))[0])
        self.assertTrue(bad(lambda rows, by: by[name]["args"].append("--x"))[0])
        self.assertTrue(bad(lambda rows, by: rows.pop())[0])
        self.assertTrue(bad(lambda rows, by: next(r for r in rows if r["kind"] == "page").update(text="other"))[0])
        self.assertTrue(bad(lambda rows, by: next(r for r in rows if r["kind"] == "setup").update(weight_sha256="0"))[0])
        self.assertIn("again-commons_example_receipt-ban3: tokens or text differ from the first run of this job",
                      bad(lambda rows, by: by["again-commons_example_receipt-ban3"].update(text="other"))[2])

    def test_lost_page_and_short_budget_are_missing_not_scored(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = fake_run(tmp, seconds=400, lost=("fr-table-tableau-france-2",))
        bad, missing, _ = pairs.check(rows)
        self.assertEqual(bad, [])
        self.assertIn("no result: pair-fr-table-tableau-france-2-ban0", missing)
        reasons = {r["page"]: r["reason"] for r in rows if r["kind"] == "skipped"}
        self.assertEqual((reasons["fr-table-tableau-france-2"], reasons["fr-old-tachard-siam-102"]), ("no image", "time"))

    def test_stop_kinds(self):
        row = dict(exit=0, timeout=False, allowed=900, tokens=[1, native_run.IM_END], repetition_stop=False)
        kinds = [{}, dict(tokens=[1], repetition_stop=True), dict(tokens=[1] * 2048), dict(tokens=[1]), dict(exit=1),
                 dict(exit=-9, timeout=True), dict(exit=-9, timeout=True, allowed=300)]
        self.assertEqual([pairs.stop(dict(row, **k)) for k in kinds], ["eos", "guard", "cap", "error", "error", "timeout", "budget"])


class Metrics(unittest.TestCase):
    def test_retained_decision(self):
        data = json.loads((HERE / "trigram.json").read_text(encoding="utf-8"))
        self.assertEqual(pages.sha((HERE / "protocol.json").read_bytes()), data["setup"]["protocol_sha256"])
        self.assertFalse(data["complete"])
        self.assertEqual(len(data["pairs"]), 15)
        self.assertEqual([r["page"] for r in data["skipped"]], ["fr-old-tachard-siam-102"])
        self.assertEqual(pairs.decide(data["pairs"]), data["decision"])
        self.assertEqual(data["decision"]["recommend"], "keep 3")
        self.assertEqual(data["decision"]["valid_holdouts"], 7)
        for pair in data["pairs"]:
            for key in ("grid", "kv_slots"):
                self.assertEqual(pair["ban0"][key], pair["ban3"][key])

    def test_numbers_and_amounts(self):
        text = "GROCERY .60 CUP 1.99*TX 6 @ 6/.89 Rp 67,000 -7.200 Page ........ 39 1.234,50"
        self.assertEqual(dict(pairs.groups(text, True)), {".60": 1, "1.99": 1, ".89": 1, "67,000": 1, "7.200": 1, "1.234,50": 1})
        self.assertEqual(pairs.groups("3 50"), pairs.groups("3.50"))
        self.assertEqual(pairs.recall(pairs.groups("1.99", True), pairs.groups("1.99 1.99", True)), dict(label=2, found=1, correct=1))

    def test_leaders(self):
        self.assertEqual(pages.normalize(pairs.leaders("Preface, . . . . v\nNotes ...... 9")), "Preface, v Notes 9")
        self.assertEqual(pairs.leaders("La Forme. 1 vol. in-8"), "La Forme. 1 vol. in-8")

    def test_decision(self):
        def pair(page, source="cc0", three=0.02, zero=0.0, stop="eos", right=(5, 6)):
            arm = lambda cer, end, n: dict(stop=end, cer_leaders=cer, amounts=None, numbers=dict(correct=n))
            return dict(page=page, source=source, label="full", faults=[], ban3=arm(three, "eos", right[0]), ban0=arm(zero, stop, right[1]))

        good = [pair(str(i)) for i in range(4)]
        self.assertEqual(pairs.decide(good)["recommend"], "ban 0")
        for extra, reason in ((pair("x", stop="guard"), "ends: x"), (pair("x", right=(6, 5)), "amounts: x"), (pair("x", zero=0.03), "cer: x")):
            self.assertEqual(pairs.decide(good + [extra])["failed"], [reason])
        self.assertEqual(pairs.decide(good[:3])["failed"], ["only 3 valid holdouts"])
        same = [pair(str(i), three=0, right=(5, 5)) for i in range(4)]
        self.assertEqual(pairs.decide(same)["failed"], ["no holdout is better"])


class Inputs(unittest.TestCase):
    def test_labels_and_local_images_match_their_pins(self):
        corpus, count = pairs.gold(), 0
        for item in pairs.protocol()["pages"]:
            if item["source"] == "existing":
                self.assertEqual(item["image_sha256"], native_run.plan()["images_sha256"][item["page"]])
                continue
            self.assertTrue(pairs.label(item, "."))
            count += 1
            if item["source"] in ("cc0", "authored"):
                self.assertTrue(pairs.image(item, ".").is_file())
            else:
                self.assertEqual(item["image_sha256"], corpus[item["page"]]["image"]["sha256"])
                self.assertIn(item["license"], ("CC BY 4.0", "Public domain"))
        self.assertEqual(count, 8)
        self.assertEqual({p["page"] for p in pairs.protocol()["pages"] if p["source"] == "existing"}, set(native_run.names()))

    def test_downloads_are_kept_only_with_the_pinned_bytes(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, HF_HOME=tmp), mock.patch.object(pairs, "weights"), \
                mock.patch.object(pairs.time, "sleep"), mock.patch.dict(sys.modules, {"huggingface_hub": None}), \
                mock.patch.object(pairs.urllib.request, "urlopen", lambda *a, **k: contextlib.closing(io.BytesIO(b"drift"))), \
                contextlib.redirect_stdout(io.StringIO()) as shown:
            pairs.fetch()
            self.assertEqual(list(pairs.holdouts().iterdir()), [])
        self.assertIn("differs from its pin", shown.getvalue())

    def test_upload_script(self):
        text = kernel.swap(Path(native.__file__).read_text())
        compile(text, "native.py", "exec")
        self.assertNotIn("transformers==", text)
        for part in ("trigram/pairs.py", "python = sys.executable", 'finish("fetch", fetch, 1500)', kernel.SLUG):
            self.assertEqual(text.count(part), 1)


if __name__ == "__main__":
    unittest.main()
