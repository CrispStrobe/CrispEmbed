"""Check retained FireRed CLI evidence and verify a follow-up smoke output directory."""

import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

LANE = Path(__file__).parent / "results/ocr-portfolio/firered/20261222"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_smoke(folder):
    """Reject partial CLI output even if the kernel exited successfully."""
    report = load(folder / "report.json")
    probe = load(folder / "eos.json")
    log = (folder / "regression.log").read_text(encoding="utf-8", errors="replace")
    if not report.get("finished") or any(report["steps"][s]["rc"] != 0 for s in
                                         ("build", "tokenizer", "regression", "eos-probe")):
        raise ValueError("incomplete or failed smoke stages")
    if probe["rc"] != 0 or probe["text"].strip() != "A" or probe["ids"] != [32, 151643]:
        raise ValueError("secondary stop was not honored")
    names = re.findall(r"^(test_\w+) .*? \.\.\. ok$", log, re.M)
    # Verbose unittest prints the docstring on a second line for some tests.
    if not re.search(r"^Ran 22 tests in .*?s\s+OK\s*\Z", log, re.M):
        raise ValueError("missing, skipped or failed tests")
    if "test_secondary_stop_is_firered_only" not in names:
        raise ValueError("missing sibling control")


class Evidence(unittest.TestCase):
    def test_smoke_rejects_skipped_sibling_and_trailing_tokens(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            stages = {s: {"rc": 0} for s in ("build", "tokenizer", "regression", "eos-probe")}
            (path / "report.json").write_text(json.dumps({"finished": True, "steps": stages}))
            probe = {"rc": 0, "text": "A", "ids": [32, 151643]}
            (path / "eos.json").write_text(json.dumps(probe))
            log = "test_secondary_stop_is_firered_only (case) ... ok\nRan 22 tests in 10.1s\n\nOK\n"
            (path / "regression.log").write_text(log)
            check_smoke(path)
            for invalid in (log.replace("OK", "OK (skipped=1)"), log.split("\n", 1)[1]):
                (path / "regression.log").write_text(invalid)
                with self.assertRaises(ValueError):
                    check_smoke(path)
            (path / "regression.log").write_text(log)
            (path / "eos.json").write_text(json.dumps(dict(probe, ids=[32, 151643, 33])))
            with self.assertRaises(ValueError):
                check_smoke(path)

    def test_retained_secondary_stop_run(self):
        check_smoke(LANE / "smoke")

    def test_paired_cli_results(self):
        r = load(LANE / "hosted-ngram.json")
        self.assertEqual(r["state"], "complete")
        self.assertEqual(r["regression"], {"tests": 21, "skipped": 0, "ok": True})
        rows = r["cli"]
        self.assertEqual(len(rows), 33)
        self.assertTrue(all(x["rc"] == 0 for x in rows.values()))
        for kind in ("f16", "q8_0", "q4_k"):
            for case in ("sentence", "digits", "latex", "table", "holdout"):
                x = rows[f"{kind}-{case}"]
                ref = r["upstream"]["cases"][case]
                self.assertTrue(x["correct"] and x["eos"] and not x["id_dump"])
                self.assertEqual(x["tokenizer"], [151669, 151387])
                self.assertEqual(x["firered_ban"], 0)
                self.assertEqual(x["ids_exact"], (kind, case) != ("q4_k", "sentence"))
                self.assertEqual(len(x.get("ids", ref["ids"])), x["token_count"])
            self.assertFalse(rows[kind + "-table-ban3"]["correct"])
            self.assertTrue(rows[kind + "-table-ban0"]["correct"])
        self.assertTrue(rows["old-q4_k-table"]["id_dump"])
        self.assertEqual(rows["sibling-q4_k-table"]["ids"], rows["sibling-q4_k-table-ban3"]["ids"])
        self.assertNotEqual(rows["sibling-q4_k-table"]["ids"], rows["sibling-q4_k-table-ban0"]["ids"])

    def test_historical_probe_is_a_negative_control(self):
        self.assertEqual(load(LANE / "hosted-ngram.json")["eos_probe"]["ids"], [32, 151643, 33, 151645])


if __name__ == "__main__":
    if sys.argv[1:2] == ["--smoke"]:
        check_smoke(Path(sys.argv[2]))
        print("FireRed CLI smoke passed")
    else:
        unittest.main()
