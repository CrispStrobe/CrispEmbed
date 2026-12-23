"""Checks that defaults.json supports the statements in HANDOFF.md. Nothing is run or downloaded."""
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cases  # noqa: E402
import native_run  # noqa: E402

DATA = json.loads((HERE / "defaults.json").read_text(encoding="utf-8"))
FIRST = json.loads((HERE.parent / "native.json").read_text(encoding="utf-8"))
REFS = json.loads((HERE.parent / "followup-cases.json").read_text(encoding="utf-8"))["references"]


def case(group, name, quant, page):
    return next(c for c in DATA["cases"] if (c["group"], c["name"], c["quant"], c["page"]) == (group, name, quant, page))


class Results(unittest.TestCase):
    def test_same_runtime_and_a_matching_repeat(self):
        for name in ("cli_sha256", "cpu", "weights", "weight_files_sha256"):
            self.assertEqual(DATA["setup"][name], FIRST["setup"][name])
        old = next(c for c in FIRST["cases"] if (c["mode"], c["quant"], c["page"]) == ("shipped", "q8_0", cases.RECEIPT))
        new = case("repeat", "shipped", "q8_0", cases.RECEIPT)
        self.assertEqual([new[k] for k in ("tokens_sha256", "text_sha256")], [old[k] for k in ("tokens_sha256", "text_sha256")])

    def test_nine_missing_cases_end_with_eos(self):
        rows = [c for c in DATA["cases"] if c["group"] == "missing"]
        self.assertEqual((len(rows), DATA["missing"]), (9, []))
        self.assertTrue(all(c["eos"] and not c["repetition_stop"] for c in rows))

    def test_shipped_q8_follows_the_original_up_to_the_ban(self):
        rows = [c for c in DATA["cases"] if c["group"] in ("repeat", "missing") and c["quant"] == "q8_0"]
        self.assertEqual(len(rows), 4)
        for c in rows:
            self.assertEqual(c["first_difference"], native_run.ban_step(REFS[c["page"]]["tokens"]), c["page"])

    def test_the_ban_alone_changes_the_receipt(self):
        on, off = case("repeat", "shipped", "q8_0", cases.RECEIPT), case("ban", "shipped-ban0", "q8_0", cases.RECEIPT)
        self.assertEqual({**off["env"], cases.BAN: None}, {**on["env"], cases.BAN: None})
        self.assertEqual([on[k] for k in ("args", "kv_slots", "grid")], [off[k] for k in ("args", "kv_slots", "grid")])
        self.assertIn(["48.04", "36.04"], DATA["ban_receipt"]["first"])
        self.assertEqual((off["first_difference"], off["cer"], off["amounts"]["changed"], on["eos"], off["eos"]), (None, 0, [], True, True))

    def test_unset_equals_shipped_on_the_form(self):
        for quant in native_run.QUANTS:
            c = case("unset", "unset", quant, cases.FORM)
            self.assertEqual((c["env"], c["args"]), ({}, []))
            old = [r["tokens_sha256"] for r in DATA["cases"] + FIRST["cases"] if r["quant"] == quant and r["page"] == cases.FORM and
                   (r.get("mode") or r.get("name")) == "shipped"]
            self.assertEqual(old, [c["tokens_sha256"]])

    def test_scores_depend_on_the_cache_length_only(self):
        same = [c for c in DATA["capacity"] if c["kv_slots"][0] == c["kv_slots"][1]]
        other = [c for c in DATA["capacity"] if c["kv_slots"][0] != c["kv_slots"][1]]
        self.assertEqual((len(same), len(other)), (9, 6))
        self.assertTrue(all(c["identical"] == c["positions"] for c in same))
        self.assertTrue(all((c["identical"], c["first_different"]) == (1, 1) for c in other))
        self.assertEqual([case("capacity", n, "q8_0", cases.TABLE)["first_difference"] for n in ("free", "free-short")], [58, None])

    def test_pixels_do_not_explain_the_q8_form_alone(self):
        pairs = {tuple(p["pair"]): p for p in DATA["pixel_logits"]}
        self.assertEqual(next(p for p in DATA["patches"] if p["source"] == "resized")["max_levels"], 0)
        self.assertEqual(pairs["original/original", "original/native"]["below_097"], [])
        self.assertEqual(pairs["original/original", "q8_0/resized"]["below_097"], [38])
        self.assertEqual(pairs["original/original", "q8_0/native"]["below_097"], [31, 38])
        self.assertEqual(pairs["original/native", "q8_0/native"]["below_097"], [31, 38])


if __name__ == "__main__":
    unittest.main()
