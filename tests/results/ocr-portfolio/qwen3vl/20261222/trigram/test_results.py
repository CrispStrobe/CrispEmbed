"""Checks that trigram.json supports the statements in HANDOFF.md. Nothing is run or downloaded."""
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pairs import pages  # noqa: E402
import pairs  # noqa: E402

DATA = json.loads((HERE / "trigram.json").read_text(encoding="utf-8"))
BY = {p["page"]: p for p in DATA["pairs"]}
LEADERS = ("fr-table-tableau-france-2", "en-table-cakchiquels-13")
OTHERS = [p for n, p in BY.items() if n not in LEADERS]


class Results(unittest.TestCase):
    def test_protocol_is_the_one_that_ran(self):
        self.assertEqual(DATA["setup"]["protocol_sha256"], pages.sha((HERE / "protocol.json").read_bytes()))
        first = json.loads((HERE.parent / "native.json").read_text())["setup"]
        self.assertEqual([DATA["setup"][k] for k in ("cli_sha256", "cpu")], [first[k] for k in ("cli_sha256", "cpu")])

    def test_every_pair_isolates_the_ban(self):
        self.assertEqual(len(BY), 15)
        for p in BY.values():
            self.assertEqual((p["faults"], p["ban3"]["kv_slots"], p["ban_step"]), ([], p["ban0"]["kv_slots"], p["first_difference"]))
        self.assertEqual({n for n, p in BY.items() if p["identical"]}, {"en_prose.png", "real_de-degraded-freiligrath-46.jpg"})
        self.assertEqual({m.split("-", 1)[1].rsplit("-", 1)[0] for m in DATA["missing"]}, {"fr-old-tachard-siam-102"})

    def test_receipt_and_earlier_runs_repeat(self):
        self.assertEqual([r["same_as_first"] for r in DATA["repeats"]], [True] * 3)
        earlier = [same for p in BY.values() for same in p["earlier"].values()]
        self.assertEqual((len(earlier), all(earlier)), (7, True))

    def test_leader_pages_fail_without_the_ban(self):
        for name in LEADERS:
            self.assertEqual((BY[name]["ban0"]["stop"], BY[name]["ban0"]["cycle"]), ("guard", [200, 1]))
            self.assertLessEqual(BY[name]["ban0"]["numbers"]["correct"], 2)
        self.assertEqual([BY[n]["ban3"]["stop"] for n in LEADERS], ["eos", "cap"])

    def test_other_pages_are_equal_or_better_without_the_ban(self):
        self.assertTrue(all(p[a]["stop"] == "eos" for p in OTHERS for a in ("ban3", "ban0")))
        self.assertEqual(sum(p["ban0"]["cer_leaders"] < p["ban3"]["cer_leaders"] for p in OTHERS), 11)
        total = lambda a, k: tuple(sum(p[a][k][x] for p in OTHERS if p[a][k]) for x in ("correct", "label"))
        self.assertEqual([total(a, "amounts") for a in ("ban3", "ban0")], [(30, 107), (84, 107)])
        self.assertEqual([total(a, "numbers") for a in ("ban3", "ban0")], [(263, 359), (347, 359)])
        fewer = [p["page"] for p in OTHERS if p["ban0"]["numbers"]["correct"] < p["ban3"]["numbers"]["correct"]]
        self.assertEqual(fewer, [pairs.FORM])

    def test_decision_follows_the_rule(self):
        self.assertEqual(json.loads(json.dumps(pairs.decide(DATA["pairs"]))), DATA["decision"])
        self.assertEqual(DATA["decision"]["recommend"], "keep 3")


if __name__ == "__main__":
    unittest.main()
