import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from georges_passages import challenge, evaluate, sample
from latin_wsd import target


class PassageTests(unittest.TestCase):
    rows = [dict(lemma="creo", pos="VERB", id="x.tl1.2", group="known")]

    def test_sample_removes_notes_rejects_repeated_targets_and_preserves_bytes(self):
        with TemporaryDirectory() as folder:
            forms = Path(folder) / "forms"
            forms.write_text('["creo","VERB","creavit"]\n')
            archive = Path(folder) / "verses.zip"
            with ZipFile(archive, "w") as z:
                z.writestr(
                    "01-GENlatVUC.usfm",
                    r"""\id GEN
\c 1
\v 1 Primum cælum et terram creavit Deus.\f + \ft creavit\f*
\v 2 Primum creavit Deus et postea creavit Deus.
\v 3 Primum cælum et terram creavit Deus.
""",
                )
            ref, text, token = next(sample(archive, forms, self.rows, set(), 1))
            self.assertEqual(ref, "GEN.1.1")
            self.assertEqual(target(text, token)[1], "creavit")
            self.assertNotIn("ft", text)
            with self.assertRaises(ValueError):
                list(
                    sample(
                        archive,
                        forms,
                        self.rows,
                        {"primumcaelumetterramcreauitdeus"},
                        1,
                    )
                )

    def test_separate_candidate_errors_and_validate_before_prediction(self):
        token = dict(lemma="creo", pos="VERB", text="creavit")
        data = [("a", "Deus creavit", token), ("b", "Quis creavit", token)]
        labels = [
            "a\tcreavit\tcreo\tfbe1fd263d0522aa122a0ff2b6740faef85c23416461a5207bc5f9582c81e9d2\t1.2",
            "b\tcreavit\tcreo\t7e9935fa2b583a975c111a5ab404a940329099bcec5f3c1460feddad8d8a3f24\tmismatch",
        ]

        def predict(_):
            return dict(results=[{"id": "x.tl1.2"}])

        result = evaluate(self.rows, data, labels, predict)
        self.assertEqual(
            result["counts"], {"scored": {"correct": 1}, "mismatch": {"suggested": 1}}
        )
        for bad in [
            "b\tcreavit\tcreo\t7e9935fa2b583a975c111a5ab404a940329099bcec5f3c1460feddad8d8a3f24\t1.3",
            "c\tcreavit\tcreo\t7e9935fa2b583a975c111a5ab404a940329099bcec5f3c1460feddad8d8a3f24\tmissing",
        ]:
            with self.assertRaises(ValueError):
                evaluate(self.rows, data, [labels[0], bad], lambda _: self.fail())

    def test_exact_target_offsets_and_repeated_context(self):
        labels = ["ref\tlege\tlego\tdigest\tmismatch"]
        source = [("ref", "Cælum legere, lege.")]
        _, text, t = challenge([source], labels, set())[0]
        self.assertEqual(target(text, t)[1], "lege")
        for sources in [[source, source], [[("ref", "lege lege")]], []]:
            with self.assertRaises(ValueError):
                challenge(sources, labels, set())
        with self.assertRaises(ValueError):
            challenge([source], labels, {"caelumlegerelege"})

    def test_alternative_senses_do_not_change_single_label_scores(self):
        import hashlib

        token = dict(text="creavit", lemma="creo", pos="VERB")
        text = "Deus creavit"
        digest = hashlib.sha256(text.encode()).hexdigest()
        rows = self.rows + [dict(self.rows[0], id="x.tl1.3")]

        def predict(_):
            return dict(
                results=[],
                rankings=[
                    dict(
                        ids=["x.tl1.3", "x.tl1.2"],
                        nearest="x.tl1.3",
                        consistent=False,
                        sufficient_gap=False,
                        supported_frame=True,
                    )
                ],
            )

        report = evaluate(
            rows,
            [("a", text, token)],
            [f"a\tcreavit\tcreo\t{digest}\t1.2|1.3"],
            predict,
        )
        self.assertEqual(report["counts"], {"multiple": {"abstained": 1}})
        self.assertEqual(report["details"][0]["expected_rank"], 1)
        self.assertEqual(
            report["details"][0]["failed_checks"], ["sufficient_gap", "consistent"]
        )

    def test_treebank_target_uses_only_an_unambiguous_index_class(self):
        labels = ["ref\tlux\tlux\tdigest\tmissing"]
        source = [("ref", "lux venit")]
        _, _, token = challenge([source], labels, set(), keys={("lux", "NOUN")})[0]
        self.assertEqual(token["pos"], "NOUN")
        with self.assertRaises(ValueError):
            challenge([source], labels, set(), keys={("lux", "NOUN"), ("lux", "VERB")})
