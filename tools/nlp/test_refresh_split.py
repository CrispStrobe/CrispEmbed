import json
from pathlib import Path
import tempfile
import unittest

from refresh_split import choose, project_file
from analyze_split_change import category, reference_groups


class SplitSelectionTests(unittest.TestCase):
    def test_stratify_after_native_predictions(self):
        def part(number, form, head):
            return [number, form, "_", "_", "_", "_", str(head)]

        rows = [part("1-2", "وبعد", "_"), part("1", "و", 2),
                part("1.1", "x", "_"), part("2", "بعد", 3), part("3", "قرأ", 0)]
        ref, single = reference_groups(rows)
        self.assertEqual(ref, (["و", "بعد"], 1))
        self.assertEqual(single, (["قرأ"], 0))
        wrong = (ref[0], 0)
        self.assertEqual(category(ref, ref, ref), "unchanged_exact")
        self.assertEqual(category(ref, wrong, wrong), "unchanged_mismatch")
        self.assertEqual(category(ref, wrong, ref), "gained_exact")
        self.assertEqual(category(ref, ref, wrong), "lost_exact")
        self.assertEqual(category(ref, wrong, (["وبعد"], 0)), "changed_both_mismatch")
        rows[1][6] = "3"
        self.assertIsNone(reference_groups(rows)[0][1])

    def test_isolate_partitions(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d, "all"), Path(d, "fit")
            row = ["edition", ["كلمة"], [["كلمة"]], [0], ["NOUN"], [["NOUN"]]]
            src.write_text("".join(json.dumps([p, *row]) + "\n" for p in ("train", "test", "dev")))
            self.assertEqual(project_file(src, dst), {"train": 1, "dev": 1})
            self.assertEqual([json.loads(line) for line in dst.read_text().splitlines()],
                             [[p, *row[:5]] for p in ("train", "dev")])
            src.write_text('["validation"]\n')
            with self.assertRaises(ValueError):
                project_file(src, dst)

    def test_keep_incumbent_on_tie(self):
        self.assertEqual(choose([dict(correct=x, total=10) for x in (8, 8, 7)]), 0)
        self.assertEqual(choose([dict(correct=x, total=10) for x in (5, 6, 8)]), 2)
        with self.assertRaises(ValueError):
            choose([dict(correct=8, total=x) for x in (10, 11)])
