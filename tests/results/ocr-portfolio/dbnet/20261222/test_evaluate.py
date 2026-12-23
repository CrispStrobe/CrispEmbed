"""Run: python3 -m unittest discover -s tests/results/ocr-portfolio/dbnet/20261222 -v"""
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402
import freeze_labels  # noqa: E402,F401  (import must not rewrite labels)
import hosted_summary as hs  # noqa: E402


def page(*boxes, lines=None, ignore=()):
    lines = lines or range(len(boxes))
    return dict(size=[200, 100], ignore=[dict(what="icon", box=b) for b in ignore],
                words=[dict(id=i, line=l, text=f"w{i}", box=list(b), occluded=False)
                       for i, (b, l) in enumerate(zip(boxes, lines))])


A, B, C = (10, 10, 40, 20), (50, 10, 80, 20), (10, 40, 40, 50)


class Matching(unittest.TestCase):
    def test_empty_page_counts_every_word_as_missed(self):
        r, crops = ev.score(page(A, B, C), [])
        self.assertTrue(r["empty_page"])
        self.assertEqual((r["strict"]["recall"], r["coverage"]["recall"]), (0.0, 0.0))
        self.assertEqual(r["coverage"]["states"]["missed"], 3)
        self.assertEqual(r["order"]["emitted"]["correct_of_all"], 0.0)
        self.assertIsNone(r["coverage"]["box_precision"])
        self.assertEqual(crops, [])

    def test_exact_boxes(self):
        r, crops = ev.score(page(A, B, C), [A, B, C])
        self.assertEqual((r["strict"]["recall"], r["strict"]["precision"], r["coverage"]["recall"]), (1.0, 1.0, 1.0))
        self.assertEqual(r["order"]["emitted"], dict(pairs=3, inversions=0, all_pairs=3, correct_of_all=1.0))
        self.assertEqual([c["words"] for c in crops], [[0], [1], [2]])

    def test_duplicate_lowers_precision_not_recall(self):
        r, crops = ev.score(page(A), [(8, 8, 42, 22), A])
        self.assertEqual((r["coverage"]["recall"], r["coverage"]["box_precision"]), (1.0, 0.5))
        self.assertEqual(r["strict"], dict(matches=1, recall=1.0, precision=0.5))
        self.assertEqual(r["box_kinds"]["duplicate"], 1)
        self.assertEqual([c["box"] for c in crops], [1])  # tighter box wins

    def test_merge_split_clip(self):
        r, _ = ev.score(page(A, B, lines=(0, 0)), [(8, 8, 82, 22)])
        self.assertEqual(r["coverage"]["states"]["merged"], 2)
        self.assertEqual(r["strict"]["matches"], 0)
        r, _ = ev.score(page(A, C), [(8, 8, 42, 52)])
        self.assertEqual(r["coverage"]["states"]["cross_line"], 2)
        r, _ = ev.score(page(A), [(10, 10, 24, 20), (25, 10, 40, 20)])
        self.assertEqual((r["coverage"]["states"]["split"], r["box_kinds"]["fragment"]), (1, 2))
        r, _ = ev.score(page(A), [(10, 10, 28, 20)])
        self.assertEqual((r["coverage"]["states"]["clipped"], r["coverage"]["found"]), (1, 0))

    def test_ignore_region_and_false_positive(self):
        r, _ = ev.score(page(A, ignore=[(100, 10, 120, 30)]), [A, (100, 10, 120, 30), (150, 60, 170, 80)])
        self.assertEqual((r["box_kinds"]["ignored"], r["box_kinds"]["false_positive"]), (1, 1))
        self.assertEqual(r["coverage"]["box_precision"], 0.5)

    def test_rejected_boxes(self):
        r, _ = ev.score(page(A, B, C), [A], [dict(box=(*B, 0.4), reason="box_score")])
        self.assertEqual({w["id"]: w["rejected_as"] for w in r["not_found"]}, {1: ["box_score"], 2: ["no_candidate"]})
        r, _ = ev.score(page(A, B), [A])
        self.assertEqual(r["rejected"], "not_captured")
        self.assertNotIn("rejected_as", r["not_found"][0])


class Order(unittest.TestCase):
    def test_inversions_in_emitted_and_assembled_order(self):
        r, _ = ev.score(page(A, B, C), [C, B, A])
        self.assertEqual(r["order"]["emitted"]["inversions"], 3)
        self.assertEqual(r["order"]["assembled"]["inversions"], 0)

    def test_rows_cannot_follow_columns(self):
        words = page((10, 10, 40, 20), (10, 40, 40, 50), (110, 10, 140, 20), (110, 40, 140, 50))
        r, _ = ev.score(words, [w["box"] for w in words["words"]])
        self.assertEqual(r["order"]["assembled"]["inversions"], 1)

    def test_missed_word_is_not_credited(self):
        r, _ = ev.score(page(A, B, C), [A, B])
        self.assertEqual(r["order"]["emitted"], dict(pairs=1, inversions=0, all_pairs=3, correct_of_all=0.3333))


class Crops(unittest.TestCase):
    def test_padding_truncation_and_clamp(self):
        self.assertEqual(ev.crop_rect((10.9, 10.2, 40.5, 20.9), (200, 100)), [8, 8, 41, 22])
        self.assertEqual(ev.crop_rect((0, 1, 199, 99), (200, 100)), [0, 0, 200, 100])


class Committed(unittest.TestCase):
    def setUp(self):
        self.labels = json.loads((ev.HERE / "labels.json").read_text())
        self.detections = json.loads((ev.HERE / "detections.json").read_text())

    def test_outputs_reproduce(self):
        for name, value in zip(("report.json", "crops.json"), ev.run(self.labels, self.detections)):
            self.assertEqual((ev.HERE / name).read_text(), ev.dump(value), name)

    def test_labels_are_inside_and_disjoint(self):
        for p in self.labels["pages"].values():
            boxes = [w["box"] for w in p["words"]]
            for i, b in enumerate(boxes):
                self.assertTrue(0 <= b[0] < b[2] <= p["size"][0] and 0 <= b[1] < b[3] <= p["size"][1])
                self.assertFalse([c for c in boxes[:i] if ev.overlap(b, c)])
            self.assertEqual([w["id"] for w in p["words"]], list(range(len(boxes))))

    def test_gold_as_prediction_is_perfect(self):
        for p in self.labels["pages"].values():
            r, _ = ev.score(p, [w["box"] for w in p["words"]])
            self.assertEqual((r["strict"]["recall"], r["coverage"]["states"]["single"]), (1.0, len(p["words"])))
            self.assertEqual(r["order"]["emitted"]["inversions"], 0)



class Hosted(unittest.TestCase):
    def test_files_match_the_hosted_receipt(self):
        digests = hs.load("receipt")["outputs"]
        for name in ("detections.json", "map-parity.json", "recognition.json"):
            self.assertEqual(hashlib.sha256((hs.HOSTED / name).read_bytes()).hexdigest(), digests[name], name)

    def test_report_and_summary_reproduce(self):
        self.assertEqual(hs.reproduced()[1], {"report.json": True, "crops.json": True})
        self.assertEqual((hs.HOSTED / "summary.md").read_text(), hs.summary())

    def test_missed_words_count_as_loss(self):
        r, _ = ev.score(page(A, B, C), [A], [])
        self.assertEqual(hs.page_loss(r, dict(crops=1, characters=2, folded=1)), (4, 1, 5))
        with self.assertRaises(ValueError):
            hs.page_loss(r, dict(crops=1, characters=4, folded=1))


if __name__ == "__main__":
    unittest.main()
