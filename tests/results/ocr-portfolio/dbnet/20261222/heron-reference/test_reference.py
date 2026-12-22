"""Offline checks for the T4 receipt. No model or image downloads."""
import copy
import json
import unittest

import compare


def load():
    return json.loads((compare.HERE / "predictions.json").read_text(encoding="utf-8"))


class Heron(unittest.TestCase):
    def test_one_to_one_and_labels(self):
        table = ["table", .9, 0, 0, 100, 100]
        index = ["document_index", *table[1:]]
        half = ["table", .8, 0, 0, 50, 100]
        self.assertEqual(compare.match([table], [index]), [])
        self.assertEqual(compare.match([table, table], [table]), [1.])
        self.assertEqual(compare.match([table], [half]), [.5])
        self.assertEqual(compare.match([table], [half, table]), [1.])
        self.assertEqual(compare.iou([1] * 4, [1] * 4), 0)

    def test_capture(self):
        data = load()
        self.assertEqual(len(data["pages"]), 18)
        result = compare.score(data)
        self.assertEqual(result["missing"], [])
        for key, counts in {
            "captured_vs_original": (465, 541, 1),
            "corrected_vs_original": (465, 541, 376),
            "corrected_vs_native": (465, 538, 380),
            "native_vs_original": (538, 541, 495),
        }.items():
            stats = result["totals"][key]
            self.assertEqual(tuple(stats[k] for k in ("left", "right", "matched")), counts)
        for name in ("fr-table-tableau-france-2", "en-table-cakchiquels-13"):
            for counts in result["pages"][name]["labels"].values():
                self.assertGreater(counts["document_index"], 0)
                self.assertEqual(counts["table"], 0)

    def test_onnx_and_query_selection(self):
        bridge = json.loads((compare.HERE / "bridge.json").read_text(encoding="utf-8"))
        results = compare.score(bridge)
        for before, after in zip(load()["pages"], bridge["pages"], strict=True):
            self.assertEqual({k: after[k] for k in before}, before)
            self.assertEqual(after["input_shape"], [1, 3, 640, 640])
        for pair, counts in {
            "torch_best_vs_native": (435, 538, 435),
            "corrected_vs_torch_best": (465, 435, 367),
            "onnx_vs_rounded": (537, 539, 537),
            "corrected_vs_onnx": (465, 537, 377),
        }.items():
            stats = results["totals"][pair]
            self.assertEqual(tuple(stats[k] for k in ("left", "right", "matched")), counts)

    def test_reject_stale_or_partial(self):
        for key in ("name", "sha256"):
            data = copy.deepcopy(load())
            data["pages"][0][key] = data["pages"][1][key]
            with self.assertRaises(ValueError):
                compare.score(data)
        with self.assertRaises(ValueError):
            compare.decode(b"no output")
