"""Model-free checks for the forward comparison gate."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from pp_doclayout_v4_forward import compare


class ForwardComparison(unittest.TestCase):
    def setUp(self):
        self.ref = dict(
            pixels=np.ones((5, 3)),
            enc_outputs_class=np.arange(304, dtype=float).reshape(-1, 1),
            decoder_input_0=np.ones((304, 3)),
            decoder_0=np.arange(300).reshape(-1, 1),
            final_relative=np.arange(300 * 300).reshape(300, 300),
            final_successor=-10000 * np.eye(300),
            warp=np.ones((1, 5)),
            regions=np.zeros((1, 15)),
        )
        self.native = {key: value.copy() for key, value in self.ref.items()}

    def test_numeric_failure_even_if_page_matches(self):
        self.native["final_successor"][3, 5] = 4
        report = compare(self.ref, self.native)
        self.assertTrue(report["decoded_match"])
        self.assertFalse(report["match"])
        self.assertEqual(report["first_failure"], "final_successor")

    def test_reorder_same_proposals(self):
        # Near-tied query scores swapped. Both axes must be aligned.
        self.ref["enc_outputs_class"][-2] = 302.99999
        self.native["enc_outputs_class"][-2:] = self.ref["enc_outputs_class"][-2:][::-1]
        for name in ("decoder_0", "final_relative", "final_successor"):
            a = self.native[name]
            a[[0, 1]] = a[[1, 0]]
            if name.startswith("final"):
                a[:, [0, 1]] = a[:, [1, 0]]
        self.assertTrue(compare(self.ref, self.native)["match"])
        self.native["enc_outputs_class"][3] = 4.00001
        self.assertFalse(compare(self.ref, self.native)["same_proposals"])

    def test_decoded_geometry_and_order(self):
        for index in (0, 1, 2, 8, 14):
            self.native["regions"][0, index] = 1
            self.assertFalse(compare(self.ref, self.native)["match"])
            self.native["regions"][0, index] = 0
        self.native["regions"] = np.empty((0, 15))
        self.assertFalse(compare(self.ref, self.native)["match"])

    def test_fail_closed(self):
        self.native["pixels"][1, 0] = np.nan
        with self.assertRaises(ValueError):
            compare(self.ref, self.native)
        del self.native["pixels"]
        with self.assertRaises(ValueError):
            compare(self.ref, self.native)


if __name__ == "__main__":
    unittest.main()
