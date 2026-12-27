"""Small CPU tests for the CUDA training pipeline's alignment logic."""

import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn.utils.rnn import pack_padded_sequence

from distill_pos import read_rows, unpack


class Alignment(unittest.TestCase):
    def test_equal_length_ties(self):
        ordered = torch.tensor([[10, 11], [20, 21], [30, 0]])
        packed = pack_padded_sequence(ordered, [2, 2, 1], batch_first=True)
        result = unpack(packed.data, [2, 2, 1], [1, 0, 2])
        self.assertEqual(result.tolist(), [[20, 21], [10, 11], [30, 0]])
        with self.assertRaises(ValueError):
            unpack(packed.data, [2, 2, 1], [0, 0, 2])

    def test_train_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows"
            rows = [
                ["test", "held", ["held"], [["held"]], [0], ["ADJ"]],
                ["dev", "dev", ["a"], [["a"]], [0], ["DET"]],
                [
                    "train",
                    "work",
                    ["ab"],
                    [["a", "b"]],
                    [1],
                    ["NOUN"],
                    [["DET", "NOUN"]],
                ],
            ]
            path.write_text("\n".join(map(json.dumps, rows)))
            train, dev = read_rows(path, lambda words: (words, [0]))
            self.assertEqual(train, [(["a", "b"], ["DET", "NOUN"])])
            self.assertEqual(dev, [(["a"], ["DET"])])
            with self.assertRaises(ValueError):
                read_rows(path, None)


if __name__ == "__main__":
    unittest.main()
