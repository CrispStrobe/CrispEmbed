#!/usr/bin/env python3
"""models/legacy-bin-to-safetensors.py: reads old checkpoints, runs nothing.

    python tests/test_legacy_bin_to_safetensors.py

The reading half needs torch and is skipped without it.
"""

import importlib.util
import os
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parent.parent / "models" / "legacy-bin-to-safetensors.py"
_spec = importlib.util.spec_from_file_location("legacy_bin", SCRIPT)
legacy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(legacy)

try:
    import torch
except ImportError:
    torch = None


class _Harmful:
    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return os.mkdir, (self.path,)


class LegacyBin(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)

    def test_code_in_the_pickle_is_refused(self):
        trace = self.dir / "ran"
        file = self.dir / "pytorch_model.bin"
        with open(file, "wb") as f:
            for part in (legacy.LEGACY_MAGIC, 1001, {"little_endian": True}, {"w": _Harmful(str(trace))}):
                pickle.dump(part, f, protocol=2)
        with self.assertRaisesRegex(pickle.UnpicklingError, "refused"):
            legacy.read_legacy(file)
        self.assertFalse(trace.exists())

    @unittest.skipIf(torch is None, "needs torch")
    def test_reads_what_torch_saved(self):
        base = torch.arange(24, dtype=torch.float32).reshape(4, 6)
        state = {
            "plain": base,
            "transposed": base.T,
            "part": base[1:3, 2:5],
            "half": torch.tensor([1.5, -2.0], dtype=torch.float16),
            "ids": torch.arange(5),
            "scalar": torch.tensor(3.0),
            "empty": torch.zeros(0, 3),
        }
        file = self.dir / "pytorch_model.bin"
        torch.save(state, file, _use_new_zipfile_serialization=False)
        got = legacy.read_legacy(file)
        self.assertEqual(got.keys(), state.keys())
        for name, want in state.items():
            np.testing.assert_array_equal(got[name], want.numpy(), err_msg=name)
            self.assertEqual(got[name].dtype, want.numpy().dtype)

    @unittest.skipIf(torch is None, "needs torch")
    def test_a_file_cut_short_is_refused(self):
        file = self.dir / "pytorch_model.bin"
        torch.save({"w": torch.zeros(100)}, file, _use_new_zipfile_serialization=False)
        file.write_bytes(file.read_bytes()[:-40])
        with self.assertRaisesRegex(ValueError, "cut short"):
            legacy.read_legacy(file)


if __name__ == "__main__":
    unittest.main()
