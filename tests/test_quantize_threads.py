#!/usr/bin/env python3
"""Verify byte-for-byte identical output of crispembed-quantize under multi-threading.

Checks `--threads N`, `-j auto`, and `CRISPEMBED_QUANTIZE_THREADS` against the
single-threaded default across Q4_K, Q8_0, Q6_K, and IQ4_NL (including F16/F32
sources and importance-matrix quantization).
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models"))
import gguf  # noqa: E402


def find_quantize_binary() -> Path:
    candidates = [
        ROOT / "build" / "crispembed-quantize",
        ROOT / "build" / "Release" / "crispembed-quantize.exe",
        ROOT / "build" / "crispembed-quantize.exe",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("crispembed-quantize binary not found under build/")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_synthetic_gguf(path: Path) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(20261225)
    writer = gguf.GGUFWriter(str(path), "bert")
    writer.add_string("general.name", "quantize-threads-synthetic")
    tensors = {
        # Large F16 2D matrix (512 x 512 = 262,144 elements > parallel threshold)
        "l.blk.0.ffn_gate.weight": (rng.standard_normal((512, 512)) * 0.05).astype(np.float16),
        # Large F32 2D matrix with non-power-of-two row count (333 x 512 = 170,496)
        "l.blk.0.ffn_up.weight": (rng.standard_normal((333, 512)) * 0.05).astype(np.float32),
        # 2D matrix with ne0=384 (multiple of 32, not 256 -> K-quant fallback path)
        "l.blk.0.attn_q.weight": (rng.standard_normal((257, 384)) * 0.05).astype(np.float16),
        # 1D norm tensor (must be copied verbatim)
        "l.blk.0.attn_norm.weight": rng.uniform(0.5, 1.5, size=(512,)).astype(np.float32),
    }
    for name, arr in tensors.items():
        writer.add_tensor(name, arr)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return tensors


def write_synthetic_imatrix(path: Path) -> None:
    rng = np.random.default_rng(7)
    writer = gguf.GGUFWriter(str(path), "imatrix")
    entries = [
        ("l.blk.0.ffn_gate.weight", rng.uniform(0.1, 10.0, size=(512,)).astype(np.float32)),
        ("l.blk.0.ffn_up.weight", rng.uniform(0.1, 10.0, size=(512,)).astype(np.float32)),
    ]
    for name, vals in entries:
        writer.add_uint64(f"count.{name}", 4)
        writer.add_tensor(name, vals)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


class TestQuantizeThreads(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bin = find_quantize_binary()
        cls.tmpdir = tempfile.TemporaryDirectory(prefix="crispembed_qthreads_")
        cls.work = Path(cls.tmpdir.name)
        cls.src_gguf = cls.work / "src.gguf"
        cls.imatrix = cls.work / "imatrix.dat"
        write_synthetic_gguf(cls.src_gguf)
        write_synthetic_imatrix(cls.imatrix)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmpdir.cleanup()

    def _run(self, out: Path, qtype: str, extra: list[str] | None = None, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env.pop("CRISPEMBED_QUANTIZE_THREADS", None)
        if env_extra:
            env.update(env_extra)
        cmd = [str(self.bin), str(self.src_gguf), str(out), qtype] + (extra or [])
        return subprocess.run(cmd, env=env, capture_output=True, text=True)

    def test_byte_identical_across_quant_types(self) -> None:
        for qtype in ("q4_k", "q8_0", "q6_k", "iq4_nl"):
            out1 = self.work / f"{qtype}_t1.gguf"
            out4 = self.work / f"{qtype}_t4.gguf"
            out_env = self.work / f"{qtype}_env4.gguf"
            out_auto = self.work / f"{qtype}_auto.gguf"

            r1 = self._run(out1, qtype, ["--threads", "1"])
            self.assertEqual(r1.returncode, 0, f"{qtype} t1 failed: {r1.stderr}")
            r4 = self._run(out4, qtype, ["--threads", "4"])
            self.assertEqual(r4.returncode, 0, f"{qtype} t4 failed: {r4.stderr}")
            re = self._run(out_env, qtype, env_extra={"CRISPEMBED_QUANTIZE_THREADS": "4"})
            self.assertEqual(re.returncode, 0, f"{qtype} env4 failed: {re.stderr}")
            ra = self._run(out_auto, qtype, ["-j", "auto"])
            self.assertEqual(ra.returncode, 0, f"{qtype} auto failed: {ra.stderr}")

            h1 = sha256_file(out1)
            self.assertEqual(h1, sha256_file(out4), f"{qtype}: --threads 4 drifted from --threads 1")
            self.assertEqual(h1, sha256_file(out_env), f"{qtype}: CRISPEMBED_QUANTIZE_THREADS=4 drifted")
            self.assertEqual(h1, sha256_file(out_auto), f"{qtype}: -j auto drifted")

    def test_byte_identical_with_imatrix(self) -> None:
        out1 = self.work / "q4k_im_t1.gguf"
        out4 = self.work / "q4k_im_t4.gguf"
        r1 = self._run(out1, "q4_k", ["--imatrix", str(self.imatrix), "--threads", "1"])
        self.assertEqual(r1.returncode, 0, r1.stderr)
        r4 = self._run(out4, "q4_k", ["--imatrix", str(self.imatrix), "--threads", "4"])
        self.assertEqual(r4.returncode, 0, r4.stderr)
        self.assertEqual(sha256_file(out1), sha256_file(out4))

    def test_off_spelling_and_invalid_values(self) -> None:
        out_off = self.work / "q8_off.gguf"
        r_off = self._run(out_off, "q8_0", env_extra={"CRISPEMBED_QUANTIZE_THREADS": "off"})
        self.assertEqual(r_off.returncode, 0, r_off.stderr)

        out_bad = self.work / "q8_bad.gguf"
        r_bad_cli = self._run(out_bad, "q8_0", ["--threads", "-2"])
        self.assertNotEqual(r_bad_cli.returncode, 0)
        r_bad_env = self._run(out_bad, "q8_0", env_extra={"CRISPEMBED_QUANTIZE_THREADS": "bogus"})
        self.assertNotEqual(r_bad_env.returncode, 0)


if __name__ == "__main__":
    unittest.main()
