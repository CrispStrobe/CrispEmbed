import hashlib
import importlib.util
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
from gguf import GGUFReader, GGUFWriter


SPEC = importlib.util.spec_from_file_location(
    "salamanca_quant_audit",
    Path(__file__).resolve().parents[1] / "tools" / "salamanca_quant_audit.py",
)
audit_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit_module)


class SalamancaQuantAuditTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.folder = Path(scratch.name)

    def write_model(self, name, matrix, bias=1):
        path = self.folder / name
        writer = GGUFWriter(path, "salamanca-test")
        writer.add_tensor("block.0.proj.weight", matrix)
        writer.add_tensor("classifier.bias", np.array([bias], dtype=np.float32))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        return path

    def test_receipt_records_actual_types_and_raw_retained_bytes(self):
        weights = np.arange(32, dtype=np.float32).reshape(2, 16)
        source = self.write_model("source.gguf", weights)
        candidate = self.write_model("candidate.gguf", weights.astype(np.float16))
        result = audit_module.audit(
            source,
            candidate,
            required_types=[("block.*", "F16")],
            keep_exact=["classifier.*"],
        )
        self.assertEqual([], result["failures"])
        self.assertEqual({"F32->F16": 1, "F32->F32": 1}, result["transitions"])
        bias = next(t for t in result["tensors"] if t["name"] == "classifier.bias")
        self.assertEqual(bias["source"], bias["candidate"])
        reader = GGUFReader(candidate)
        self.assertEqual(
            hashlib.sha256(reader.tensors[1].data.tobytes()).hexdigest(),
            bias["candidate"]["sha256"],
        )

    def test_reports_ineligible_precision_wrong_shape_and_mutated_retained_payload(
        self,
    ):
        source = self.write_model("source.gguf", np.zeros((2, 16), dtype=np.float32))
        candidate = self.write_model(
            "candidate.gguf", np.zeros((2, 32), dtype=np.float32), bias=2
        )
        result = audit_module.audit(
            source,
            candidate,
            required_types=[("block.*", "Q4_K"), ("unknown.*", "F16")],
            keep_exact=["classifier.*", "bad-keep.*"],
        )
        self.assertEqual(
            {
                "wrong-type",
                "changed-shape",
                "changed-protected-tensor",
                "unmatched-precision-rule",
                "unmatched-payload-rule",
            },
            {failure["reason"] for failure in result["failures"]},
        )

    @unittest.skipUnless(
        shutil.which("crispembed-quantize"), "requires the C quantizer"
    )
    def test_records_real_q4_k_row_fallback_and_protected_head(self):
        source = self.folder / "before.gguf"
        candidate = self.folder / "after.gguf"
        writer = GGUFWriter(source, "salamanca-test")
        for name, width in (
            ("block.0.proj.weight", 256),
            ("block.1.proj.weight", 96),
            ("classifier.weight", 256),
        ):
            writer.add_tensor(
                name, np.arange(width * 2, dtype=np.float32).reshape(2, width)
            )
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

        subprocess.run(
            [
                "crispembed-quantize",
                str(source),
                str(candidate),
                "q4_k",
                "--tensor-type",
                "classifier.weight=f32",
                "--threads",
                "2",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        report = audit_module.audit(
            source,
            candidate,
            required_types=[
                ("block.0.proj.weight", "Q4_K"),
                ("block.1.proj.weight", "Q4_0"),
                ("classifier.weight", "F32"),
            ],
            keep_exact=["classifier.weight"],
        )
        self.assertEqual([], report["failures"])
        self.assertEqual(
            {"F32->F32": 1, "F32->Q4_0": 1, "F32->Q4_K": 1}, report["transitions"]
        )


if __name__ == "__main__":
    unittest.main()
