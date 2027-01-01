import hashlib
import importlib.util
from pathlib import Path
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


if __name__ == "__main__":
    unittest.main()
