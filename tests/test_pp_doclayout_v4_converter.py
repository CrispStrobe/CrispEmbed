#!/usr/bin/env python3
"""Model-free source inventory and exact GGUF archive controls."""
import hashlib
import importlib.util
import json
import pathlib
import struct
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("converter", ROOT / "models/convert-pp-doclayout-v4-to-gguf.py")
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)


def header_bytes(info):
    body = json.dumps(info, separators=(",", ":")).encode()
    body += b" " * (-len(body) % 8)
    return struct.pack("<Q", len(body)) + body


def fixture(binary_float=None):
    if binary_float is None:
        binary_float = struct.pack("<6f", 0.125, -2.0, 3.5, 0.0, 1.25, 4.0)
    counters = struct.pack("<q", 137)
    info = {
        "__metadata__": {"format": "pt"},
        "model.encoder.proj.weight": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]},
        "model.stage.norm.num_batches_tracked": {"dtype": "I64", "shape": [], "data_offsets": [24, 32]},
    }
    header = header_bytes(info)
    return header, binary_float + counters, info


class Controls(unittest.TestCase):
    def test_inventory(self):
        inv = json.loads(converter.INVENTORY_FILE.read_bytes())
        self.assertEqual(len(inv["tensors"]), 931)
        self.assertEqual(sum(r[1] == "F32" for r in inv["tensors"]), 889)
        self.assertEqual(sum(r[5] == "batchnorm_counter" for r in inv["tensors"]), 42)
        self.assertEqual(sum(r[3][1] - r[3][0] for r in inv["tensors"]),
                         converter.MODEL_BYTES - converter.HEADER_BYTES)
        self.assertEqual(len({r[0] for r in inv["tensors"]}), 931)
        # Reconstruct header metadata/records and run full shape/dtype/offset validation.
        data = {"__metadata__": inv["header_metadata"]}
        for name, dtype, shape, offsets, _, _ in inv["tensors"]:
            data[name] = dict(dtype=dtype, shape=shape, data_offsets=offsets)
        header = header_bytes(data)
        _, records = converter.tensor_records(header, len(header) + converter.MODEL_BYTES - converter.HEADER_BYTES)
        self.assertEqual(records, inv["tensors"])
        # The source header can be reconstructed byte-for-byte from this ledger.
        self.assertEqual(hashlib.sha256(header).hexdigest(), converter.HEADER_SHA)
        self.assertEqual(converter.verify_inventory(header, converter.MODEL_BYTES, inv), records)
        forged = header.replace(b'"format":"pt"', b'"format":"px"')
        with self.assertRaises(ValueError):
            converter.verify_inventory(forged, converter.MODEL_BYTES, inv)
        inv["tensors"][0][5] = "source_f32"
        with self.assertRaisesRegex(ValueError, "inventory tensor mapping drift"):
            converter.verify_inventory(header, converter.MODEL_BYTES, inv)

    def test_rejects_malformed(self):
        header, payload, info = fixture()
        stat = len(header) + len(payload)
        self.assertEqual(len(converter.tensor_records(header, stat)[1]), 2)
        with self.assertRaises(ValueError):
            converter.tensor_records(header, stat + 1)
        for key, value in (("data_offsets", [1, 25]), ("shape", [3, 3]), ("dtype", "F16"),
                           ("shape", [False, 3]), ("data_offsets", [0, True])):
            with self.subTest(key=key, value=value):
                bad = json.loads(json.dumps(info))
                bad["model.encoder.proj.weight"][key] = value
                corrupted = header_bytes(bad)
                with self.assertRaises(ValueError):
                    converter.tensor_records(corrupted, len(corrupted) + len(payload))
        duplicate = b'{"__metadata__":{"format":"pt"},"__metadata__":{"format":"pt"}}'
        duplicate += b" " * (-len(duplicate) % 8)
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            converter.tensor_records(struct.pack("<Q", len(duplicate)) + duplicate, len(duplicate) + 8)

    def _provenance(self, header, payload):
        return dict(source_repo="synthetic", source_revision="synthetic", source_license="synthetic",
                    model_sha256=hashlib.sha256(header + payload).hexdigest(),
                    header_sha256=hashlib.sha256(header).hexdigest(), config_sha256="synthetic",
                    preprocessor_sha256="synthetic")

    def test_archive_roundtrip(self):
        header, payload, _ = fixture()
        _, records = converter.tensor_records(header, len(header) + len(payload))
        with tempfile.TemporaryDirectory() as temp:
            path = pathlib.Path(temp)
            model = path / "model.safetensors"
            model.write_bytes(header + payload)
            output = path / "archive"
            receipt = converter.write_verified_archive(model, header, records, output,
                                                        self._provenance(header, payload))
            self.assertFalse(receipt["native_inference_supported"])
            self.assertEqual(receipt["tensors"], 2)
            counter = receipt["tensor_ledger"]["model.stage.norm.num_batches_tracked"]
            self.assertEqual(counter["source_shape"], [])
            self.assertEqual(counter["archive_shape"], [1])
            self.assertEqual(counter["gguf_tensor_sha256"], hashlib.sha256(payload[24:]).hexdigest())
            weight = receipt["tensor_ledger"]["model.encoder.proj.weight"]
            self.assertEqual(weight["source_shape"], [2, 3])
            self.assertEqual(weight["gguf_tensor_sha256"], hashlib.sha256(payload[:24]).hexdigest())
            self.assertEqual(json.loads((output / "receipt.json").read_text()), receipt)
            with self.assertRaises(FileExistsError):
                converter.write_verified_archive(model, header, records, output,
                                                 self._provenance(header, payload))

    def test_runtime_keeps_f32_and_reversible_keys(self):
        header, payload, _ = fixture()
        _, records = converter.tensor_records(header, len(header) + len(payload))
        with tempfile.TemporaryDirectory() as temp:
            path = pathlib.Path(temp)
            model = path / "model.safetensors"
            model.write_bytes(header + payload)
            receipt = converter.write_verified_archive(model, header, records, path / "runtime",
                                                        self._provenance(header, payload), runtime=True)
            self.assertTrue(receipt["native_inference_supported"])
            self.assertEqual(receipt["archive_arch"], "pp_doclayout_v4")
            self.assertEqual(receipt["tensors"], 1)
            weight = receipt["tensor_ledger"]["model.encoder.proj.weight"]
            self.assertEqual(weight["runtime_key"], "v4.0")
            self.assertEqual(weight["gguf_tensor_sha256"], hashlib.sha256(payload[:24]).hexdigest())

    def test_nonfinite_no_output(self):
        header, payload, _ = fixture(struct.pack("<6f", float("nan"), 2, 3, 4, 5, 6))
        _, records = converter.tensor_records(header, len(header) + len(payload))
        with tempfile.TemporaryDirectory() as temp:
            path = pathlib.Path(temp)
            model = path / "model.safetensors"
            model.write_bytes(header + payload)
            output = path / "archive"
            with self.assertRaisesRegex(ValueError, "non-finite checkpoint value"):
                converter.write_verified_archive(model, header, records, output,
                                                 self._provenance(header, payload))
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
