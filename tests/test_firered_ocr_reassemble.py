import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from firered_ocr_reassemble import assemble, precision


class Reassembly(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        parts = []
        for i, data in enumerate((b"GGUF", b"body")):
            name = f"firered-q8_0.gguf.part{i:03d}"
            (self.folder / name).write_bytes(data)
            parts.append([name, len(data), hashlib.sha256(data).hexdigest()])
        self.report = {"precision": {"q8_0": {"private_parts": parts}}}
        self.model = dict(bytes=8, sha256=hashlib.sha256(b"GGUFbody").hexdigest())
        self.old = {"models": {"q8_0": self.model}}
        (self.folder / "q8_0-inventory.json").write_text("{}")
        for key, value in (("verify_report", ["q8_0"]), ("inventory", {})):
            mock = patch.object(precision, key, return_value=value)
            mock.start()
            self.addCleanup(mock.stop)

    def test_roundtrip_and_existing_destination(self):
        dest = assemble(self.folder, "q8_0", self.report, self.old)
        self.assertEqual(dest.read_bytes(), b"GGUFbody")
        with self.assertRaises(FileExistsError):
            assemble(self.folder, "q8_0", self.report, self.old)

    def test_failed_checks_leave_no_candidate(self):
        with self.assertRaisesRegex(ValueError, "ineligible"):
            assemble(self.folder, "q4_k", self.report, self.old)
        with patch.object(precision, "inventory", return_value={"extra": []}):
            with self.assertRaisesRegex(ValueError, "inventory mismatch"):
                assemble(self.folder, "q8_0", self.report, self.old)
        self.model["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "decoded control"):
            assemble(self.folder, "q8_0", self.report, self.old)
        part = self.folder / "firered-q8_0.gguf.part001"
        part.write_bytes(b"oops")
        with self.assertRaisesRegex(ValueError, "corrupt part"):
            assemble(self.folder, "q8_0", self.report, self.old)
        part.unlink()
        with self.assertRaisesRegex(ValueError, "invalid part"):
            assemble(self.folder, "q8_0", self.report, self.old)
        self.assertFalse(list(self.folder.rglob("*.gguf")))
