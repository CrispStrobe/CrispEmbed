"""Exercise the inventory gate without network requests or weights."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import inventory


class InventoryCheck(unittest.TestCase):
    def run_check(self, sha, pinned=True, alias="granite-vision"):
        url = "https://huggingface.co/cstr/test/resolve/rev/"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = root / "model_mgr.cpp"
            registry.write_text('{ "' + alias + '", "test.gguf", "' + url + '"\n "test.gguf", "model" }')
            (root / "model_hashes.h").write_text(
                '{ "' + url + 'test.gguf",\n "' + 'a' * 64 + '" }' if pinned else "")
            output = io.StringIO()
            metadata = dict(sha="rev", siblings=[dict(rfilename="test.gguf", lfs=dict(sha256=sha))])
            with patch.object(inventory, "REGISTRY", registry), patch("sys.argv", ["inventory.py", "--check"]), \
                    patch.object(inventory, "fetch", return_value=metadata), contextlib.redirect_stdout(output):
                inventory.main()
            return json.loads(output.getvalue())["registry"][alias]["pin_status"]

    def test_multiline_entry(self):
        self.assertEqual(self.run_check("a" * 64), "match")

    def test_unverified_weights(self):
        for sha, pinned in (("b" * 64, True), (None, True), ("a" * 64, False)):
            with self.subTest(sha=sha, pinned=pinned), self.assertRaisesRegex(SystemExit, "granite-vision"):
                self.run_check(sha, pinned)

    def test_empty_inventory(self):
        with self.assertRaisesRegex(SystemExit, "No Hub weights"):
            self.run_check("a" * 64, alias="other")


if __name__ == "__main__":
    unittest.main()
