"""Small dependency-free checks for the external Nuqta reference."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import nuqta_ocr_reference as runner
import nuqta_ocr_fetch as downloader

profile = runner.profile


class ReferenceTests(unittest.TestCase):
    def test_sizing(self):
        for size in [(837, 392), (256, 2000), (449, 800), (901, 450)]:
            self.assertEqual(profile.target_size(*size), size)
        self.assertEqual(profile.target_size(450, 900), (1095, 2190))
        self.assertEqual(profile.target_size(2000, 2000), (1549, 1549))
        for bad in [(0, 300), (4, 40000), (8000, 8000)]:
            with self.assertRaises(ValueError):
                profile.target_size(*bad)

    def test_pair_requires_both_digests(self):
        import hashlib
        digest = hashlib.sha256(b"a").hexdigest()
        with tempfile.TemporaryDirectory() as work, patch.object(
            profile, "FILES", (("model", 1, digest), ("vision", 1, digest))
        ):
            root = Path(work)
            (root / "model").write_bytes(b"a")
            for bad in (b"", b"b"):
                (root / "vision").write_bytes(bad)
                with self.assertRaises(ValueError):
                    profile.verified_pair(root)
            (root / "vision").write_bytes(b"a")
            self.assertEqual(profile.verified_pair(root), (root / "model", root / "vision"))

    def test_distinct_pairs(self):
        small, large = (profile.pins(size) for size in ("08b", "4b"))
        self.assertNotEqual(small[1], large[1])
        self.assertEqual([sum(item[1] for item in files) for files in (small[2], large[2])],
                         [764582208, 3572099072])
        with self.assertRaises(ValueError):
            profile.pins("unknown")

    def test_download_never_publishes_invalid_assets(self):
        import hashlib
        import io
        files = (("decoder", 1, hashlib.sha256(b"a").hexdigest()),)
        with tempfile.TemporaryDirectory() as work, patch.object(profile, "LARGE_FILES", files), \
                patch("urllib.request.urlopen") as get:
            root = Path(work)
            for data in (b"", b"b", b"aa"):
                get.return_value = io.BytesIO(data)
                with self.assertRaises(ValueError):
                    downloader.fetch(root, "4b")
                self.assertEqual(list(root.iterdir()), [])
            get.return_value = io.BytesIO(b"a")
            downloader.fetch(root, "4b")
            get.reset_mock()
            downloader.fetch(root, "4b")
            (root / "decoder").write_bytes(b"b")
            with self.assertRaises(ValueError):
                downloader.fetch(root, "4b")
            get.assert_not_called()
            self.assertEqual((root / "decoder").read_bytes(), b"b")

    @patch.object(runner, "request", return_value={"ready": True})
    @patch.object(runner.subprocess, "Popen")
    def test_checkpoint_diagnostic_preserves_default_command(self, popen, request):
        popen.return_value.poll.return_value = None
        args = (Path(__file__), ["decoder", "vision"], {"messages": []})
        runner.complete(*args)
        default = popen.call_args.args[0]
        self.assertNotIn("--ctx-checkpoints", default)
        runner.complete(*args, checkpoints=False)
        self.assertEqual(popen.call_args.args[0][3:], default[3:] + ["--ctx-checkpoints", "0"])

    def test_complete_text_only(self):
        def read(text, reason="stop", **extra):
            message = {"content": text, **extra}
            return runner.transcript({"choices": [{"message": message, "finish_reason": reason}]})

        self.assertEqual(read("<think>\n</think>\nنَصّ\n١٢٣"), "نَصّ\n١٢٣")
        for text in ["", "  ", "<think>abc</think>نص", "\ufffd", "part\x00ial"]:
            with self.assertRaises(ValueError):
                read(text)
        with self.assertRaises(ValueError):
            read("نص", "length")
        with self.assertRaises(ValueError):
            read("نص", reasoning_content="unexpected")


if __name__ == "__main__":
    unittest.main()
