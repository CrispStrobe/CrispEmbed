"""Exercise the audit join without importing the third-party coverage package."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("portfolio_coverage", Path(__file__).with_name("coverage.py"))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.read = audit.read
        self.shard = self.read("intern4")
        self.pages = next(iter(self.shard.values()))
        self.page = next(iter(self.pages.values()))
        mock = patch.object(audit, "read", side_effect=lambda s: self.shard if s == "intern4" else self.read(s))
        mock.start()
        self.addCleanup(mock.stop)

    def test_partial_panels(self):
        runs = audit.profiles()
        for precision in ("q4_k", "q8_0"):
            row = runs[f"granite-vision-3.3-2b-{precision}.gguf"]
            self.assertEqual(row["scored_pages"], 2)
            self.assertIsNone(row["mean_cer"])

    def test_timeout_and_empty(self):
        for code, length in [(124, 9), (0, 0)]:
            self.page.update(code=code, length=length, cer=0.0)
            row = audit.profiles()["internvl2.5-2b-q4_k.gguf"]
            self.assertIsNone(row["mean_cer"])
            self.assertIsNone(row["cer"][next(iter(self.pages))])

    def test_wrong_prompt(self):
        self.page.update(code=0, matched_chat=False)
        with self.assertRaisesRegex(ValueError, "Source prompt"):
            audit.profiles()

    def test_mixed_revisions(self):
        self.page["revision"] = "other"
        with self.assertRaisesRegex(ValueError, "Mixed pins"):
            audit.profiles()

    def test_missing_page(self):
        self.pages.popitem()
        with self.assertRaisesRegex(ValueError, "incomplete set"):
            audit.profiles()


if __name__ == "__main__":
    unittest.main()
