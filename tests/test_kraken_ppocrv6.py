"""Offline checks for the named Kraken PP-OCRv6 registry aliases and evidence."""
from pathlib import Path
import json
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "tests/results/htr/kraken/20261231"


def text(path):
    return (ROOT / path).read_text(encoding="utf-8")


class KrakenPPOCRv6(unittest.TestCase):
    def test_registry_aliases_and_pins(self):
        # clang-format may split long registry URL literals across lines.
        mgr = text("examples/cli/model_mgr.cpp").replace('"\n      "', "")
        hashes = text("examples/cli/model_hashes.h")
        publish = json.loads((RESULTS / "publish.json").read_text())
        revision = publish["hub_revision"]
        for variant, size, sha in (
            ("tiny", "1.7 MB", "b743736d4c49cc347688f4293d3a260c41b77cac2df7d619a8ac69f09ddbd6f7"),
            ("small", "7.5 MB", "236f051d3f7ebc3c3b3db225a77b75db48fe180b20d7b783f53429195082a151"),
            ("medium", "34.7 MB", "3936ce9522ad10d926cf1a06171cb97045e0301ed5a2311366f7ccbb03525690"),
        ):
            alias = f"kraken-ppocrv6-{variant}"
            filename = f"kraken-ppocrv6-{variant}-f16.gguf"
            url = f"https://huggingface.co/cstr/kraken-ppocrv6-GGUF/resolve/{revision}/{filename}"
            self.assertIn(f'{{ "{alias}", "{filename}",', mgr)
            self.assertIn(url, mgr)
            self.assertIn(f'"{size}"', mgr)
            self.assertIn(f'"{url}",\n      "{sha}"', hashes)
            self.assertEqual(publish["files"][filename]["sha256"], sha)

    def test_publish_record(self):
        publish = json.loads((RESULTS / "publish.json").read_text())
        self.assertEqual(publish["destination"], "cstr/kraken-ppocrv6-GGUF")
        self.assertEqual(publish["upstream_license"], "apache-2.0")
        self.assertEqual(publish["visibility_after_checks"], "public")
        self.assertEqual(publish["converter"], "models/convert-ppocrv6-to-gguf.py")
        self.assertEqual(len(publish["files"]), 3)
        for key in ("upstream_revisions", "upstream_sha256"):
            self.assertEqual(set(publish[key]), {"tiny", "small", "medium"})
            for value in publish[key].values():
                self.assertRegex(value, r"^[0-9a-f]{40}$" if key == "upstream_revisions" else r"^[0-9a-f]{64}$")

    def test_benchmark_record(self):
        bench = json.loads((RESULTS / "bench-alcar40.json").read_text())
        self.assertEqual(bench["lines"], 40)
        self.assertEqual(bench["dataset"], "Teklia/HOME-Alcar-line")
        self.assertEqual(bench["dataset_license"], "mit")
        self.assertEqual(set(bench["models"]), {"tiny", "small", "medium"})
        for variant in ("tiny", "small", "medium"):
            m = bench["models"][variant]
            self.assertEqual(m["lines"], 40)
            self.assertGreater(m["cer_mean"], 0.1)
            self.assertLess(m["cer_mean"], 0.5)
            self.assertLessEqual(m["cer_np_mean"], m["cer_mean"])
        self.assertLess(bench["models"]["medium"]["cer_mean"], bench["models"]["tiny"]["cer_mean"])

    def test_docs(self):
        doc = text("docs/kraken-ppocrv6.md")
        for snippet in (
            "kraken-ppocrv6-tiny", "kraken-ppocrv6-small", "kraken-ppocrv6-medium",
            "Teklia/HOME-Alcar-line", "0.2565", "0.2397", "0.2290",
            "cstr/kraken-ppocrv6-GGUF", "apache-2.0",
        ):
            self.assertIn(snippet.lower(), doc.lower())
        readme = text("README.md")
        self.assertIn("kraken-ppocrv6-{tiny,small,medium}", readme)
        self.assertIn("docs/kraken-ppocrv6.md", readme)
        self.assertNotIn("No download by name yet; output matches the originals, but only rendered text was read so far", readme)


if __name__ == "__main__":
    unittest.main()
