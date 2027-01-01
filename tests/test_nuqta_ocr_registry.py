"""Offline agreement between the Nuqta publication receipt and native registry."""
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = ROOT / "tests/results/ocr-portfolio/nuqta/experimental-downloads.json"
ALIASES = {
    "nuqta-08b-q4k-experimental": "nuqta-08b-q4_k-mixed.gguf",
    "nuqta-08b-q4k-out8-experimental": "nuqta-08b-q4_k-mixed-out8.gguf",
    "nuqta-4b-q4k-experimental": "nuqta-4b-q4_k-position-f16.gguf",
    "nuqta-4b-q4k-mix-experimental": "nuqta-4b-q4_k-mixed.gguf",
}


class NuqtaRegistry(unittest.TestCase):
    def test_exact_profiles_and_companions(self):
        publications = json.loads(PUBLISHED.read_text())["publications"]
        registry = (ROOT / "examples/cli/model_mgr.cpp").read_text()
        # The registry splits long URLs into adjacent C++ literals.
        registry = re.sub(r'"\s*"', "", registry)
        pins = (ROOT / "examples/cli/model_hashes.h").read_text()
        tokenizer = (ROOT / "src/nuqta_ocr_tokenizer.h").read_text()
        for alias, filename in ALIASES.items():
            with self.subTest(alias=alias):
                size = alias.split("-")[1]
                release = publications[size]
                self.assertRegex(release["revision"], r"^[a-f0-9]{40}$")
                base = f'https://huggingface.co/{release["repo"]}/resolve/{release["revision"]}/'
                companion = f"nuqta-{size}-tokenizer.json"
                rows = re.findall(r'\{\s*"' + re.escape(alias) + r'"([^{}]+)\}', registry)
                self.assertEqual(len(rows), 1)
                fields = re.findall(r'"([^"]*)"', rows[0])
                self.assertEqual(fields[:2], [filename, base + filename])
                self.assertEqual(fields[-3:-1], [companion, base + companion])
                for name in (filename, companion):
                    digest = release["artifacts"][name]["sha256"]
                    matching = re.findall('"' + re.escape(base + name) + r'",\s*"([a-f0-9]{64})"', pins)
                    self.assertEqual(matching, [digest])
                self.assertIn(release["artifacts"][companion]["sha256"], tokenizer)


if __name__ == "__main__":
    unittest.main()
