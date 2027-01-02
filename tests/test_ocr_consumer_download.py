#!/usr/bin/env python3
"""Hosted consumer smoke for the OCR model registry auto-download path.

Opt-in: runs only when CRISPEMBED_CONSUMER_BIN points at a built crispembed
CLI (regression.yml full-cpu job). It invokes the CLI with registry aliases
(`-m <alias>`) and a fresh cache dir so the whole path is exercised: pinned
registry row -> SHA-256 verified download from the Hugging Face Hub -> native
decode of a committed fixture line. No Python-side huggingface_hub download
is used; the CLI itself fetches and verifies the GGUF.

The aliases were published with SHA-256 pins in examples/cli/model_hashes.h;
a pin mismatch makes the CLI refuse the payload and this test fail.
"""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = os.environ.get("CRISPEMBED_CONSUMER_BIN")

CASES = [
    # registry alias, gate env, fixture, expected substring
    ("waraqa-v1-q4_k", "CRISPEMBED_WARAQA_OCR", "tests/data/waraqa_arabic_line_crop.png", "أبجدية عربية"),
    ("heocr-print", "CRISPEMBED_HEOCR_CRNN_OCR", "tests/data/heocr-crnn/line.png", "תהלה לאל"),
    ("heocr-handwriting-mobile-q8_0", "CRISPEMBED_HEOCR_OCR", "tests/data/heocr/handwriting_line.png", "כמדומה"),
    ("pylaia-home-alcar-q8_0", "CRISPEMBED_PYLAIA_OCR", "tests/data/pylaia/line00.png", "Regniacum"),
    ("waraqa-v1-q6_k", "CRISPEMBED_WARAQA_OCR", "tests/data/waraqa_arabic_line_crop.png", "أبجدية عربية"),
    ("waraqa-v1-q8_0", "CRISPEMBED_WARAQA_OCR", "tests/data/waraqa_arabic_line_crop.png", "أبجدية عربية"),
    ("heocr-handwriting-v1.4-q8_0", "CRISPEMBED_HEOCR_OCR", "tests/data/heocr/handwriting_line.png", "כמדומה"),
    ("heocr-modern-q8_0", "CRISPEMBED_HEOCR_CRNN_OCR", "tests/data/heocr-crnn/line.png", "תהלה לאל"),
    ("muharaf-arabic-ocr-q8_0", "CRISPEMBED_MUHARAF_OCR", "tests/data/muharaf/short_line.png", "المنشيديق"),
    # Default / F16 aliases (some pairs resolve to the same file; EXPECTED_FILES
    # below counts distinct payloads).
    ("waraqa-v1", "CRISPEMBED_WARAQA_OCR", "tests/data/waraqa_arabic_line_crop.png", "أبجدية عربية"),
    ("waraqa-v1-f16", "CRISPEMBED_WARAQA_OCR", "tests/data/waraqa_arabic_line_crop.png", "أبجدية عربية"),
    ("heocr-handwriting-v1.4", "CRISPEMBED_HEOCR_OCR", "tests/data/heocr/handwriting_line.png", "כמדומה"),
    ("heocr-handwriting-v1.4-f16", "CRISPEMBED_HEOCR_OCR", "tests/data/heocr/handwriting_line.png", "כמדומה"),
    ("heocr-handwriting-mobile", "CRISPEMBED_HEOCR_OCR", "tests/data/heocr/handwriting_line.png", "כמדומה"),
    ("heocr-handwriting-mobile-f16", "CRISPEMBED_HEOCR_OCR", "tests/data/heocr/handwriting_line.png", "כמדומה"),
    ("pylaia-home-alcar", "CRISPEMBED_PYLAIA_OCR", "tests/data/pylaia/line00.png", "Regniacum"),
    ("pylaia-home-alcar-f16", "CRISPEMBED_PYLAIA_OCR", "tests/data/pylaia/line00.png", "Regniacum"),
    ("muharaf-arabic-ocr", "CRISPEMBED_MUHARAF_OCR", "tests/data/muharaf/short_line.png", "المنشيديق"),
    ("muharaf-arabic-ocr-f16", "CRISPEMBED_MUHARAF_OCR", "tests/data/muharaf/short_line.png", "المنشيديق"),
]

EXPECTED_FILES = [
    "waraqa-v1-f16.gguf", "waraqa-v1-q4_k.gguf", "waraqa-v1-q6_k.gguf", "waraqa-v1-q8_0.gguf",
    "heocr-print-v1.1-f16.gguf", "heocr-modern-v1.1-q8_0.gguf",
    "heocr-handwriting-v1.4-f16.gguf", "heocr-handwriting-v1.4-q8_0.gguf",
    "heocr-handwriting-mobile-v1.0-f16.gguf", "heocr-handwriting-mobile-v1.0-q8_0.gguf",
    "pylaia-home-alcar-f16.gguf", "pylaia-home-alcar-q8_0.gguf",
    "muharaf-arabic-ocr-f16.gguf", "muharaf-arabic-ocr-q8_0.gguf",
]

# Page helpers take their model alias directly in --flatten-page / --table-detect.
HELPER_CASES = [
    ("heocr-flatten-uvdoc", "CRISPEMBED_UVDOC", "--flatten-page", "tests/data/heocr-page-helpers/page51.png",
     "heocr-flatten-uvdoc-v1.0-f16.gguf", "png"),
    ("uvdoc", "CRISPEMBED_UVDOC", "--flatten-page", "tests/data/heocr-page-helpers/bent-page.png",
     "heocr-flatten-uvdoc-v1.0-f16.gguf", "png"),
    ("heocr-table-det", "CRISPEMBED_HEOCR_TABLE_DET", "--table-detect",
     "tests/data/heocr-page-helpers/page51.png", "heocr-scan-table-detector-v1.3-f16.gguf", "json"),
    ("heocr-table-det-q8_0", "CRISPEMBED_HEOCR_TABLE_DET", "--table-detect",
     "tests/data/heocr-page-helpers/page51.png", "heocr-scan-table-detector-v1.3-q8_0.gguf", "json"),
]


@unittest.skipUnless(BIN, "CRISPEMBED_CONSUMER_BIN is not set (hosted OCR consumer smoke)")
class OcrRegistryDownloadConsumer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = Path(os.environ.get("CRISPEMBED_CACHE_DIR") or
                         tempfile.mkdtemp(prefix="crispembed-ocr-consumer-")).resolve()
        cls.cache.mkdir(parents=True, exist_ok=True)
        cls.bin = Path(BIN).resolve()
        if not cls.bin.exists():
            raise AssertionError(f"CRISPEMBED_CONSUMER_BIN does not exist: {cls.bin}")

    def test_alias_downloads_and_decodes(self):
        for alias, gate, fixture, expected in CASES:
            with self.subTest(alias=alias):
                image = ROOT / fixture
                self.assertTrue(image.exists(), image)
                env = {k: v for k, v in os.environ.items()
                       if not k.startswith("CRISPEMBED_") or k in ("CRISPEMBED_CACHE_DIR",)}
                env["CRISPEMBED_CACHE_DIR"] = str(self.cache)
                env[gate] = "1"
                # never let a pre-set token hide an unauthenticated consumer path
                env.pop("HF_TOKEN", None)
                env.pop("HUGGING_FACE_HUB_TOKEN", None)
                proc = subprocess.run(
                    [str(self.bin), "-m", alias, "--ocr", str(image)],
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                    env=env, timeout=300, check=False)
                out = proc.stdout.strip()
                self.assertEqual(proc.returncode, 0,
                                 f"{alias}: rc={proc.returncode} stderr={proc.stderr[-600:]}")
                self.assertTrue(out, f"{alias}: empty output")
                self.assertIn(expected, out, f"{alias}: expected {expected!r} in {out!r}")
        downloaded = {p.name: p for p in self.cache.rglob("*.gguf") if p.stat().st_size > 0}
        for name in EXPECTED_FILES:
            self.assertIn(name, downloaded, f"missing {name} in {sorted(downloaded)}")
        self.assertGreaterEqual(len(downloaded), len(EXPECTED_FILES),
                                f"expected {len(EXPECTED_FILES)} distinct GGUF downloads in {self.cache}, got {sorted(downloaded)}")

    def test_page_helper_aliases_download_and_run(self):
        for alias, gate, flag, fixture, filename, kind in HELPER_CASES:
            with self.subTest(alias=alias):
                image = ROOT / fixture
                self.assertTrue(image.exists(), image)
                env = {k: v for k, v in os.environ.items()
                       if not k.startswith("CRISPEMBED_") or k in ("CRISPEMBED_CACHE_DIR",)}
                env["CRISPEMBED_CACHE_DIR"] = str(self.cache)
                env[gate] = "1"
                env.pop("HF_TOKEN", None)
                env.pop("HUGGING_FACE_HUB_TOKEN", None)
                args = [str(self.bin), flag, alias, str(image)]
                if kind == "json":
                    args.append("--json")
                proc = subprocess.run(args, capture_output=True, env=env, timeout=300, check=False)
                out = proc.stdout
                self.assertEqual(proc.returncode, 0,
                                 f"{alias}: rc={proc.returncode} stderr={proc.stderr[-600:]!r}")
                if kind == "png":
                    self.assertTrue(out.startswith(b"\x89PNG\r\n\x1a\n"), f"{alias}: not a PNG ({out[:16]!r})")
                else:
                    self.assertTrue(out.startswith(b"{" ) and b'"tables"' in out, f"{alias}: unexpected output {out[:200]!r}")
                cached = list(self.cache.rglob(filename))
                self.assertTrue(cached and cached[0].stat().st_size > 0, f"{alias}: {filename} not downloaded")


if __name__ == "__main__":
    if not BIN:
        print("SKIP: CRISPEMBED_CONSUMER_BIN is not set")
    unittest.main(verbosity=2)
