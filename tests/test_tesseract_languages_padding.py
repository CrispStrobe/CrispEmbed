"""Small crop invariants, independent of the model binaries."""
import sys
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from tesseract_languages_padding import BORDERS, field, reframe


class PaddingTest(unittest.TestCase):
    def test_change_only_white_border(self):
        image = Image.new("L", (40, 22), 255)
        image.putpixel((16, 8), 0)
        image.putpixel((23, 13), 127)
        for x, y in BORDERS:
            trial = reframe(image, x, y)
            self.assertEqual(trial.size, (8 + 2*x, 6 + 2*y))
            self.assertEqual(trial.crop((x, y, x + 8, y + 6)).tobytes(), image.crop((16, 8, 24, 14)).tobytes())
        image.putpixel((15, 8), 254)
        with self.assertRaises(ValueError):
            reframe(image, 4, 4)

    def test_empty_and_missing_transcripts_are_distinct(self):
        self.assertEqual(field("C++ result: ''", "C++ result"), "")
        self.assertEqual(field("Tesseract decode: '42.'", "Tesseract decode"), "42.")
        with self.assertRaises(ValueError):
            field("missing", "C++ result")
