"""Model-free checks for opt-in single-column Nuqta reads."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "tests/results/ocr-portfolio/nuqta/08b/pages"
sys.path.insert(0, str(ROOT / "tools"))
from nuqta_ocr_read_lines import read_lines


class FormTest(unittest.TestCase):
    def test_complete_ordered_reads(self):
        for name, row in json.loads((PAGES / "truth.json").read_text())["pages"].items():
            reader = Mock()
            reader.recognize.side_effect = row["text"].splitlines()
            with Image.open(PAGES / (name + ".png")) as page:
                self.assertEqual(read_lines(reader, page), row["text"])
                crops = [call.args[0] for call in reader.recognize.call_args_list]
                self.assertEqual(len(crops), 3)
                self.assertEqual(sum(c.height for c in crops), page.height)
                self.assertTrue(all(c.width == page.width and c.mode == "RGB" for c in crops))

    def test_no_partial_output(self):
        with Image.open(PAGES / "room.png") as page:
            for bad in ("", " ", "a\nb", "a\n", "\x00", "\ufffd", "<think>x", "</think>"):
                reader = Mock()
                reader.recognize.side_effect = ["أ", bad, "ب"]
                with self.assertRaisesRegex(ValueError, "line 2"):
                    read_lines(reader, page)
                self.assertEqual(reader.recognize.call_count, 2)

    def test_transparent_ink_and_bounds(self):
        reader = Mock()
        page = Image.new("RGBA", (90, 50))
        with self.assertRaisesRegex(ValueError, "Blank"):
            read_lines(reader, page)
        with self.assertRaisesRegex(ValueError, "smaller"):
            read_lines(reader, Image.new("L", (32769, 1)))
        reader.recognize.assert_not_called()
        page.putpixel((10, 10), (0, 0, 0, 255))
        reader.recognize.return_value = "١٢٣"
        self.assertEqual(read_lines(reader, page), "١٢٣")
        self.assertEqual(reader.recognize.call_args.args[0].getpixel((0, 0)), (255, 255, 255))
