"""Small offline checks for the PDFium precision comparison."""
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from nuqta_ocr_line_reader import invoke
from nuqta_ocr_lines import bands
from nuqta_ocr_pages import CASES, PAGES, aggregate, check_order, digest, measure, projection, read


class PageChecks(unittest.TestCase):
    @patch("nuqta_ocr_line_reader.subprocess.run")
    def test_standalone_read(self, runner):
        probe, weights, tokenizer, path = map(Path, ("probe", "first.gguf", "tokenizer.json", "strip.png"))
        runner.return_value.stdout = "رقم ١".encode()
        valid = b"prompt=114 generated=5 eos=248046\n"
        runner.return_value.stderr = valid
        result = invoke(probe, weights, tokenizer, path)
        self.assertEqual(result["text"], "رقم ١")
        self.assertEqual(runner.call_args.args[0], [probe, weights, "--read", tokenizer, path])
        for bad in (b"", valid + valid, valid.replace(b"248046", b"42"), valid.replace(b"=5 ", b"=257 ")):
            runner.return_value.stderr = bad
            with self.assertRaises(ValueError):
                invoke(probe, weights, tokenizer, path)

    def test_numeric_fields(self):
        for original, altered in (
            ("٢٧٫٥٠", "٢٧.٥٠"), ("19.90", "1990"), ("٣٠٧", "307"),
            ("2026/04/12", "2026-04-12"), ("09:35", "09 35"),
            ("-19.90", "19.90"), ("+٢٧٫٥٠", "−٢٧٫٥٠"),
            ("12 34", "1 234"), ("12 34", "34 12"), ("12", "12 12"),
        ):
            self.assertFalse(measure(original, altered)["numbers_equal"])
        result = measure("٢٧٫٥٠", "٢٧.٥٠")
        self.assertTrue(result["digits_equal"])
        self.assertEqual(result["edits"], 1)

    def test_text_and_layout(self):
        original = "غرفة ٣٠٧\nالطابق ٣"
        self.assertEqual(measure(original, original)["exact_lines"], 2)
        for text in ("غرفة ٣٠٧ الطابق ٣", "غرفة\n٣٠٧ الطابق ٣", original + "\n"):
            result = measure(original, text)
            self.assertTrue(result["numbers_equal"])
            self.assertFalse(result["numbers_by_line_equal"])
            self.assertFalse(result["exact"])
            self.assertGreater(result["edits"], 0)
        normalized = measure("أ", "ا\u0654")
        self.assertFalse(normalized["exact"])
        self.assertEqual(normalized["edits"], 0)

    def test_pdfium_pixels(self):
        try:
            import pypdfium2 as pdf
            import pypdfium2_raw
            from PIL import Image
        except ImportError:
            self.skipTest("PDF replay needs pypdfium2 and Pillow")
        manifest = read(PAGES / "truth.json")
        lib = Path(pypdfium2_raw.__file__).parent / "libpdfium.so"
        if not lib.is_file() or digest(lib) != manifest["pdfium_sha256"]:
            self.skipTest("Pixel hashes target the recorded Linux PDFium build")
        for name, case in manifest["pages"].items():
            with pdf.PdfDocument(PAGES / (name + ".pdf")) as doc:
                self.assertEqual(len(doc), 1)
                page = doc[0]
                w, h = (round(n * 1.5) for n in page.get_size())
                self.assertEqual([w, h], case["size"])
                bitmap = pdf.PdfBitmap.new_native(w, h, pdf.raw.FPDFBitmap_BGRx)
                try:
                    bitmap.fill_rect((255, 255, 255, 255), 0, 0, w, h)
                    pdf.raw.FPDF_RenderPageBitmap(bitmap, page, 0, 0, w, h, 0, 0)
                    pixels = bitmap.to_pil().convert("RGB").tobytes()
                finally:
                    bitmap.close()
            self.assertEqual(sha256(pixels).hexdigest(), case["rgb_sha256"])
            with Image.open(PAGES / (name + ".png")) as png:
                self.assertEqual(pixels, png.convert("RGB").tobytes())

    def test_projection_is_the_first_change(self):
        rows = ("DIFF prefill.vision.merger 3 1 1 0 0 0\n"
                "DIFF prefill.decoder.layer.0 3 1 1 1 1 0.02\n"
                "DIFF prefill.cache.0.conv_states 4 1 1 0 0 0\n"
                "DIFF prefill.cache.0.recurrent_states 4 1 1 0 0 0\n")
        with TemporaryDirectory() as work:
            a, b = Path(work) / "first", Path(work) / "only"
            a.write_text(rows)
            changed = rows.replace("0.02", "0.01")
            b.write_text(changed)
            self.assertEqual(projection(a, b)["only_rms"], 0.01)
            for invalid in (rows, changed.replace("3 1 1", "3 0 1"), changed.replace("4 1 1", "4 0 1")):
                b.write_text(invalid)
                with self.assertRaises(ValueError):
                    projection(a, b)

    def test_swapping_paired_outputs_breaks_runner_order(self):
        with TemporaryDirectory() as work:
            folder = Path(work)
            first, only = "METRICS seconds=100\n", "METRICS seconds=99\n"
            (folder / "check.log").write_text(first + only)
            (folder / "first.diff").write_text(first)
            (folder / "only.diff").write_text(only)
            check_order(folder, ("first", "only"))
            with self.assertRaises(ValueError):
                check_order(folder, ("only", "first"))
            (folder / "only.diff").write_text(first)
            with self.assertRaises(ValueError):
                check_order(folder, ("first", "only"))

    def test_split_only_at_clear_gaps(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Strip replay needs Pillow")
        white = Image.new("L", (16, 100), 255)
        with self.assertRaises(ValueError):
            bands(white)
        for y in (10, 15, 50, 52):
            white.putpixel((8, y), 0)
        self.assertEqual(bands(white), [(0, 33), (33, 100)])
        white = Image.new("L", (16, 100), 255)
        for y in range(0, 100, 10):
            white.putpixel((8, y), 0)
        with self.assertRaises(ValueError):
            bands(white)
        for name in CASES:
            with Image.open(PAGES / (name + ".png")) as page:
                intervals = bands(page)
                self.assertEqual(len(intervals), 3)
                self.assertEqual(sum(b - a for a, b in intervals), page.height)

    def test_fixed_inputs(self):
        cases = read(PAGES / "truth.json")["pages"]
        self.assertEqual(set(cases), set(CASES))
        for name, case in cases.items():
            self.assertEqual(digest(PAGES / (name + ".png")), case["image_sha256"])
            self.assertEqual(digest(PAGES / (name + ".pdf")), case["pdf_sha256"])
            self.assertEqual(len(case["text"].split("\n")), 3)
            self.assertGreaterEqual(len(measure(case["text"], case["text"])["numbers"]), 2)

    def test_aggregate_requires_four_pages_and_weights_characters(self):
        cases = {k: {"runs": {"source_f32": measure("a", "a")}} for k in CASES}
        cases["order"]["runs"]["source_f32"] = measure("12345", "")
        result = aggregate(cases, "source_f32")
        self.assertEqual(result["cer"], 5 / 8)
        self.assertEqual(result["exact"], 3)
        del cases["dues"]
        with self.assertRaises(ValueError):
            aggregate(cases, "source_f32")


if __name__ == "__main__":
    unittest.main()
