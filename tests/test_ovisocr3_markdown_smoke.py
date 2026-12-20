import json
from pathlib import Path
import sys
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from ovisocr3_markdown_smoke import GOLD, score


COLUMNS, STRUCTURE = json.loads(GOLD.read_text(encoding="utf-8"))["cases"]
MARKDOWN = """# Measurement log

The two samples were weighed.

<table>
<tr><th colspan="2">Mass readings</th></tr>
<tr><th>Sample</th><th>Mass</th></tr>
<tr><td>A</td><td>12 g</td></tr>
<tr><td>B</td><td>15 g</td></tr>
</table>

$$E=mc^2$$

<img src="images/bbox_47_691_391_877.jpg" />

Figure 1. Calibration target.
"""


def capture(case, markdown, **overrides):
    return {
        "image_sha256": case["image_sha256"],
        "rgb_sha256": case["rgb_sha256"],
        "raw_markdown": markdown,
        "token_ids": [123, 248044],
        "finish_reason": "stop",
        "forced_eos": False,
        **overrides,
    }


class MarkdownSmokeTest(unittest.TestCase):
    def test_exact_structure_and_unfiltered_figure(self):
        result = score(STRUCTURE, capture(STRUCTURE, MARKDOWN))
        self.assertTrue(result["generation_complete"])
        self.assertTrue(result["content"]["exact"])
        for field in ("tables_exact", "formulas_exact", "headings_exact"):
            self.assertTrue(result[field], field)
        self.assertTrue(result["figures"]["exact"])
        self.assertGreater(result["figures"]["items"][0]["iou"], 0.99)

    def test_presentation_view_keeps_strict_results_and_structural_mismatches(self):
        for border in ("1", '"1"', "'1'"):
            text = MARKDOWN.replace("<table>", f"<table border={border}>").replace("<th", "<td").replace("</th", "</td")
            raw = capture(STRUCTURE, text)
            self.assertIn("unsupported HTML attributes", score(STRUCTURE, raw)["parse_errors"])
            view = score(STRUCTURE, raw, presentation_only=True)
            self.assertTrue(view["content"]["exact"])
            self.assertFalse(view["tables_exact"])
            self.assertEqual(raw["raw_markdown"], text)
        bad = MARKDOWN.replace("<table>", '<table border=1 style="display:none">')
        self.assertTrue(score(STRUCTURE, capture(STRUCTURE, bad), presentation_only=True)["parse_errors"])

    def test_table_span_change_and_length_stop_do_not_hide(self):
        modified = MARKDOWN.replace('<th colspan="2">', "<th>")
        row = score(STRUCTURE, capture(STRUCTURE, modified, finish_reason="length", token_ids=[123]))
        self.assertFalse(row["generation_complete"])
        self.assertFalse(row["tables_exact"])
        self.assertIn("ragged table/span holes", row["parse_errors"])

    def test_title_and_list_preserve_text_and_order(self):
        headings = COLUMNS["headings_in_reading_order"]
        markdown = "\n".join(f"## {line}" if line in headings else line
                             for line in COLUMNS["text"].splitlines())
        result = score(COLUMNS, capture(COLUMNS, markdown))
        self.assertTrue(result["content"]["exact"])
        self.assertTrue(result["headings_exact"])
        self.assertTrue(result["list_items_exact"])

    def test_wrong_input_and_forced_eos(self):
        with self.assertRaisesRegex(ValueError, "image identity"):
            score(STRUCTURE, capture(STRUCTURE, MARKDOWN, rgb_sha256="wrong"))
        row = score(STRUCTURE, capture(STRUCTURE, MARKDOWN, forced_eos=True))
        self.assertFalse(row["generation_complete"])


if __name__ == "__main__":
    unittest.main()
