import unittest

from granite_panel import form_diagnostics, form_numbers, score


class GranitePanelTests(unittest.TestCase):
    gold = "A. House B. Family C. Persons D. Order E. Size 1 Christian name"

    def test_order_and_empty_fields_are_independent(self):
        row = form_diagnostics(self.gold, "A. B. C. D. E. House Family Persons Order Size Christian name")
        self.assertTrue(row["heading_labels_in_order"])
        self.assertEqual(row["empty_headings"], ["A.", "B.", "C.", "D."])
        self.assertEqual(form_diagnostics(self.gold, self.gold)["empty_headings"], [])

    def test_missing_and_reordered_fields(self):
        for text in ("", "A. House Christian name", "B. House A. Family C. Persons D. Order E. Size Christian name"):
            self.assertFalse(form_diagnostics(self.gold, text)["heading_labels_in_order"])

    def test_form_numbers(self):
        text = "United States Schedule No. 1 8 Relationship to head 28 Whether defective in mind"
        self.assertEqual(form_numbers(text), {"page": None, "relationship": "8", "disability": "28"})
        self.assertEqual(form_numbers("UNITED STATES 47 Schedule No. 1")["page"], "47")

    def test_digit_edits(self):
        self.assertEqual(score("47 1", "4 71")["digit_edits"], 0)
        self.assertEqual(score("47 1", "47 2")["digit_edits"], 1)


if __name__ == "__main__":
    unittest.main()
