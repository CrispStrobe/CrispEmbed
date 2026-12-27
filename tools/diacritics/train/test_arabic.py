"""Arabic preparation checks and optional native GGUF integration tests."""
from collections import Counter
import os
from pathlib import Path
import unittest

from arabic import LABELS, keys, windows, words
from eval_arabic import Diacritizer, compare


class TestArabic(unittest.TestCase):
    def test_existing_marks(self):
        same = list(words("مُدَرِّس"))
        self.assertEqual(same, list(words("مُدَرِّس")))
        self.assertEqual(LABELS[same[0][1][2]], "ِّ")
        self.assertEqual(list(words("ٱلْكِتَٰب")), list(words("الْكِتَب")))
        self.assertEqual(list(words("قَِ")), [("ق", [-100])])

    def test_screen(self):
        a = list(words("أ ب ت ث ج ح خ د ذ ر"))
        b = list(words("ا ب ت ث ج ح خ د ز س"))
        self.assertTrue(keys(a) & keys(b))
        self.assertFalse(keys(a) & keys(b[1:]))
        self.assertTrue(keys(a[:3]) & keys(b[:3]))

    def test_mask_and_window(self):
        rows = [list(words("قَلَم كتب " + "بَ" * 122))]
        a, b = list(windows(rows))
        self.assertEqual(len(a[0]), 7)
        self.assertEqual(a[1][3:], [-100]*4)
        self.assertEqual(sum(a[2]), 2)
        self.assertEqual(len(b[0]), 122)
        self.assertTrue(b[2][-1])

    def test_scoring(self):
        counts = Counter()
        compare(words("قَلَمٌ كتب"), words("قَلَمٍ كَتَبَ"), counts)
        self.assertEqual(counts["words"], 1)
        self.assertEqual(counts["internal"], 1)
        self.assertEqual(counts["exact"], 0)
        self.assertEqual(counts["letters_matched"], 2)
        self.assertEqual(counts["supplied_endings"], 1)
        with self.assertRaises(ValueError):
            compare(words("ب"), words("ت"), counts)

    @unittest.skipUnless(os.environ.get("ARABIC_TEST_GGUF"), "provide hosted GGUF directory")
    def test_gguf(self):
        folder = Path(os.environ["ARABIC_TEST_GGUF"])
        for kind in ("f32", "f16", "q8_0"):
            with self.subTest(kind=kind):
                model = Diacritizer("dia-build/libcrispembed-diacritizer.so",
                                    str(folder / f"arabic-{kind}.gguf"))
                try:
                    line = "قال محمد، ٢٠٢٦!\r\n" * 18
                    text = "قَال زيد، سَلام!"
                    self.assertEqual(model.restore("قَال سَلام", 1), "قَال سَلام")
                    restored, readings = model.words(text, flags=1)
                    self.assertTrue(restored.startswith("قَال "))
                    self.assertTrue(restored.endswith("، سَلام!"))
                    self.assertTrue(readings)
                    for (start, end), score, _, _ in readings:
                        self.assertTrue(text.encode()[start:end].decode())
                        self.assertTrue(0 <= score <= 1)
                    out = model.restore(line)
                    self.assertNotEqual(out, line)
                    self.assertEqual("".join(c for c in out if not "ً" <= c <= "ْ"), line)
                finally:
                    model.close()


if __name__ == "__main__":
    unittest.main()
