import unittest

from ovis_probe_results import parse


def example():
    lines = []
    cases = [(start, 0, 1) for start in (23, 22, 20, 16, 12, 8, 4, 0)]
    cases.extend([(0, 1, 1), (0, 1, 0), (0, 0, 0)])
    for start, precise, source in cases:
        prefix = f"PROBE {start} {precise} {source} " if precise or source else ""
        for stage in [*(f"layer.{i}" for i in range(start, 24)), "norm"]:
            lines.append(f"{prefix}PASS prefill.decoder.{stage}: cos_min=1 cos_global=1 "
                         "max_abs=0 mean_abs=0 norms=1/1")
            lines.append(f"BUDGET prefill.decoder.{stage}: strict_absolute_pass=1 "
                         f"calibrated={int(stage == 'norm')} self_max_abs=0 max_ratio=0")
    return "\n".join(lines)


class ProbeTests(unittest.TestCase):
    def test_baseline_and_controls(self):
        rows = parse(example())
        self.assertEqual(len([r for r in rows if r[3] == "norm"]), 11)
        self.assertEqual(rows[0][:4], ("python", 23, 0, "layer.23"))
        self.assertEqual(rows[-1][:4], ("native", 0, 0, "norm"))

    def test_missing_last_layer(self):
        with self.assertRaisesRegex(ValueError, "Missing or unexpected"):
            parse("\n".join(example().splitlines()[2:]))

    def test_crossed_budget(self):
        with self.assertRaisesRegex(ValueError, "Missing budget"):
            parse(example().replace("BUDGET prefill.decoder.layer.23", "BUDGET prefill.decoder.layer.22", 1))

    def test_nonfinite(self):
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            parse(example().replace("max_ratio=0", "max_ratio=nan", 1))

    def test_duplicate(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            parse(example() + "\n" + example())


if __name__ == "__main__":
    unittest.main()
