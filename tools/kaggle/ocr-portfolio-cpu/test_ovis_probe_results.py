import unittest

from ovis_probe_results import parse, parse_vision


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


def vision_example(block=False):
    lines = ["ROW_CHECK 3657 126 32 0.0001 0 0"]
    blocks = [f"vision.layer.{i}" for i in range(12)] + ["vision.merger"]
    fields = ("norm1", "qkv", "pooled", "attention", "residual", "norm2", "up", "activation", "down")
    tags = ("visual", "text", "block12", "block11", "block6", "block0", "native")
    if block:
        tags = ("native", "block11", "isolated", *(f for f in fields if f != "residual"))
    for tag in tags:
        vision = []
        if block and tag != "native":
            vision = [f"vision.probe.11.{f}" for f in fields] + blocks[11:]
        elif tag.startswith("block"):
            vision = blocks[int(tag[5:]):]
        elif tag == "native":
            vision = ["vision.embedded"] + blocks
        prefix = "" if tag == "native" else f"VISION_PROBE {tag} "
        for stage in vision + ["decoder.inputs_embeds", *(f"decoder.layer.{i}" for i in range(24)), "decoder.norm"]:
            peak = 0.0001 if stage == "decoder.inputs_embeds" and tag in ("native", "text") else 0
            calibrated = int(stage.startswith("vision.") or stage == "decoder.norm")
            lines.append(f"{prefix}PASS prefill.{stage}: cos_min=1 cos_global=1 "
                         f"max_abs={peak} mean_abs=0 norms=1/1")
            lines.append(f"BUDGET prefill.{stage}: strict_absolute_pass=1 "
                         f"calibrated={calibrated} self_max_abs=0 max_ratio=0")
    return "\n".join(lines)


class VisionTests(unittest.TestCase):
    def test_complete(self):
        rows, groups = parse_vision(vision_example())
        self.assertEqual(len(rows), 219)
        self.assertEqual(groups["image"]["different"], 32)
        self.assertEqual(groups["text"]["max_abs"], 0)

    def test_wrong_rows(self):
        with self.assertRaisesRegex(ValueError, "row split"):
            parse_vision(vision_example().replace("3657 126", "3656 127"))

    def test_wrong_replacement(self):
        with self.assertRaisesRegex(ValueError, "substitution"):
            parse_vision(vision_example().replace("32 0.0001 0 0", "32 0.0001 1 0.00001"))

    def test_missing_merger(self):
        log = vision_example().splitlines()
        with self.assertRaisesRegex(ValueError, "Missing vision controls"):
            parse_vision("\n".join(x for x in log if "VISION_PROBE block12 PASS prefill.vision.merger" not in x))


class BlockTests(unittest.TestCase):
    def test_complete(self):
        rows, _ = parse_vision(vision_example(True), block=True)
        self.assertEqual(len(rows), 410)

    def test_missing_operation(self):
        lines = vision_example(True).splitlines()
        with self.assertRaisesRegex(ValueError, "Missing vision controls"):
            parse_vision("\n".join(x for x in lines if "isolated PASS prefill.vision.probe.11.down" not in x),
                         block=True)

    def test_incomplete_isolation(self):
        log = vision_example(True).replace("isolated PASS prefill.vision.layer.11: cos_min=1 cos_global=1 max_abs=0",
                                           "isolated PASS prefill.vision.layer.11: cos_min=1 cos_global=1 max_abs=0.1")
        with self.assertRaisesRegex(ValueError, "reconstruct"):
            parse_vision(log, block=True)

    def test_changed_prefix(self):
        log = vision_example(True).replace("down PASS prefill.vision.probe.11.norm1: cos_min=1",
                                           "down PASS prefill.vision.probe.11.norm1: cos_min=0.99999")
        with self.assertRaisesRegex(ValueError, "before injection"):
            parse_vision(log, block=True)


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
