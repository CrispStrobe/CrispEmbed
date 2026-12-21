"""Tier 0: dev-box smoke test for the OCR regression driver.

No model downloads, no binary invocations, no network. Validates:

  - manifest.json schema/shape (every model has required keys, valid types)
  - parse_diff_stdout()          — pulls cos_min per stage from canned output
  - evaluate_stage_thresholds()  — per-stage / global PASS-FAIL logic
  - normalize_text() + char_error_rate() — lenient match is punctuation/
                                   case/whitespace-insensitive
  - detect_garbage()             — the colorcolor… degeneration guard

Runs in well under a second. Catches manifest typos and parser/guard
regressions in PR CI without a built binary or HF auth.

Usage:
  python -m unittest tests/regression/test_driver_smoke.py
  # or: python tests/regression/test_driver_smoke.py
"""
from __future__ import annotations

import json
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_one  # noqa: E402

MANIFEST = HERE / "manifest.json"

# A canned test-*-diff stdout blob (got-ocr shape).
CANNED_DIFF = """\
  vis_layer_0: cos_min=0.999966 max_abs=0.102619 PASS
  llm_layer_0: cos_min=0.999960 max_abs=0.173531 PASS
  llm_layer_4: cos_min=0.936000 max_abs=177.0 FAIL
"""


class TestManifest(unittest.TestCase):
    def setUp(self):
        with open(MANIFEST, encoding="utf-8") as f:
            self.m = json.load(f)

    def test_detector_specs_are_downloadable(self):
        for entry in self.m["models"]:
            if entry.get("detector") or entry.get("pipeline_engine"):
                spec = entry["detector"]
                self.assertIsInstance(spec, dict, entry["name"])
                self.assertTrue(spec["repo"] and spec["file"])

    def test_tesseract_runs_detector_then_recognizer(self):
        with patch.object(run_one.subprocess, "run") as call:
            call.return_value.returncode = 0
            call.return_value.stdout = '{"full_text":"text","n_regions":1}'
            run_one.run_ocr(Path(__file__), Path("eng"), Path("page"), ["-t", "4"],
                            detector=Path("db"), pipeline_engine="tesseract")
            self.assertEqual(call.call_args.args[0][1:], [
                "--ocr-pipeline", "page", "--ocr-engine", "tesseract",
                "--ocr-det", "db", "--ocr-rec", "eng", "-t", "4", "--json"])

    def test_detector_reports_text_without_geometry(self):
        with patch.object(run_one.subprocess, "run") as call:
            call.return_value.returncode = 0
            call.return_value.stdout = '[{"text":"fox","conf":0.94},{"text":"12345"}]'
            self.assertEqual(run_one.run_ocr(Path(__file__), Path("rec"), Path("page"), [],
                                              detector=Path("db")), "fox\n12345")
            call.return_value.stdout = "[]"
            self.assertEqual(run_one.run_ocr(Path(__file__), Path("rec"), Path("page"), [],
                                              detector=Path("db")), "")

    def test_only_declared_document_markup_is_ignored(self):
        clean = run_one.transcript
        self.assertEqual(clean({"transcript_format": "doctags"},
                               "<doctag><text><loc_135>fox 12345</text></doctag>"), "fox 12345")
        self.assertEqual(clean({"transcript_format": "granite-doc"}, "<doc> fox </doc>"), "fox")
        self.assertEqual(clean({}, "x < y > z <t>"), "x < y > z <t>")
        self.assertEqual(clean({"transcript_format": "doctags"}, "<text>fox</text>" * 2), "foxfox")

    def test_empty_smoke_is_a_failure(self):
        run_one.find_model(self.m, "parseq")["expected_text"] = None
        with patch.object(run_one, "hf_download", return_value=Path("dummy")), \
                patch.object(run_one, "run_ocr", return_value="   "):
            self.assertEqual(run_one.regression_for("parseq", self.m, HERE), 1)

    def test_numeric_suffix_is_scored(self):
        for name in ("paddleocr-vl", "parseq"):
            entry = run_one.find_model(self.m, name)
            expected = entry["expected_text"]
            self.assertTrue(expected.endswith(" 12345"))
            self.assertGreater(run_one.char_error_rate(expected, expected[:-6]), entry["match"]["max_cer"])

    def test_top_level(self):
        self.assertIn("version", self.m)
        self.assertIn("models", self.m)
        self.assertIsInstance(self.m["models"], list)
        self.assertGreater(len(self.m["models"]), 0)

    def test_model_entries(self):
        names = set()
        for e in self.m["models"]:
            for k in ("name", "engine", "gguf"):
                self.assertIn(k, e, f"{e.get('name','?')} missing {k}")
            self.assertNotIn(e["name"], names, f"duplicate name {e['name']}")
            names.add(e["name"])
            g = e["gguf"]
            for k in ("repo", "file"):
                self.assertIn(k, g, f"{e['name']}.gguf missing {k}")
            # Three entry shapes: OCR (sample + expected_text), diff-harness
            # (diff_only + diff block), and golden run_check (e.g. punctuation).
            # Only OCR entries require an OCR sample + expected transcript.
            if e.get("diff_only") or "run_check" in e:
                self.assertTrue("diff" in e or "run_check" in e,
                                f"{e['name']} has no diff/run_check harness")
            else:
                # expected_text may be null (not captured yet) but the key
                # should be present so gaps are visible.
                self.assertIn("expected_text", e, f"{e['name']} missing expected_text")
                # The OCR sample is either a committed in-tree image ("sample")
                # or one fetched from an HF dataset parquet at test time
                # ("sample_hf" — for license-restricted images kept out of the repo).
                self.assertTrue("sample" in e or "sample_hf" in e,
                                f"{e['name']} missing sample/sample_hf")
            if "diff" in e:
                d = e["diff"]
                self.assertIn("binary", d)
                self.assertIn("ref", d)
                self.assertIn("repo", d["ref"])
                self.assertIn("file", d["ref"])

    def test_sample_paths_exist_or_hf(self):
        # in-tree sample paths must exist; HF-hosted samples need a fixtures repo.
        # diff_only entries have no sample (they use the diff harness).
        for e in self.m["models"]:
            if "sample" not in e:
                continue
            p = run_one.REPO_ROOT / e["sample"]
            if not p.exists():
                self.assertIn("fixtures", self.m,
                              f"{e['name']} sample not in tree and no fixtures repo")


class TestDiffParser(unittest.TestCase):
    def test_intermediate_minimum_survives_global_and_duplicate(self):
        stages = run_one.parse_diff_stdout("""
  diff vis_layer_0: cos_min=0.871 max_abs=1.05e+01 FAIL
  diff vis_layer_0: cos_min=0.999 max_abs=1.05e-03 PASS
  vis_proj_output: cos_min=0.910 cos_glob=0.999999 max_abs=0.1089 FAIL
  llm_logits: cos_min=-0.011 cos_global=0.80 max_abs=0.9 FAIL
""")
        self.assertEqual(stages, {"vis_layer_0": 0.871, "vis_proj_output": 0.910, "llm_logits": -0.011})

    def test_ppocrv6_current_scalar_and_graph(self):
        stages = run_one.parse_diff_stdout("""
[ppocrv6-diff] ppocrv6.input n=122688 cos_min=1.000000 cos_global=1.000000 max_abs=1.192e-07 PASS
[ppocrv6-diff] ppocrv6.logits n=732036 cos_min=0.950000 cos_global=0.999999 max_abs=0.1089 FAIL
[ppocrv6-diff] ppocrv6.logits cos=0.999999 PASS
[ppocrv6-graph-diff] backbone raw-as-ppocrv6.stage4 cos=0.999998 global=0.999998 PASS
[ppocrv6-graph-diff] backbone as ppocrv6.stage4 cos=0.999999 global=0.999999 PASS
""")
        self.assertEqual(stages, {"ppocrv6.input": 1.0, "ppocrv6.logits": 0.95,
                                  "backbone raw-as-ppocrv6.stage4": 0.999998,
                                  "backbone as ppocrv6.stage4": 0.999999})

    def test_line_diff_requires_all_taps_placement_and_exact_text(self):
        import ppocrv6_line_diff as line
        log = "persistent GGML graph ready (CUDA0, logits, 6906x106x1)\n"
        log += "\n".join(f"[ppocrv6-graph-diff] {tap} cos=1.0 global=1.0 PASS" for tap in line.TAPS)
        self.assertEqual(len(line.validate(log, "abc", "abc", "cuda")), 13)
        for bad in (log.replace("CUDA0", "CPU"), log.replace("staged-input", "another"),
                    log.replace("cos=1.0", "cos=0.1"), log.replace("PASS", "FAIL")):
            with self.assertRaises(ValueError):
                line.validate(bad, "abc", "abc", "cuda")
        with self.assertRaises(ValueError):
            line.validate(log, "abc", "abd", "cuda")

    def test_windows_ppocrv6_reference_wiring(self):
        from unittest.mock import patch
        from subprocess import CompletedProcess
        exe = Path("test-ppocrv6-rec.exe")
        with patch.object(Path, "exists", return_value=True), patch.object(run_one.subprocess, "run") as call:
            call.return_value = CompletedProcess([], 0, "", "[ppocrv6-diff] stage cos=1.0")
            run_one.run_diff(exe, Path("model"), Path("ref"), ["page"])
            self.assertEqual(call.call_args.args[0], [str(exe), "model", "page"])
            self.assertEqual(call.call_args.kwargs["env"]["PPOCRV6_REF"], "ref")
            call.return_value = CompletedProcess([], 2, "", "[ppocrv6-diff] stage cos=1.0")
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                run_one.run_diff(exe, Path("model"), Path("ref"), ["page"])

    def test_parse(self):
        stages = run_one.parse_diff_stdout(CANNED_DIFF)
        self.assertEqual(stages["vis_layer_0"], 0.999966)
        self.assertEqual(stages["llm_layer_0"], 0.999960)
        self.assertEqual(stages["llm_layer_4"], 0.936000)

    def test_global_threshold_fail(self):
        stages = run_one.parse_diff_stdout(CANNED_DIFF)
        fails, missing = run_one.evaluate_stage_thresholds(stages, {"*": 0.999})
        self.assertEqual(len(fails), 1)
        self.assertEqual(fails[0][0], "llm_layer_4")
        self.assertEqual(missing, [])

    def test_per_stage_and_missing(self):
        stages = run_one.parse_diff_stdout(CANNED_DIFF)
        fails, missing = run_one.evaluate_stage_thresholds(
            stages, {"llm_layer_0": 0.9999, "nonexistent": 0.99})
        self.assertEqual(fails, [])
        self.assertIn("nonexistent", missing)


class TestTextMatch(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(run_one.normalize_text("The QUICK, brown  fox!"),
                         "the quick brown fox")

    def test_cer_lenient_punctuation(self):
        # punctuation/case/spacing differences → CER 0
        cer = run_one.char_error_rate("The quick brown fox jumps over the lazy dog. 12345",
                                      "the quick  brown fox jumps over the lazy dog 12345")
        self.assertLess(cer, 0.01)

    def test_cer_detects_wrong_text(self):
        cer = run_one.char_error_rate("The quick brown fox",
                                      "completely different output")
        self.assertGreater(cer, 0.3)


class TestGarbageGuard(unittest.TestCase):
    def test_flags_color_tiling(self):
        blob = "color" * 60
        self.assertIsNotNone(run_one.detect_garbage(blob))

    def test_flags_word_repetition(self):
        self.assertIsNotNone(run_one.detect_garbage(("spam " * 40).strip()))

    def test_flags_real_signature_with_junk_prefix(self):
        # the actual 3fb1f8e output: junk chars, then colorcolor…
        real = "��� 雍" + "color" * 80
        self.assertIsNotNone(run_one.detect_garbage(real))

    def test_passes_real_text(self):
        self.assertIsNone(run_one.detect_garbage(
            "The quick brown fox jumps over the lazy dog. 12345"))

    def test_passes_short_text(self):
        self.assertIsNone(run_one.detect_garbage("sin(x)"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
