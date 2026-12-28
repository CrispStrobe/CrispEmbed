"""Opt-in real-weight tests for the unified Nuqta CPU runtime.

Run as a script with the shared library and a local published model path.
No models are downloaded by this test.
"""
import argparse
import ctypes
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
IMAGE = ROOT / "tests/regression/images/cc0/arabic_printed_line.png"
EXPECTED = "أبجدية عربية"


def exercise(library, model):
    import numpy as np
    sys.path.insert(0, str(ROOT / "python/crispembed"))
    from _binding import CrispOcrModel, CrispOcrOrchestrator

    check = unittest.TestCase()
    options = dict(lib_path=str(library.resolve()), n_threads=4)
    path = str(model.resolve())
    reader = CrispOcrModel(path, **options)
    error = reader._lib.crispembed_ocr_model_last_error
    error.argtypes = [ctypes.c_void_p]
    error.restype = ctypes.c_char_p
    check.assertEqual(reader.get_max_tokens(), 256)
    check.assertFalse(reader.set_prompt("custom"))
    check.assertTrue(reader.set_prompt(None))
    check.assertEqual(reader.confidences().size, 0)
    reader.set_max_tokens(257)
    check.assertEqual(reader.recognize(IMAGE), "")
    check.assertIn(b"256", error(reader._ctx))
    reader.set_max_tokens(0)
    check.assertEqual(reader.recognize(IMAGE), EXPECTED)
    check.assertEqual(error(reader._ctx), b"")
    scores = reader.confidences()
    check.assertEqual(scores.shape, (6,))  # includes the original EOS decision
    check.assertTrue(np.all((scores > 0) & (scores <= 1)))
    mean = reader.mean_confidence
    check.assertAlmostEqual(mean, float(scores.mean(dtype=np.float64)), places=6)
    check.assertEqual(reader.recognize_gray(np.array([[np.nan]], dtype=np.float32)), "")
    check.assertIn(b"finite", error(reader._ctx))
    check.assertEqual(reader.confidences().size, 0)
    check.assertEqual(reader.mean_confidence, 0)
    del reader

    stage = dict(engine=14, model_a=path, min_confidence=0.01)
    def pipeline(*stages):
        return CrispOcrOrchestrator(router=False, stages=stages, **options)

    # A failed first stage must not leave the next one capped at a single token.
    orch = pipeline(dict(stage, vlm_max_tokens=1), stage)
    result = orch.run(IMAGE)
    review = orch.review_snapshot()
    check.assertEqual(result["text"].strip(), EXPECTED)
    check.assertEqual(review["selected_stage"], 2)
    check.assertEqual(review["engine"], "unified")
    check.assertTrue(review["accepted"])
    check.assertAlmostEqual(result["mean_confidence"], mean, places=5)
    np.testing.assert_allclose(orch.region_char_conf(0), scores, atol=1e-6, rtol=0)
    del orch
    with check.assertRaisesRegex(RuntimeError, "custom prompt"):
        pipeline(dict(stage, vlm_prompt="custom")).run(IMAGE)
    with tempfile.TemporaryDirectory() as temp:
        # Keep the cap unchanged so that only the model path forces a reload.
        first = dict(stage, vlm_max_tokens=1)
        missing = dict(first, model_a=str(Path(temp) / "missing.gguf"))
        with check.assertRaisesRegex(RuntimeError, "initialization failed"):
            pipeline(first, missing).run(IMAGE)
    return dict(model=model.name, text=EXPECTED, scores=scores.tolist(), mean=mean,
                selected_stage=review["selected_stage"], accepted=review["accepted"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    print(json.dumps(exercise(args.library, args.model), ensure_ascii=False))
