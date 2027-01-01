import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import gguf
import numpy as np
from safetensors.numpy import save_file


MODULE = runpy.run_path(str(Path(__file__).resolve().parents[1] / "models/convert-byt5-to-gguf.py"))
NATIVE_BIN = os.environ.get("CRISPEMBED_BYT5_TEST_BIN")
BASELINE_BIN = os.environ.get("BYT5_BASELINE_TEST_BIN")


class ByT5ConverterTest(unittest.TestCase):
    def setUp(self):
        self.config = {
            "model_type": "t5", "tokenizer_class": "ByT5Tokenizer", "is_encoder_decoder": True,
            "tie_word_embeddings": False, "scale_decoder_outputs": False,
            "feed_forward_proj": "gated-gelu", "layer_norm_epsilon": 1e-6,
            "pad_token_id": 0, "eos_token_id": 1, "decoder_start_token_id": 0,
            "num_layers": 2, "num_decoder_layers": 1, "d_model": 12, "d_ff": 19,
            "d_kv": 4, "num_heads": 2, "vocab_size": 384,
            "relative_attention_num_buckets": 32, "relative_attention_max_distance": 128,
        }

    def weights(self):
        specs = list(MODULE["expected_tensors"](self.config))
        arrays = {}
        for i, (source, _, shape) in enumerate(specs):
            arrays[source] = np.full(shape, (i + 1) / 100, dtype=np.float32)
        return specs, arrays

    def test_round_trip_keeps_independent_encoder_decoder_and_head(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            (path / "config.json").write_text(json.dumps(self.config))
            specs, arrays = self.weights()
            save_file(arrays, path / "model.safetensors")
            for half in (False, True):
                output = path / f"model-{half}.gguf"
                MODULE["convert"](path, output, fp16=half)
                reader = gguf.GGUFReader(output)
                tensors = {tensor.name: tensor for tensor in reader.tensors}
                self.assertEqual(len(tensors), len(specs))
                for source, target, _ in specs:
                    original = arrays[source]
                    dtype = np.float16 if (half and original.ndim == 2 and
                                           not target.endswith(".relative_position_embedding.weight")) else np.float32
                    self.assertEqual(tensors[target].data.dtype, dtype)
                    np.testing.assert_array_equal(tensors[target].data, original.astype(dtype))
                self.assertFalse(np.array_equal(tensors["enc_emb.weight"].data, tensors["dec_emb.weight"].data))
                self.assertFalse(np.array_equal(tensors["dec_emb.weight"].data, tensors["lm_head.weight"].data))

    def test_refuses_missing_decoder_embedding(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            (path / "config.json").write_text(json.dumps(self.config))
            _, arrays = self.weights()
            del arrays["decoder.embed_tokens.weight"]
            save_file(arrays, path / "model.safetensors")
            output = path / "incomplete.gguf"
            with self.assertRaisesRegex(ValueError, "missing=.*decoder.embed_tokens"):
                MODULE["convert"](path, output)
            self.assertFalse(output.exists())

    def test_refuses_tied_profile_and_wrong_shape(self):
        with self.assertRaisesRegex(ValueError, "tie_word_embeddings"):
            list(MODULE["expected_tensors"](self.config | {"tie_word_embeddings": True}))
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            (path / "config.json").write_text(json.dumps(self.config))
            _, arrays = self.weights()
            arrays["lm_head.weight"] = arrays["lm_head.weight"][:-1]
            save_file(arrays, path / "model.safetensors")
            with self.assertRaisesRegex(ValueError, "lm_head.weight must have shape"):
                MODULE["convert"](path, path / "invalid.gguf")

    @unittest.skipUnless(NATIVE_BIN, "requires the native ByT5 CLI, probe and quantizer")
    def test_native_tensor_aliases_and_quantizer(self):
        build = Path(NATIVE_BIN).resolve()
        config = self.config | {"num_decoder_layers": 2, "d_model": 64, "d_ff": 64, "d_kv": 16}
        rng = np.random.default_rng(42)
        specs = list(MODULE["expected_tensors"](config))
        arrays = {
            key: np.ones(shape, dtype=np.float32) if len(shape) == 1 else
            rng.normal(0, 0.02, size=shape).astype(np.float32)
            for key, _, shape in specs
        }
        # With small residual projections, these two embedding directions
        # give a stable greedy path from the start token to 'a' and then EOS.
        byte_a = ord("a") + 3
        arrays["decoder.embed_tokens.weight"][0] = 0
        arrays["decoder.embed_tokens.weight"][0, 0] = 1
        arrays["decoder.embed_tokens.weight"][byte_a] = 0
        arrays["decoder.embed_tokens.weight"][byte_a, 1] = 1
        arrays["lm_head.weight"].fill(0)
        arrays["lm_head.weight"][byte_a, 0] = 1
        arrays["lm_head.weight"][1, 1] = 1

        def legacy_tensors(config):
            for source, target, shape in MODULE["expected_tensors"](config):
                target = target.replace(".relative_position_embedding.", ".rel_bias.")
                if target.startswith("dec."):
                    target = target.replace(".mlp.", ".mlp.dense.")
                yield source, target, shape

        def run(binary, *args, binaries=build):
            output = subprocess.run([binaries / binary, *args], capture_output=True, timeout=30)
            self.assertEqual(output.returncode, 0, output.stderr.decode(errors="replace"))
            return output.stdout

        def compare_taps(expected, actual):
            for tap in ("inputs.i32", "encoder.f32", "step0.f32", "generated.i32", "output.txt"):
                self.assertEqual((expected / tap).read_bytes(), (actual / tap).read_bytes(), tap)

        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            (path / "config.json").write_text(json.dumps(config))
            save_file(arrays, path / "model.safetensors")
            canonical, legacy, quantized = [path / f"{name}.gguf" for name in ("current", "legacy", "q8")]
            convert = MODULE["convert"]
            convert(path, canonical)
            with patch.dict(convert.__globals__, {"expected_tensors": legacy_tensors}):
                convert(path, legacy)
            run("crispembed-quantize", canonical, quantized, "q8_0")
            tensors = {tensor.name: tensor for tensor in gguf.GGUFReader(quantized).tensors}
            for source, target, _ in specs:
                if target.endswith(".relative_position_embedding.weight"):
                    self.assertEqual(tensors[target].tensor_type, gguf.GGMLQuantizationType.F32)
                    self.assertEqual(tensors[target].data.tobytes(), arrays[source].tobytes())
                if target.startswith("dec.") and ".mlp." in target:
                    self.assertEqual(tensors[target].tensor_type, gguf.GGMLQuantizationType.Q8_0)

            input_path = path / "input.txt"
            input_path.write_text("aīam ſuã", encoding="utf-8")
            for model in (canonical, legacy, quantized):
                self.assertEqual(run("crispembed-byt5", model, input_path), b"a")
            for model in (canonical, legacy):
                run("test-byt5-diff", model, input_path, path / model.stem, "2")
            compare_taps(path / legacy.stem, path / canonical.stem)

            if BASELINE_BIN:
                baseline = Path(BASELINE_BIN).resolve()
                for case, data in enumerate((b"", input_path.read_bytes(), b"a" * 511)):
                    input_path.write_bytes(data)
                    for model in (canonical, quantized):
                        expected = path / f"baseline-{model.stem}-{case}"
                        actual = path / f"candidate-{model.stem}-{case}"
                        run("test-byt5-diff", model, input_path, expected, "2", binaries=baseline)
                        run("test-byt5-diff", model, input_path, actual, "2")
                        compare_taps(expected, actual)


if __name__ == "__main__":
    unittest.main()
