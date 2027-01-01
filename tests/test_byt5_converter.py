import json
from pathlib import Path
import runpy
import tempfile
import unittest

import gguf
import numpy as np
from safetensors.numpy import save_file


MODULE = runpy.run_path(str(Path(__file__).resolve().parents[1] / "models/convert-byt5-to-gguf.py"))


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


if __name__ == "__main__":
    unittest.main()
