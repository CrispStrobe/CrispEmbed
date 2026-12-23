"""GLM OCR upstream CPU vision and independent 5-token decoder controls."""
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile

import gguf
from huggingface_hub import hf_hub_download

OUT = Path(os.environ["HEAVY_OUT"])
REF = OUT / "glm-gradient.gguf"


def bake():
    import numpy as np
    import torch
    from transformers import GlmOcrForConditionalGeneration

    torch.set_num_threads(4)
    model = GlmOcrForConditionalGeneration.from_pretrained(
        "zai-org/GLM-OCR", revision="2e85a62840ccac27daa451df36c736c4636b8628",
        dtype=torch.float32, attn_implementation="eager").eval()
    v = model.config.vision_config
    size, p, m = v.image_size, v.patch_size, v.spatial_merge_size
    n = size // p
    values = np.arange(size**2, dtype=np.float32).reshape(size, size) / np.float32(size**2)
    mean = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
    pixels = (values - mean[:, None, None]) / std[:, None, None]
    frames = np.stack([pixels] * v.temporal_patch_size)
    patches = frames.reshape(-1, n, p, n, p).transpose(1, 3, 0, 2, 4).reshape(n*n, -1)
    blocks = np.arange(n*n).reshape(n//m, m, n//m, m).transpose(0, 2, 1, 3).flatten()
    inv = np.argsort(blocks)
    taps = {}

    def observe(layer, key):
        def save(_, args, value):
            if isinstance(value, tuple):
                value = value[0]
            x = value.detach().clone().squeeze(0)
            taps[key] = x[inv] if key.startswith("vis_") else x
        layer.register_forward_hook(save)

    vis = model.model.visual
    observe(vis.patch_embed, "vis_patch_embed")
    for i, block in enumerate(vis.blocks):
        observe(block, f"vis_layer_{i}")
    observe(vis.post_layernorm, "vis_post_norm")
    llm = model.model.language_model
    observe(llm.embed_tokens, "llm_embed")
    for i, block in enumerate(llm.layers):
        observe(block, f"llm_layer_{i}")
    with torch.inference_mode():
        image = vis(hidden_states=torch.from_numpy(patches[blocks]), grid_thw=torch.tensor([[1, n, n]]))
        taps["vis_merger_output"] = image.pooler_output
        text = llm(input_ids=torch.tensor([[1, 100, 200, 300, 400]]), use_cache=False)
        taps["logits"] = model.lm_head(text.last_hidden_state)[0]
    writer = gguf.GGUFWriter(str(REF), "glm_ref")
    for name, value in taps.items():
        writer.add_tensor(name, value.float().numpy().copy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def replay():
    sp.check_call([sys.executable, __file__, "bake"])
    sp.check_call(["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release",
                   "-DGGML_NATIVE=OFF", "-DCRISPEMBED_NATIVE=OFF"])
    sp.check_call(["cmake", "--build", "build", "-j4", "--target", "test-glm-ocr-diff"])
    for q in ["f16", "q8_0", "q4_k"]:
        with tempfile.TemporaryDirectory(dir=os.environ["HEAVY_SCRATCH"]) as cache:
            path = hf_hub_download("cstr/glm-ocr-crispembed-GGUF", f"glm-ocr-{q}.gguf",
                                   revision="0df19adef6735c2b3fb8daa9ef1744e357e35b65", cache_dir=cache)
            with (OUT / f"{q}.log").open("w") as log:
                sp.check_call(["build/test-glm-ocr-diff", path, REF], stdout=log, stderr=sp.STDOUT)


if __name__ == "__main__":
    bake() if sys.argv[1:] == ["bake"] else replay()
