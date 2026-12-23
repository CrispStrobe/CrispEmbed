"""Run Granite's original processor and multimodal model on the same RGB bytes as C++."""
import json
import os
from pathlib import Path
import re
import struct
import subprocess as sp
import sys
import tempfile

import gguf
from huggingface_hub import hf_hub_download

OUT = Path(os.environ["HEAVY_OUT"])
SOURCE = "ibm-granite/granite-vision-3.3-2b"
REV = "bf66a8244401a8e26d2ff429aa82df8550a289e5"
PIN = "64c137eab189a949d5cb759daec363fc43807938"
REF = OUT / "granite-anyres.gguf"
RGB = OUT / "fox.rgb"


def bake(image_path="tests/regression/images/fox.png", limit=48):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, LlavaNextForConditionalGeneration

    torch.set_num_threads(4)
    proc = AutoProcessor.from_pretrained(SOURCE, revision=REV, use_fast=True)
    image = Image.open(image_path).convert("RGB")
    RGB.write_bytes(struct.pack("<ii", *image.size) + image.tobytes())
    messages = [{"role": "user", "content": [{"type": "image"},
                 {"type": "text", "text": "Convert this image to text."}]}]
    prompt = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = proc(images=[image], text=prompt, return_tensors="pt")
    ids = inputs.input_ids[0]
    print(type(proc.image_processor).__name__, inputs.pixel_values.shape, ids.shape, flush=True)
    model = LlavaNextForConditionalGeneration.from_pretrained(
        SOURCE, revision=REV, dtype=torch.float32, attn_implementation="sdpa").eval()
    taps = {"prompt_ids": ids}

    def tiles(key, values):
        for i, t in enumerate(values):
            taps[f"tile_{i}_{key}"] = t.detach().clone()

    def vision(_, args, result):
        tiles("vis_patch_embed", result.hidden_states[0])
        for layer in (3, 7, 15, 26):
            tiles(f"vis_layer_{layer}", result.hidden_states[layer + 1])

    def language(_, args, kwargs):
        if "packed" not in taps:
            taps["packed"] = kwargs["inputs_embeds"][0, ids == model.config.image_token_index].detach().clone()

    def observe(key):
        def hook(_, args, value):
            if key not in taps:
                if isinstance(value, tuple):
                    value = value[0]
                taps[key] = value[0, -1].detach().clone()
        return hook

    tiles("pixels", inputs.pixel_values[0])
    model.model.vision_tower.register_forward_hook(vision)
    model.model.multi_modal_projector.register_forward_hook(lambda m, a, v: tiles("projector", v))
    model.model.language_model.register_forward_pre_hook(language, with_kwargs=True)
    for i, layer in enumerate(model.model.language_model.layers):
        layer.register_forward_hook(observe(f"llm_layer_{i}_out"))
    top = []

    def prediction(_, args, value):
        logits = value[0, -1].detach() / model.config.text_config.logits_scaling
        if not top:
            taps["prefill_logits"] = logits.clone()
        scores, indices = logits.topk(2)
        top.append([indices[0].item(), scores[0].item(), indices[1].item(), scores[1].item()])

    model.lm_head.register_forward_hook(prediction)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=limit, do_sample=False)[0, len(ids):]
    assert len(top) == len(output)
    taps["generated_ids"] = output
    assert taps["prefill_logits"].argmax().item() == output[0].item()
    report = dict(source=REV, weights=PIN, processor=type(proc.image_processor).__name__,
                  prompt=prompt, ids=ids.tolist(), generated=output.tolist(),
                  text=proc.decode(output), top=top, eos=model.generation_config.eos_token_id, taps=len(taps))
    (OUT / "python.json").write_text(json.dumps(report, indent=1))
    writer = gguf.GGUFWriter(str(REF), "granite_anyres_ref")
    for key, tensor in taps.items():
        writer.add_tensor(key, tensor.float().contiguous().numpy().copy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def replay():
    sp.check_call([sys.executable, __file__, "bake"])
    gold = json.loads((OUT / "python.json").read_bytes())
    sp.check_call(["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release",
                   "-DCMAKE_CXX_FLAGS=-DGRANITE_REFERENCE_TEST", "-DGGML_NATIVE=OFF", "-DCRISPEMBED_NATIVE=OFF"])
    sp.check_call(["cmake", "--build", "build", "-j4", "--target", "test-granite-vision-diff",
                   "crispembed-quantize", "test-granite-anyres"])
    sp.check_call(["build/test-granite-anyres"])
    rows = {}
    decoder = "--decoder" in sys.argv
    fresh = "--requant" in sys.argv or decoder
    recipes = {"current-q4": "q4_k", "protected-q4": "q4_k", "protected-q8": "q8_0"}
    if decoder:
        recipes = {"protected-attn": "q4_k", "protected-down": "q4_k", "protected-q6": "q6_k"}
    if fresh:
        original = hf_hub_download("cstr/granite-vision-crispembed-GGUF", "granite-vision-3.3-2b-f16.gguf",
                                   revision=PIN)
    for q in (list(recipes) if fresh else ["f16", "q8_0", "q4_k"]):
        with tempfile.TemporaryDirectory(dir=os.environ["HEAVY_SCRATCH"]) as scratch:
            if fresh:
                file = Path(scratch) / f"{q}.gguf"
                flags = ["--tensor-type", "vis.*=f16", "--tensor-type", "proj.*=f16"] if q.startswith("protected") else []
                if decoder and q != "protected-q6":
                    flags += ["--tensor-type", "llm.layer.*.attn.*=q8_0"]
                    if q == "protected-down":
                        flags += ["--tensor-type", "llm.layer.*.ffn.down.weight=q6_k"]
                    flags += ["--tensor-type", "llm.layer.39.*=q8_0"]
                sp.check_call(["build/crispembed-quantize", original, file, recipes[q], *flags])
            else:
                file = hf_hub_download("cstr/granite-vision-crispembed-GGUF", f"granite-vision-3.3-2b-{q}.gguf",
                                       revision=PIN, cache_dir=scratch)
            result = sp.run(["build/test-granite-vision-diff", file, REF, RGB], text=True,
                            env=dict(os.environ, CRISPEMBED_GRANITE_ANYRES="1"),
                            capture_output=True, timeout=1600, errors="replace")
            (OUT / f"{q}.log").write_text(result.stdout + "\n" + result.stderr)
            tokens = [int(x) for x in re.findall(r"^generated (\d+)$", result.stdout, re.M)]
            rows[q] = dict(rc=result.returncode, tokens=tokens, bytes=Path(file).stat().st_size,
                           exact=tokens == gold["generated"],
                           prompt_match="prompt_ids exact=1 " in result.stdout,
                           taps=result.stdout.count("C++ stage:"))
            (OUT / "native.json").write_text(json.dumps(rows, indent=1))
            if fresh:
                from collections import Counter
                inventory = Counter(t.tensor_type.name for t in gguf.GGUFReader(file).tensors)
                (OUT / f"{q}.types.json").write_text(json.dumps(dict(base=recipes[q], flags=flags,
                                                                      storage=inventory), indent=1))
            print(q, rows[q], flush=True)
    assert all(r["rc"] == 0 and r["exact"] and r["prompt_match"] and r["taps"] == gold["taps"]
               for r in rows.values())


if __name__ == "__main__":
    bake() if "bake" in sys.argv else replay()
