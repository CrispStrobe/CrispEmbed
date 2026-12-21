"""Replay a full Qwen3-VL prefill from the upstream Transformers graph on CPU."""
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

import gguf
from huggingface_hub import hf_hub_download

OUT = Path(os.environ["HEAVY_OUT"])
SOURCE = "Qwen/Qwen3-VL-2B-Instruct"
REV = "89644892e4d85e24eaac8bacfd4f463576704203"
PIN = "acb20ce2bc93007925ef5369e69b36441ca551b2"
IMAGE = "tests/regression/images/fox.png"
REF = OUT / "qwen3vl-fox.gguf"
REPO, STEM = "cstr/qwen3-vl-2b-crispembed-gguf", "qwen3-vl-2b"
if "--firered" in sys.argv:
    SOURCE = "FireRedTeam/FireRed-OCR"
    REV = "7bf5e9d91d3bb6bf91a3b6bc66d163096b696e50"
    PIN = "6b24bd0aeca967ba886df8ce9557e9ceabffc7fa"
    REPO, STEM = "cstr/firered-ocr-crispembed-GGUF", "firered-ocr"
    REF = OUT / "firered-fox.gguf"


def bake():
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    torch.set_num_threads(4)
    proc = AutoProcessor.from_pretrained(SOURCE, revision=REV, use_fast=False)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        SOURCE, revision=REV, dtype=torch.float32, attn_implementation="eager").eval()
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Read this text."}]}]
    if STEM == "firered-ocr":
        import ast
        import urllib.request
        url = ("https://raw.githubusercontent.com/FireRedTeam/FireRed-OCR/"
               "9a368c297c8e54ab3c4c66f403a5d3b4e792552c/conv_for_infer.py")
        with urllib.request.urlopen(url, timeout=30) as response:
            tree = ast.parse(response.read())
        messages[0]["content"][1]["text"] = next(
            ast.literal_eval(n.value) for n in ast.walk(tree)
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "PROMPT")
    prompt = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = proc(images=[Image.open(IMAGE).convert("RGB")], text=prompt, return_tensors="pt")
    ids = inputs.input_ids[0]
    taps = {"input_patches": inputs.pixel_values, "token_ids": ids}
    hooks = []

    def observe(key, layer):
        def save(_, args, value):
            if isinstance(value, tuple):
                value = value[0]
            taps[key] = value.detach().clone().squeeze(0)
        hooks.append(layer.register_forward_hook(save))

    visual = model.model.visual
    for i, block in enumerate(visual.blocks):
        observe(f"vis_layer_{i}", block)
    observe("vis_merger_output", visual.merger)
    layers = model.model.language_model.layers
    for i, layer in enumerate(layers):
        observe(f"llm_layer_{i}", layer)

        def before(_, args, idx=i):
            if idx <= 3:
                key = f"llm_post_ds_{idx-1}" if idx else "llm_embed"
                taps[key] = args[0][0].detach().clone()
        hooks.append(layer.register_forward_pre_hook(before))
    observe("llm_final_norm", model.model.language_model.norm)
    with torch.inference_mode():
        taps["last_logits"] = model(**inputs, logits_to_keep=1).logits[0, -1]
        for hook in hooks:
            hook.remove()
        output = model.generate(**inputs, max_new_tokens=48, do_sample=False)[0, len(ids):].tolist()
    report = dict(source=REV, weights=PIN, grid=inputs.image_grid_thw[0].tolist(), ids=ids.tolist(),
                  instruction=messages[0]["content"][1]["text"], visible=proc.decode(output, skip_special_tokens=True),
                  prompt=prompt, generated=output, text=proc.decode(output), eos=model.generation_config.eos_token_id)
    (OUT / "python.json").write_text(json.dumps(report, indent=1))
    writer = gguf.GGUFWriter(str(REF), "qwen3vl_ref")
    for name, value in taps.items():
        writer.add_tensor(name, value.float().numpy().copy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def variants(cache):
    if "--fresh" in sys.argv:
        from huggingface_hub import snapshot_download
        assert STEM == "firered-ocr"
        folder = snapshot_download(SOURCE, revision=REV, allow_patterns=[
            "*.safetensors", "*.json", "merges.txt", "chat_template.jinja"])
        target = Path(cache) / "firered-f16.gguf"
        sp.check_call([sys.executable, "models/convert-firered-ocr-to-gguf.py",
                       "--model", folder, "--output", target, "--fp16"])
        yield "fresh-f16", target, []
        return

    def download(q):
        return Path(hf_hub_download(REPO, f"{STEM}-{q}.gguf", revision=PIN, cache_dir=cache))

    full = download("f16")
    yield "f16", full, []
    controls = "--controls" in sys.argv
    if controls:
        original = {t.name: t for t in gguf.GGUFReader(full).tensors}
    for q in ["q8_0", "q4_k"]:
        base = download(q)
        yield q, base, []
        if controls:
            reader = gguf.GGUFReader(base)
            for label, prefixes in [
                ("pos", ("v.pos_embed.",)), ("ds", ("v.deepstack.",)),
                ("tower", ("v.blk.", "v.pos_embed.")), ("vision", ("v.",)),
                ("embed", ("l.embed_tokens.",)), ("both", ("v.", "l.embed_tokens.")),
            ]:
                target = Path(cache) / "control.gguf"
                writer = gguf.GGUFWriter(target, arch=reader.fields["general.architecture"].contents())
                for field in reader.fields.values():
                    if field.name.startswith("GGUF.") or field.name == "general.architecture":
                        continue
                    kind = field.types[0]
                    sub = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
                    writer.add_key_value(field.name, field.contents(), kind, sub_type=sub)
                promoted = []
                for t in reader.tensors:
                    if t.name.startswith(prefixes) and t.tensor_type.name.startswith("Q"):
                        promoted.append(t.name)
                        t = original[t.name]
                        assert t.tensor_type.name in ("F16", "F32")
                    writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
                assert promoted
                writer.write_header_to_file()
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
                writer.close()
                yield q + "-" + label, target, promoted
                target.unlink()
            del reader
        base.unlink()


def replay():
    sp.check_call([sys.executable, __file__, "bake", *sys.argv[1:]])
    gold = json.loads((OUT / "python.json").read_text())
    sp.check_call(["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release",
                   "-DGGML_NATIVE=OFF", "-DCRISPEMBED_NATIVE=OFF"])
    sp.check_call(["cmake", "--build", "build", "-j4", "--target", "test-qwen2vl-diff"])
    if "--fresh" in sys.argv:
        sp.check_call(["cmake", "--build", "build", "-j4", "--target", "crispembed-cli"])
    rows = {}
    cache = tempfile.TemporaryDirectory(dir=os.environ["HEAVY_SCRATCH"])
    for q, weights, promoted in variants(cache.name):
        proc = sp.run(["build/test-qwen2vl-diff", weights, REF, IMAGE, "--generate-native"],
                      env=dict(os.environ, CRISPEMBED_GRID=",".join(map(str, gold["grid"]))),
                      stdout=sp.PIPE, stderr=sp.STDOUT, text=True, errors="replace", timeout=900)
        (OUT / f"{q}.log").write_text(proc.stdout)
        found = re.search(r"gen tokens: ([0-9 ]+)", proc.stdout)
        tokens = list(map(int, found[1].split())) if found else []
        rows[q] = dict(rc=proc.returncode, tokens=tokens, exact=tokens == gold["generated"],
                       eos=bool(tokens and tokens[-1] == 151645),
                       bytes=Path(weights).stat().st_size, promoted=promoted)
        (OUT / "native.json").write_text(json.dumps(rows, indent=1))
        if "--fresh" in sys.argv:
            cli = sp.run(["build/crispembed", "-m", weights, "--ocr", IMAGE, "--ocr-prompt",
                          gold["instruction"], "--ocr-max-tokens", "48", "-t", "4"],
                         capture_output=True, text=True, errors="replace", timeout=600)
            (OUT / "cli.log").write_text(cli.stderr)
            rows[q].update(cli_rc=cli.returncode, cli_text=cli.stdout.strip(),
                           cli_exact=cli.stdout.strip() == gold["visible"].strip())
            (OUT / "native.json").write_text(json.dumps(rows, indent=1))
            assert not cli.returncode and rows[q]["cli_exact"] and rows[q]["exact"]
    cache.cleanup()
    assert all(not row["rc"] and row["tokens"] for row in rows.values())


if __name__ == "__main__":
    if sys.argv[1:2] == ["bake"]:
        bake()
    else:
        replay()
