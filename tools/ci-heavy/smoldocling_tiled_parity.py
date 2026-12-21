"""CPU replay of the actual tiled DocTags pipeline. Run in heavy-cpu.yml."""
import json
import os
from pathlib import Path
import re
import subprocess as sp

import gguf
from huggingface_hub import hf_hub_download
from PIL import Image
import torch
from transformers import AutoProcessor, Idefics3ForConditionalGeneration

OUT = Path(os.environ["HEAVY_OUT"])
WORK = Path(os.environ["HEAVY_SCRATCH"])
MODEL = "docling-project/SmolDocling-256M-preview"
REV = "015d2764e7052ac745834ae1e303a9aad99ee1f0"
WEIGHTS = "24e36e26ee3a898465861cb2f0b54e2302a8ad9a"
IMAGE = "tests/regression/images/fox.png"


@torch.inference_mode()
def bake():
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV, use_fast=False)
    model = Idefics3ForConditionalGeneration.from_pretrained(
        MODEL, revision=REV, torch_dtype=torch.float32, attn_implementation="eager").eval()
    messages = [{"role": "user", "content": [{"type": "image"},
                 {"type": "text", "text": "Convert this page to docling."}]}]
    prompt = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    batch = proc(text=prompt, images=[Image.open(IMAGE).convert("RGB")], return_tensors="pt")
    ids = batch.input_ids[0].tolist()
    captures = {"pixels": batch.pixel_values[0]}
    hooks = []
    for name, module in [("vision", model.model.vision_model.post_layernorm),
                         ("connector", model.model.connector)]:
        def tap(module, args, output, key=name):
            captures[key] = output.detach()
        hooks.append(module.register_forward_hook(tap))
    logits = model(**batch).logits[0, -1]
    for hook in hooks:
        hook.remove()
    generated = model.generate(**batch, do_sample=False, max_new_tokens=128)[0, len(ids):].tolist()
    writer = gguf.GGUFWriter(str(OUT / "tiled.gguf"), "smoldocling-ref")
    for key, tensor in captures.items():
        for i, tile in enumerate(tensor):
            writer.add_tensor(f"{key}_{i}", tile.float().contiguous().numpy().reshape(-1))
    writer.add_tensor("logits", logits.float().contiguous().numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    report = dict(source=REV, weights=WEIGHTS, image=IMAGE, prompt=prompt, ids=ids,
                  generated=generated, text=proc.decode(generated), tiles=len(captures["pixels"]),
                  eos=model.generation_config.eos_token_id)
    (OUT / "python.json").write_text(json.dumps(report, indent=1))
    print(report["text"], flush=True)
    return report


# Instrument only the disposable CI checkout, never the release library.
def build():
    source = Path("src/smoldocling_ocr.cpp")
    original = source.read_text()
    code = '#include "crispembed_diff.h"\n' + original
    for anchor, extra in [
        ("    int seq_per_img = 0;", r"""
    crispembed_diff::Ref reference;
    if (!reference.load(getenv("TILED_REF"))) std::abort();
    auto compare = [&](std::string key, const float * data, size_t count, int width) {
        auto r = reference.compare(key, data, count, width);
        fprintf(stderr, "TAP %s %d %.9g %.9g\n", key.c_str(), int(r.found), r.cos_min, r.max_abs);
    };"""),
        ("        sd_connector(ctx, vis_features.data(), n_vis_tokens, conn.data(), &n_conn);", """
        compare("pixels_" + std::to_string(i), prep.images[i].data(), prep.images[i].size(), img_size*img_size);
        compare("vision_" + std::to_string(i), vis_features.data(), n_vis_tokens*ctx->vis_dim, ctx->vis_dim);
        compare("connector_" + std::to_string(i), conn.data(), n_conn*D, D);"""),
        ("    // Greedy decode\n    ctx->output_text.clear();", """
    compare("logits", logits.data(), logits.size(), ctx->vocab_size);"""),
        ("        if (best_id == eos_id || best_id == eou_id) break;", None),
    ]:
        assert code.count(anchor) == 1, anchor
        replacement = anchor + extra if extra else '        fprintf(stderr, "NEXT %d\\n", best_id);\n' + anchor
        code = code.replace(anchor, replacement)
    try:
        source.write_text(code)
        sp.check_call(["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release",
                       "-DGGML_NATIVE=OFF", "-DCRISPEMBED_NATIVE=OFF"])
        sp.check_call(["cmake", "--build", "build", "-j4", "--target", "crispembed-cli"])
    finally:
        source.write_text(original)


def main():
    torch.set_num_threads(4)
    gold = bake()
    build()
    results = {}
    for q in ["f16", "q8_0", "q4_k"]:
        model = hf_hub_download("cstr/smoldocling-GGUF", f"smoldocling-{q}.gguf", revision=WEIGHTS)
        ids = WORK / f"{q}.ids"
        proc = sp.run(["build/crispembed", "-m", model, "--ocr", IMAGE, "--ocr-max-tokens", "128"],
                      env=dict(os.environ, TILED_REF=str(OUT / "tiled.gguf"), SMOLDOCLING_DEBUG_PROMPT=str(ids)),
                      capture_output=True, text=True, errors="replace", timeout=600)
        (OUT / f"{q}.log").write_text(proc.stderr)
        taps = {k: [int(f), float(c), float(m)] for k, f, c, m in
                re.findall(r"^TAP (\S+) (\d) (\S+) (\S+)", proc.stderr, re.M)}
        tokens = list(map(int, re.findall(r"^NEXT (\d+)", proc.stderr, re.M)))
        prompt = list(map(int, ids.read_text().split())) if ids.exists() else []
        results[q] = dict(taps=taps, tokens=tokens, text=proc.stdout, rc=proc.returncode,
                          prompt=prompt, prompt_match=prompt == gold["ids"], exact=tokens == gold["generated"])
        (OUT / "native.json").write_text(json.dumps(results, indent=1))
    for row in results.values():
        assert row["rc"] == 0 and row["tokens"] and row["prompt_match"]
        assert len(row["taps"]) == 3 * gold["tiles"] + 1 and all(t[0] for t in row["taps"].values())


if __name__ == "__main__":
    main()
