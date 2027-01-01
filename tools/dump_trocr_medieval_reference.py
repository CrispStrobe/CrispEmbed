#!/usr/bin/env python3
"""Dump medieval TrOCR intermediates from the real HuggingFace implementation.

Loads a medieval-data/trocr-medieval-* checkpoint with transformers
(VisionEncoderDecoderModel + TrOCRProcessor) and records every native runtime
stage through forward hooks:

  input_image                  processor pixel_values [3,384,384]
  enc_embed                    ViTEmbeddings output (cls + patches + pos)
  enc_layer_{i}                each ViTLayer output
  enc_output                   post-layernorm encoder hidden state
  cross_k_{i}, cross_v_{i}     decoder cross-attention K/V projections
  step{s}_logits               decoder logits at greedy step s
  step{s}_dec{i}               decoder layer i output at step s

Decoding is the real upstream greedy generation (reportlab `model.generate`
with num_beams=1, do_sample=False, use_cache=True) and is cross-checked against
a manual cached loop that mirrors the runtime's no-repeat-trigram greedy rule.

Usage:
  python tools/dump_trocr_medieval_reference.py \
      --model-dir /path/to/trocr-medieval-print \
      --image tests/data/.../line.png \
      --output ref.gguf
"""

import argparse
import json
from pathlib import Path

import numpy as np


def _as_tensor(out):
    if isinstance(out, (tuple, list)):
        out = out[0]
    if hasattr(out, "last_hidden_state"):
        out = out.last_hidden_state
    return out


def select_next_token(logits, tokens, no_repeat_ngram=3, eos=2, pad=1):
    """Mirror src/math_ocr.cpp run_decoder_graph greedy + trigram ban."""
    banned = set()
    k = no_repeat_ngram - 1
    n = len(tokens)
    if no_repeat_ngram > 1 and n >= k and k > 0:
        for i in range(0, n - k):
            if all(tokens[i + j] == tokens[n - k + j] for j in range(k)):
                banned.add(tokens[i + k])
    best = -1
    best_s = -1e30
    logits = logits.astype(np.float32)
    for v in range(len(logits)):
        if v in banned:
            continue
        if logits[v] > best_s:
            best_s = float(logits[v])
            best = v
    return best


def load_model(model_dir):
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    torch.set_num_threads(4)
    model = VisionEncoderDecoderModel.from_pretrained(str(model_dir), local_files_only=True).eval()
    proc = TrOCRProcessor.from_pretrained(str(model_dir), local_files_only=True)
    return model, proc


def run_reference(model, proc, image_path, max_steps=64, no_repeat_ngram=0):
    import torch
    from PIL import Image
    img = Image.open(image_path).convert("RGB")
    pv = proc(images=img, return_tensors="pt").pixel_values

    stages = {}
    handles = []

    def hook_tensor(name, squeeze_batch=True):
        def fn(_m, _i, out):
            t = _as_tensor(out).detach().cpu().float()
            if squeeze_batch and t.ndim >= 2 and t.shape[0] == 1:
                t = t[0]
            stages[name] = np.ascontiguousarray(t.numpy(), dtype=np.float32)

        return fn

    handles.append(model.encoder.embeddings.register_forward_hook(hook_tensor("enc_embed")))
    n_enc_layers = len(model.encoder.encoder.layer)
    for i, layer in enumerate(model.encoder.encoder.layer):
        handles.append(layer.register_forward_hook(hook_tensor(f"enc_layer_{i}")))
    handles.append(model.encoder.layernorm.register_forward_hook(hook_tensor("enc_output")))

    with torch.no_grad():
        enc_out = model.encoder(pixel_values=pv).last_hidden_state
    for h in handles:
        h.remove()

    stages["input_image"] = np.ascontiguousarray(pv[0].numpy(), dtype=np.float32)

    dec_layers = model.decoder.model.decoder.layers
    n_dec_layers = len(dec_layers)
    tokens = [int(model.config.decoder_start_token_id)]
    start_tok = tokens[0]
    eos = int(model.config.eos_token_id)
    pad = int(model.config.pad_token_id)

    past = None
    step_logits = []
    step_layers = []
    cross = {}

    for step in range(max_steps):
        cur_layers = [None] * n_dec_layers

        def make_layer_hook(idx):
            def fn(_m, _i, out):
                t = _as_tensor(out).detach().cpu().float()
                if t.ndim == 3:
                    t = t[0, -1]
                elif t.ndim == 2:
                    t = t[-1]
                cur_layers[idx] = np.ascontiguousarray(t.numpy(), dtype=np.float32)

            return fn

        def make_cross_hook(name):
            def fn(_m, _i, out):
                if name not in cross:
                    t = out.detach().cpu().float()
                    if t.ndim == 3:
                        t = t[0]
                    cross[name] = np.ascontiguousarray(t.numpy(), dtype=np.float32)

            return fn

        lh = [layer.register_forward_hook(make_layer_hook(i)) for i, layer in enumerate(dec_layers)]
        ch = []
        if step == 0:
            for i, layer in enumerate(dec_layers):
                ch.append(layer.encoder_attn.k_proj.register_forward_hook(make_cross_hook(f"cross_k_{i}")))
                ch.append(layer.encoder_attn.v_proj.register_forward_hook(make_cross_hook(f"cross_v_{i}")))

        with torch.no_grad():
            out = model.decoder(
                input_ids=torch.tensor([[tokens[-1]]], dtype=torch.long),
                encoder_hidden_states=enc_out,
                encoder_attention_mask=torch.ones(1, enc_out.shape[1], dtype=torch.long),
                past_key_values=past,
                use_cache=True,
            )
        past = out.past_key_values
        logits = out.logits[0, -1].detach().cpu().float().numpy()
        for h in lh + ch:
            h.remove()

        step_logits.append(np.ascontiguousarray(logits, dtype=np.float32))
        step_layers.append(cur_layers)

        best = select_next_token(logits, tokens, no_repeat_ngram=no_repeat_ngram, eos=eos, pad=pad)
        if best == eos or best == pad:
            break
        tokens.append(int(best))

    # Cross-check against the real HF generate() greedy path (this is what the
    # model card usage calls). generation_config.json has no beam settings, so
    # generate defaults to greedy.
    with torch.no_grad():
        gen = model.generate(pv, num_beams=1, do_sample=False, use_cache=True, max_new_tokens=max_steps)
    gen_ids = gen[0].tolist()
    gen_trim = list(gen_ids)
    while gen_trim and gen_trim[-1] in (eos, pad):
        gen_trim.pop()
    if gen_trim != tokens:
        raise SystemExit(
            f"cached reference greedy {tokens} != HF generate {gen_trim} (no_repeat_ngram={no_repeat_ngram})"
        )
    decoded = proc.batch_decode(gen, skip_special_tokens=True)[0]

    for i in range(n_enc_layers):
        stages.setdefault(f"enc_layer_{i}", None)
    stages.update(cross)
    for s, layers in enumerate(step_layers):
        for i, arr in enumerate(layers):
            if arr is None:
                raise SystemExit(f"decoder layer {i} at step {s} was not captured")
            stages[f"step{s}_dec{i}"] = arr
        stages[f"step{s}_logits"] = step_logits[s]

    return stages, decoded, tokens, int(enc_out.shape[1]), int(gen.shape[1])


def write_archive(output, stages, decoded, tokens, cfg, n_enc_tokens, dims):
    import gguf

    writer = gguf.GGUFWriter(str(output), arch="trocr-reference")
    writer.add_string("general.source", dims["model_dir_name"])
    writer.add_string("general.license", "MIT")
    writer.add_string("trocr.decoded", decoded)
    writer.add_string("trocr.tokens", ",".join(str(t) for t in tokens))
    writer.add_uint32("trocr.steps", len([k for k in stages if k.startswith("step") and k.endswith("_logits")]))
    writer.add_uint32("trocr.encoder_layers", int(cfg["encoder"]["num_hidden_layers"]))
    writer.add_uint32("trocr.decoder_layers", int(cfg["decoder"]["decoder_layers"]))
    writer.add_uint32("trocr.image_size", int(cfg["encoder"]["image_size"]))
    writer.add_uint32("trocr.enc_tokens", n_enc_tokens)

    n_enc = int(cfg["encoder"]["num_hidden_layers"])
    n_dec = int(cfg["decoder"]["decoder_layers"])
    order = ["input_image", "enc_embed"]
    order += [f"enc_layer_{i}" for i in range(n_enc)]
    order += ["enc_output"]
    order += [f"cross_k_{i}" for i in range(n_dec)]
    order += [f"cross_v_{i}" for i in range(n_dec)]
    n_steps = len([k for k in stages if k.startswith("step") and k.endswith("_logits")])
    for s in range(n_steps):
        order.append(f"step{s}_logits")
        order += [f"step{s}_dec{i}" for i in range(n_dec)]
    for name in order:
        writer.add_tensor(name, stages[name], raw_dtype=gguf.GGMLQuantizationType.F32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {output}; stages={len(order)}; tokens={len(tokens)}; decoded={decoded!r}; start={tokens[0]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--image", action="append", required=True, help="line image (repeatable with --output-dir)")
    ap.add_argument("--output")
    ap.add_argument("--output-dir", help="write <image-stem>.gguf per --image instead of one --output")
    ap.add_argument("--no-repeat-ngram", type=int, default=0,
                    help="trigram ban for the manual greedy loop (default 0 = HF generate default)")
    ap.add_argument("--max-steps", type=int, default=64)
    args = ap.parse_args()
    if bool(args.output) == bool(args.output_dir):
        ap.error("pass exactly one of --output or --output-dir")
    if args.output_dir and len(args.image) < 1:
        ap.error("--output-dir needs at least one --image")

    model_dir = Path(args.model_dir)
    cfg = json.loads((model_dir / "config.json").read_text())
    model, proc = load_model(model_dir)
    outputs = [Path(args.output)] if args.output else [Path(args.output_dir) / (Path(im).stem + ".gguf") for im in args.image]
    for image, out in zip(args.image, outputs):
        stages, decoded, tokens, n_enc_tokens, steps = run_reference(
            model, proc, image, max_steps=args.max_steps, no_repeat_ngram=args.no_repeat_ngram
        )
        write_archive(out, stages, decoded, tokens, cfg, n_enc_tokens, {"model_dir_name": model_dir.name})


if __name__ == "__main__":
    main()
