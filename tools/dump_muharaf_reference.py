#!/usr/bin/env python3
"""Dump Muharaf CNN-Transformer-CTC PyTorch intermediates as a crispembed-diff archive.

The captures come from running the real published checkpoint
(``models/ctc_backbone/model.pt``) through the upstream
``submission_code.torch_models.CNNTransformerCTC`` with PyTorch forward hooks /
activation wrappers; nothing is reimplemented in NumPy.  The input canvas is
the upstream ``preprocess_image(ImageConfig(target_height=96, grayscale=True,
normalize=True))`` output (PIL L convert, aspect-preserving BILINEAR resize to
height 96, pixels / 255.0).  The ``muharaf.decoded`` metadata is the upstream
``recognise_line`` greedy CTC text.

Usage:
  python tools/dump_muharaf_reference.py \
      --checkpoint models/ctc_backbone/model.pt \
      --repo-dir . \
      --image line.png --output muharaf-ref.gguf [--label "ground truth"]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


def load_upstream(repo_dir):
    repo = str(Path(repo_dir).resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from submission_code.torch_models import load_ctc_backbone, recognise_line
    from submission_code.ocr_helpers import ImageConfig, preprocess_image

    return load_ctc_backbone, recognise_line, ImageConfig, preprocess_image


def capture(model, tensor, stages):
    """Run the real model with hooks and fill ``stages`` (numpy arrays)."""
    from PIL import Image

    caps = {}

    def hook(name, fn):
        def _h(_module, _inp, out):
            caps[name] = fn(out)
        return _h

    def pre_hook(name, fn):
        def _h(_module, inp):
            caps[name] = fn(inp)
        return _h

    handles = []
    fe = model.frontend
    # stem conv blocks: GELU and MaxPool outputs.
    for idx, name in ((2, "stem0"), (6, "stem1"), (10, "stem2"), (13, "stem3")):
        handles.append(fe[idx].register_forward_hook(hook(name, lambda t: t.detach().cpu().numpy()[0])))
    for idx, name in ((3, "stem0_pool"), (7, "stem1_pool")):
        handles.append(fe[idx].register_forward_hook(hook(name, lambda t: t.detach().cpu().numpy()[0])))

    # Height attention pool: score (before softmax) and pooled sequence.
    handles.append(model.height_attention.score.register_forward_hook(
        hook("ha_score", lambda t: t.detach().cpu().numpy()[0, 0])))
    handles.append(model.height_attention.register_forward_hook(
        hook("pooled", lambda t: t.detach().cpu().permute(0, 2, 1).contiguous().numpy()[0])))

    handles.append(model.projection.register_forward_hook(hook("proj", lambda t: t.detach().cpu().numpy()[0])))
    handles.append(model.position_encoding.register_forward_hook(
        hook("pos_add", lambda t: t.detach().cpu().numpy()[0])))

    for i, layer in enumerate(model.encoder.layers):
        p = f"l{i}_"
        # layer input x (for the attention residual)
        handles.append(layer.register_forward_pre_hook(
            pre_hook(p + "_in", lambda inp: inp[0].detach().cpu().numpy()[0])))
        handles.append(layer.norm1.register_forward_hook(
            hook(p + "norm1", lambda t: t.detach().cpu().numpy()[0])))
        handles.append(layer.self_attn.register_forward_hook(
            hook(p + "attn_out", lambda t: (t[0] if isinstance(t, tuple) else t).detach().cpu().numpy()[0])))
        handles.append(layer.norm2.register_forward_hook(
            hook(p + "norm2", lambda t: t.detach().cpu().numpy()[0])))
        handles.append(layer.linear1.register_forward_hook(
            hook(p + "linear1", lambda t: t.detach().cpu().numpy()[0])))
        handles.append(layer.linear2.register_forward_hook(
            hook(p + "ffn_linear", lambda t: t.detach().cpu().numpy()[0])))
        handles.append(layer.register_forward_hook(
            hook(p + "out", lambda t: t.detach().cpu().numpy()[0])))
        # Wrap the layer's real GELU activation to capture ffn_gelu exactly.
        orig_activation = layer.activation

        def make_activation(orig, key):
            def wrapped(x):
                y = orig(x)
                caps[key] = y.detach().cpu().numpy()[0]
                return y
            return wrapped

        layer.activation = make_activation(orig_activation, p + "ffn_gelu")

    handles.append(model.norm.register_forward_hook(hook("final_norm", lambda t: t.detach().cpu().numpy()[0])))

    with torch.no_grad():
        out = model(tensor)  # (T, 1, num_classes)
    for h in handles:
        h.remove()

    # Exact qkv projection of the real MultiheadAttention parameters on the
    # real norm1 output (the q=k=v path of _in_projection_packed: F.linear of
    # one packed [3*E, E] weight).
    for i, layer in enumerate(model.encoder.layers):
        p = f"l{i}_"
        norm1 = torch.from_numpy(caps[p + "norm1"][None, :, :])
        w = layer.self_attn.in_proj_weight.detach()
        b = layer.self_attn.in_proj_bias.detach()
        qkv = F.linear(norm1, w, b).numpy()[0]
        caps[p + "qkv"] = qkv
        attn_resid = caps[p + "_in"] + caps[p + "attn_out"]
        caps[p + "attn_resid"] = attn_resid.astype(np.float32)

    ha_score = caps["ha_score"]  # (Hf, Wf) numpy of [1,1,Hf,Wf]
    weights = torch.softmax(torch.from_numpy(ha_score)[None, None, :, :], dim=2).numpy()[0, 0]
    caps["ha_weights"] = weights.astype(np.float32)

    stages["input_image"] = tensor[0, 0].detach().cpu().numpy().astype(np.float32)
    for key, value in caps.items():
        if key.startswith("l") and (key.endswith("_in") or key.endswith("_attn_out") or key.endswith("_linear1")):
            continue
        stages[key] = np.ascontiguousarray(value, dtype=np.float32)
    logits = out[:, 0, :].detach().cpu().numpy().astype(np.float32)
    stages["logits"] = np.ascontiguousarray(logits)
    return logits


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="models/ctc_backbone/model.pt")
    ap.add_argument("--repo-dir", help="Upstream repo root containing submission_code/ (default: checkpoint/../../..)")
    ap.add_argument("--image", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--label", help="optional ground-truth text stored as muharaf.label")
    args = ap.parse_args()

    from PIL import Image

    repo_dir = Path(args.repo_dir) if args.repo_dir else Path(args.checkpoint).resolve().parents[2]
    load_ctc_backbone, recognise_line, ImageConfig, preprocess_image = load_upstream(repo_dir)
    torch.set_num_threads(1)
    model, charset, cfg = load_ctc_backbone(args.checkpoint, device=torch.device("cpu"))
    image = Image.open(args.image)
    arr = preprocess_image(image, ImageConfig(target_height=int(cfg.get("image_height", 96)),
                                              grayscale=True, normalize=True))
    tensor = torch.tensor(arr, dtype=torch.float32)[None, None, :, :]
    stages = {}
    logits = capture(model, tensor, stages)
    decoded = recognise_line(model, charset, image)

    steps, num_classes = logits.shape
    width = int(arr.shape[1])
    # Greedy confidence on the real logits (softmax peak per emitted token).
    probs = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
    best = logits.argmax(-1)
    conf = []
    prev = 0
    for k in range(steps):
        tid = int(best[k])
        if tid != 0 and tid != prev:
            conf.append(float(probs[k, tid]))
        elif tid != 0 and conf:
            conf[-1] = max(conf[-1], float(probs[k, tid]))
        prev = tid
    confidence = float(np.mean(conf)) if conf else 0.0

    import gguf
    writer = gguf.GGUFWriter(args.output, arch="muharaf-reference")
    writer.add_string("general.source", "sdkv2/muharaf-arabic-ocr")
    writer.add_string("general.license", "mit")
    writer.add_string("muharaf.decoded", decoded)
    writer.add_string("muharaf.visual", decoded)
    writer.add_float32("muharaf.confidence", confidence)
    writer.add_uint32("muharaf.steps", steps)
    writer.add_uint32("muharaf.input_width", width)
    writer.add_uint32("muharaf.input_height", int(arr.shape[0]))
    writer.add_uint32("muharaf.num_layers", len(model.encoder.layers))
    writer.add_uint32("muharaf.num_classes", num_classes)
    if args.label:
        writer.add_string("muharaf.label", args.label)
    for name, value in stages.items():
        writer.add_tensor(name, value, raw_dtype=gguf.GGMLQuantizationType.F32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {args.output}; decoded={decoded!r}; confidence={confidence:.7f}; "
          f"stages={len(stages)}; width={width}; steps={steps}; classes={num_classes}")


if __name__ == "__main__":
    main()
