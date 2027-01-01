#!/usr/bin/env python3
"""Dump kraken 7 TorchVGSL segmentation intermediates as a crispembed-diff archive.

Runs the real pinned kraken 7 model (``kraken.models.load_models`` on the
safetensors checkpoint, e.g. isaacmg/kraken-genizah-segmenter ktivseg_e10)
through its actual ``TorchVGSLModel`` with PyTorch forward hooks, capturing the
preprocessed input canvas and every VGSL layer output (convs, GroupNorm,
bidirectional separable LSTMs and the final output-layer logits). Nothing is
reimplemented in NumPy.

The input canvas is the upstream ``ImageInputTransforms(batch, 1800, 0, 3, 0,
valid_norm=False)`` output: PIL RGB, Pillow LANCZOS resize to height 1800 with
width = int(w * 1800 / h), pixels / 255.0, tensor_invert = max - im.

Requires a Python environment with kraken>=7 (this repo's other tooling does
not depend on it). Usage:
  python tools/dump_kraken_blla_reference.py \
      --model ktivseg_e10.safetensors --image page_crop.jpg \
      --output kraken-blla-ref.gguf
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")


def _tensor_from_out(out) -> torch.Tensor:
    if isinstance(out, tuple):
        out = out[0]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="kraken 7 safetensors checkpoint")
    ap.add_argument("--image", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--label", help="optional label stored as kraken_blla.label")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    from PIL import Image
    from kraken.models import load_models
    from kraken.lib.dataset import ImageInputTransforms

    nets = load_models(args.model)
    if len(nets) != 1:
        raise SystemExit(f"expected one model in {args.model}, got {len(nets)}")
    net = nets[0]
    net.eval()
    if "segmentation" not in net.model_type:
        raise SystemExit(f"model is not a segmentation model: {net.model_type}")

    batch, channels, height, width = net.input
    transforms = ImageInputTransforms(batch, height, width, channels, 0, valid_norm=False, dtype=torch.float32)
    im = Image.open(args.image)
    tensor = transforms(im).unsqueeze(0)

    stages: dict[str, np.ndarray] = {}
    stages["input_canvas"] = np.ascontiguousarray(tensor[0].detach().cpu().float().numpy().astype(np.float32))

    handles = []

    def make_hook(name: str):
        def _hook(_module, _inp, out):
            t = _tensor_from_out(out).detach().cpu().float().numpy()
            if t.ndim == 4:
                t = t[0]
            stages[name] = np.ascontiguousarray(t.astype(np.float32))
        return _hook

    names = []
    for name, module in net.nn.named_children():
        names.append(name)
        handles.append(module.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        net.nn(tensor)
    for h in handles:
        h.remove()

    if names[-1] not in stages:
        raise SystemExit("no output captured from last VGSL layer")
    logits = stages[names[-1]]
    if logits.ndim != 3:
        raise SystemExit(f"last layer output is not [C,H,W]: {logits.shape}")
    num_classes = logits.shape[0]
    hm_h, hm_w = logits.shape[1], logits.shape[2]

    import gguf
    writer = gguf.GGUFWriter(args.output, arch="kraken_blla-reference")
    writer.add_string("general.source", "isaacmg/kraken-genizah-segmenter")
    writer.add_string("general.license", "Apache-2.0")
    writer.add_string("kraken_blla.vgsl", net.spec)
    writer.add_uint32("kraken_blla.input_height", int(height))
    writer.add_uint32("kraken_blla.input_width", int(tensor.shape[3]))
    writer.add_uint32("kraken_blla.input_channels", int(channels))
    writer.add_uint32("kraken_blla.num_classes", int(num_classes))
    writer.add_uint32("kraken_blla.heatmap_height", int(hm_h))
    writer.add_uint32("kraken_blla.heatmap_width", int(hm_w))
    writer.add_string("kraken_blla.layer_names", ",".join(names))
    if args.label:
        writer.add_string("kraken_blla.label", args.label)
    for name, value in stages.items():
        writer.add_tensor(name, value, raw_dtype=gguf.GGMLQuantizationType.F32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(
        f"wrote {args.output}; stages={len(stages)}; canvas=3x{height}x{tensor.shape[3]}; "
        f"logits={num_classes}x{hm_h}x{hm_w}; layers={len(names)}; bytes={Path(args.output).stat().st_size}"
    )


if __name__ == "__main__":
    main()
