"""Pinned fffoivos v0.11 x1. Run in the upstream toolkit root with torch, pillow, gguf and safetensors."""
import argparse
import hashlib
import json
from pathlib import Path
import unicodedata

import gguf
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from safetensors.torch import load_file
import torch
from greekocr.train.model import SVTRv2CTC

REVISION = "a5cc9f56388d19d460a5004c9febcb0009b98937"
HASHES = {
    "codec.json": "dd45e816b0f4bcb1c04df7b0427d432da37ea30d5ad828286bd9017083790730",
    "model.safetensors": "312df3afc1dd36dcd08e696b20732cf319f23618009f9d20a96bb4c25456b706",
}


def save(writer):
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def emit(model, codec, directory):
    writer = gguf.GGUFWriter(directory / "compact.gguf", "greek_compact")
    writer.add_string("general.source.url", f"https://huggingface.co/fffoivos/greek-ocr/tree/{REVISION}/x1")
    writer.add_string("general.license", "apache-2.0")
    writer.add_array("greek_compact.atoms", codec[1:])
    for name, value in model.state_dict().items():
        if ".bn." in name or ".conv." in name:
            continue
        writer.add_tensor(name, value.contiguous().numpy())
    for name in ("stem.0", "stem.1", "down1", "down2"):
        block = model.get_submodule(name)
        folded = torch.nn.utils.fusion.fuse_conv_bn_eval(block.conv, block.bn)
        for key, tensor in folded.state_dict().items():
            writer.add_tensor(f"{name}.conv.{key}", tensor.contiguous().numpy())
    save(writer)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--font", default="DejaVuSerif.ttf")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for name, digest in HASHES.items():
        if hashlib.sha256((args.assets / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} differs from pinned v0.11 x1")
    atoms = json.loads((args.assets / "codec.json").read_text())["atoms"]
    codec = [""] + [a["ch"] for a in sorted(atoms, key=lambda a: a["id"])]
    model = SVTRv2CTC(n_classes=len(codec)).eval()
    model.load_state_dict(load_file(args.assets / "model.safetensors"), strict=True)
    stages = {}
    for name, layer in model.named_modules():
        if name in {"down1", "down2", "norm", "head"} or (
                name.startswith(("stem.", "stage")) and name.count(".") == 1):
            layer.register_forward_hook(lambda m, x, y, key=name: stages.update({key: y}))
    font = ImageFont.truetype(args.font, 30)
    for i, line in enumerate(("Τίς οὗτος;", "ΕΥΘ. Ὁ ἐμὸς πατήρ.", "λόγος · verbum", "ἄνθρωπος")):
        w = int(font.getlength(line)) + 18
        im = Image.new("L", (w + 128, 48), 255)
        ImageDraw.Draw(im).text((7, 37), line, font=font, fill=0, anchor="ls")
        (args.out / f"line{i}.gray").write_bytes(im.crop((0, 0, w, 48)).tobytes())
        x = torch.tensor(np.asarray(im), dtype=torch.float32)[None, None] / 127.5 - 1
        length = (w + 3) // 4
        y = model(x, torch.tensor([length]))
        ids = torch.unique_consecutive(y[0, :length].argmax(-1)).tolist()
        decoded = unicodedata.normalize("NFC", "".join(codec[k] for k in ids))
        print(i, w, line, decoded, flush=True)
        (args.out / f"line{i}.txt").write_text(decoded + "\n", encoding="utf-8")
        writer = gguf.GGUFWriter(args.out / f"line{i}.gguf", "greek_reference")
        for key, value in {"input": x, **stages, "log_probs": y}.items():
            # Compare a complete feature vector per spatial location. NCHW
            # rows can be entirely zero after GELU at image boundaries.
            if key != "input" and value.ndim == 4:
                value = value.permute(0, 2, 3, 1)
            writer.add_tensor(key, value.contiguous().numpy())
        save(writer)
    emit(model, codec, args.out)


if __name__ == "__main__":
    main()
