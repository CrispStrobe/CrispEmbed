#!/usr/bin/env python3
"""Dump PyLaia (Teklia/pylaia-home-alcar) intermediates as a crispembed-diff reference archive.

The captures come from running the original ``LaiaCRNN`` model class from a
pinned PyLaia checkout (github jpuigcerver/PyLaia) on the real Lightning
checkpoint ``weights.ckpt``; nothing is reimplemented in NumPy.  Hooks on the
real modules capture each ConvBlock output (plus its activation before the
max-pool), the ImagePoolingSequencer frames, every bidirectional LSTM layer
(forward and reverse halves come from single-direction ``torch.nn.LSTM``
modules built from the checkpoint's own weights and are asserted to equal the
stacked ``model.rnn`` output) and the linear head logits.

The prepared line follows upstream PyLaia preprocessing: PIL ``convert("L")``,
``ImageOps.invert``, aspect-preserving resize to height 128 (PIL LANCZOS,
``w * 128 // h``) when the image is not already 128 px tall, then torchvision
``ToTensor`` (``/255`` float32).  HOME-Alcar line crops are already 128 px.

Usage:
  python tools/dump_pylaia_reference.py --checkpoint weights.ckpt --model model \
      --syms syms.txt --pylaia-src ../PyLaia --image line.png \
      --output pylaia-home-alcar-ref.gguf
"""

import argparse
import importlib.util
import io
import pickle
import sys
import types
import zipfile
from pathlib import Path

import numpy as np

LINE_HEIGHT = 128
CONV_POOLS = (2, 2, 0, 2)  # from the pinned `model` archive (cnn_poolsize)
CONV_CHANNELS = (12, 24, 48, 48)
RNN_LAYERS = 3
RNN_UNITS = 256


# ---------------------------------------------------------------------------
# PyLaia source loading without importing the whole `laia` package (whose
# __init__ pulls in the flashlight CTC decoder, which is not needed here).
# ---------------------------------------------------------------------------
def load_pylaia(pylaia_src):
    import torch

    src = Path(pylaia_src).resolve()
    laia_dir = src / "laia"
    if not (laia_dir / "models/htr/laia_crnn.py").exists():
        raise SystemExit(f"--pylaia-src {src} does not look like a PyLaia checkout")

    def stub_mod(name, path):
        spec = importlib.util.spec_from_file_location(name, str(path))
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
        return m

    import dataclasses

    laia = types.ModuleType("laia")
    laia.__path__ = [str(laia_dir)]
    sys.modules["laia"] = laia
    common = types.ModuleType("laia.common")
    common.__path__ = [str(laia_dir / "common")]
    sys.modules["laia.common"] = common
    cts = types.ModuleType("laia.common.types")
    cts.Param2d = tuple
    cts.ParamNd = tuple
    sys.modules["laia.common.types"] = cts

    data = types.ModuleType("laia.data")
    data.__path__ = [str(laia_dir / "data")]
    sys.modules["laia.data"] = data

    @dataclasses.dataclass
    class PaddedTensor:
        data: torch.Tensor
        sizes: torch.Tensor

        @classmethod
        def build(cls, d, sizes):
            return cls(d, sizes)

    data.PaddedTensor = PaddedTensor

    nn = types.ModuleType("laia.nn")
    nn.__path__ = [str(laia_dir / "nn")]
    sys.modules["laia.nn"] = nn
    nn.AdaptiveAvgPool2d = object
    nn.AdaptiveMaxPool2d = object
    mims = types.ModuleType("laia.nn.mask_image_from_size")
    mims.mask_image_from_size = lambda *a, **k: None
    sys.modules["laia.nn.mask_image_from_size"] = mims
    its = stub_mod("laia.nn.image_to_sequence", laia_dir / "nn/image_to_sequence.py")
    nn.image_to_sequence = its.image_to_sequence
    ips = stub_mod("laia.nn.image_pooling_sequencer", laia_dir / "nn/image_pooling_sequencer.py")
    nn.ImagePoolingSequencer = ips.ImagePoolingSequencer

    models = types.ModuleType("laia.models")
    models.__path__ = [str(laia_dir / "models")]
    sys.modules["laia.models"] = models
    htr = types.ModuleType("laia.models.htr")
    htr.__path__ = [str(laia_dir / "models/htr")]
    sys.modules["laia.models.htr"] = htr
    cb = stub_mod("laia.models.htr.conv_block", laia_dir / "models/htr/conv_block.py")
    htr.ConvBlock = cb.ConvBlock
    crnn = stub_mod("laia.models.htr.laia_crnn", laia_dir / "models/htr/laia_crnn.py")
    htr.LaiaCRNN = crnn.LaiaCRNN
    return crnn.LaiaCRNN


# ---------------------------------------------------------------------------
# Checkpoint / model archive loaders (PyTorch Lightning legacy pickle)
# ---------------------------------------------------------------------------
class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, s):
        if isinstance(s, dict):
            self.__dict__.update(s)


def _pylaia_unpickler(pm):
    import torch

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            root = mod.split(".")[0]
            if root in ("laia", "pytorch_lightning"):
                return type(name, (_Stub,), {"__module__": mod})
            if root == "cjsonargparse":
                return lambda v: v
            if root == "torch":
                if mod == "torch.nn.modules.activation" and name in ("LeakyReLU", "ReLU", "Tanh"):
                    return getattr(torch.nn, name)
                if mod == "torch.nn.modules.rnn" and name in ("LSTM", "GRU", "RNN"):
                    return getattr(torch.nn, name)
            return super().find_class(mod, name)

    pm.Unpickler = U
    pm.load = lambda f, **kw: U(f, **kw).load()
    pm.loads = lambda d, **kw: U(io.BytesIO(d), **kw).load()
    return pm


def load_state_dict(checkpoint_path):
    import torch

    pm = types.ModuleType("crisp_pickle")
    pm.__name__ = "crisp_pickle"
    _pylaia_unpickler(pm)
    pm.PickleError = pickle.PickleError
    pm.UnpicklingError = pickle.UnpicklingError
    obj = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False, pickle_module=pm)
    sd = obj["state_dict"] if "state_dict" in obj else obj
    out = {}
    for k, v in sd.items():
        if k.startswith("model."):
            k = k[len("model."):]
        if k.endswith("num_batches_tracked"):
            continue
        out[k] = v
    return out


def load_model_kwargs(model_path):
    """Parse the PyLaia `model` archive (a zip pickle of module/name/args/kwargs)."""
    import torch

    pm = types.ModuleType("crisp_pickle")
    pm.__name__ = "crisp_pickle"
    _pylaia_unpickler(pm)
    with zipfile.ZipFile(str(model_path)) as z:
        raw = z.read("archive/data.pkl")
    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            root = mod.split(".")[0]
            if root in ("laia", "pytorch_lightning", "cjsonargparse"):
                return lambda *a, **k: None
            if root == "torch":
                if mod == "torch.nn.modules.activation" and name in ("LeakyReLU", "ReLU", "Tanh"):
                    return getattr(torch.nn, name)
                if mod == "torch.nn.modules.rnn" and name in ("LSTM", "GRU", "RNN"):
                    return getattr(torch.nn, name)
            return super().find_class(mod, name)

    arch = U(io.BytesIO(raw)).load()
    if arch.get("name") != "LaiaCRNN":
        raise SystemExit(f"unexpected PyLaia model class {arch.get('name')!r}")
    kw = dict(arch["kwargs"])
    for key in ("cnn_num_features", "cnn_kernel_size", "cnn_stride", "cnn_dilation",
                "cnn_activation", "cnn_poolsize", "cnn_dropout", "cnn_batchnorm"):
        if key in kw:
            kw[key] = [list(v) if isinstance(v, (list, tuple)) else v for v in kw[key]]
    return kw


def build_model(checkpoint_path, model_path, pylaia_src):
    import torch

    LaiaCRNN = load_pylaia(pylaia_src)
    kwargs = load_model_kwargs(model_path)
    # cjsonargparse.typing wrappers are plain ints/floats/bools after the stub;
    # validate the exact topology this port targets.
    if list(kwargs.get("cnn_num_features", [])) != list(CONV_CHANNELS):
        raise SystemExit(f"unexpected cnn_num_features {kwargs.get('cnn_num_features')}")
    pools = [int(p[0]) if isinstance(p, (list, tuple)) else int(p) for p in kwargs.get("cnn_poolsize", [])]
    if pools != list(CONV_POOLS):
        raise SystemExit(f"unexpected cnn_poolsize {kwargs.get('cnn_poolsize')}")
    if kwargs.get("image_sequencer") != "none-16":
        raise SystemExit(f"unexpected image_sequencer {kwargs.get('image_sequencer')}")
    if int(kwargs.get("rnn_layers", 0)) != RNN_LAYERS or int(kwargs.get("rnn_units", 0)) != RNN_UNITS:
        raise SystemExit("unexpected rnn configuration")
    if kwargs.get("rnn_type") is not torch.nn.LSTM or not kwargs.get("vertical_text") is False:
        raise SystemExit("unexpected rnn/vertical_text configuration")
    kwargs["rnn_type"] = torch.nn.LSTM
    kwargs["cnn_activation"] = [torch.nn.LeakyReLU] * len(kwargs["cnn_activation"])
    model = LaiaCRNN(**kwargs)
    missing = model.load_state_dict(load_state_dict(checkpoint_path), strict=True)
    if getattr(missing, "missing_keys", None):
        raise SystemExit(f"checkpoint is missing keys: {missing.missing_keys}")
    model.eval()
    return model


def load_syms(path):
    """Parse syms.txt the way PyLaia's SymbolsTable does: symbol + index per line."""
    syms = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        sym, idx = parts
        syms[int(idx)] = sym
    if 0 not in syms or syms[0] != "<ctc>":
        raise SystemExit("syms.txt must map <ctc> to 0")
    n = max(syms) + 1
    if sorted(syms) != list(range(n)):
        raise SystemExit("syms.txt indices are not contiguous from 0")
    return [syms[i] for i in range(n)]


def preprocess_line(image_path, line_height=LINE_HEIGHT):
    """Upstream PyLaia preprocessing -> (canvas [1,1,H,W] float32, PIL image)."""
    from PIL import Image, ImageOps

    img = Image.open(image_path).convert("L")
    img = ImageOps.invert(img)
    w, h = img.size
    if h != line_height:
        if line_height > h:
            img = img.resize((w * line_height // h, line_height), resample=Image.Resampling.LANCZOS)
        else:
            img.thumbnail((w, line_height), resample=Image.Resampling.LANCZOS)
    canvas = np.asarray(img, dtype=np.uint8).astype(np.float32) / 255.0
    return np.ascontiguousarray(canvas[None, None, :, :]), img


def ctc_greedy_decode(logits, symbols):
    """Mirror laia.decoders.CTCGreedyDecoder + the Decode callback's text format."""
    import torch

    z = torch.log_softmax(torch.from_numpy(logits), dim=-1)  # [T, classes]
    vals, idx = z.max(dim=-1)
    chars, probs = [], []
    prev = None
    for t in range(len(idx)):
        k = int(idx[t])
        if k != prev:
            if k != 0:
                sym = symbols[k]
                chars.append(" " if sym == "<space>" else sym)
                probs.append(float(vals[t].exp()))
        prev = k
    text = "".join(chars).strip()
    return text, (float(np.mean(probs)) if probs else 0.0)


def reference_run(model, symbols, image_path, pylaia_src=None):
    """Run the real PyTorch model with forward hooks; return stages + decoded text."""
    import torch

    x_np, _ = preprocess_line(image_path)
    x = torch.from_numpy(x_np)

    stages = {}

    def hook(name):
        def fn(_mod, _inp, out):
            t = out.data if hasattr(out, "data") and not isinstance(out, torch.Tensor) else out
            stages[name] = t.detach().cpu().numpy()

        return fn

    handles = []
    for i, block in enumerate(model.conv):
        if CONV_POOLS[i] > 0:
            # LeakyReLU output (after BatchNorm) is the pre-pool stage; block 2
            # has poolsize 0 so its activation IS the block output.
            handles.append(block.activation.register_forward_hook(hook(f"conv{i}_act")))
        handles.append(block.register_forward_hook(hook(f"conv{i}")))
    handles.append(model.sequencer.register_forward_hook(hook("seq")))
    rnn_full = {}
    handles.append(model.rnn.register_forward_hook(lambda _m, _i, out: rnn_full.__setitem__("out", out[0].detach())))
    handles.append(model.linear.register_forward_hook(hook("logits")))

    with torch.no_grad():
        model(x)
    for h in handles:
        h.remove()

    frames = stages["seq"]
    if frames.ndim == 3:
        frames = frames[:, 0, :]
    stages["seq"] = frames
    T = frames.shape[0]

    # Per-layer bidirectional stages from real single-layer nn.LSTM modules built
    # from the checkpoint's weights, cross-checked against model.rnn.
    sd = model.state_dict()
    layer_in = torch.from_numpy(frames).unsqueeze(1)  # [T, 1, in_dim]
    seq_layers = []
    for layer in range(RNN_LAYERS):
        in_dim = layer_in.shape[-1]
        outs = {}
        for reverse in (False, True):
            suf = "_reverse" if reverse else ""
            mod = torch.nn.LSTM(in_dim, RNN_UNITS, 1, bidirectional=False)
            with torch.no_grad():
                mod.weight_ih_l0.copy_(sd[f"rnn.weight_ih_l{layer}{suf}"])
                mod.weight_hh_l0.copy_(sd[f"rnn.weight_hh_l{layer}{suf}"])
                mod.bias_ih_l0.copy_(sd[f"rnn.bias_ih_l{layer}{suf}"])
                mod.bias_hh_l0.copy_(sd[f"rnn.bias_hh_l{layer}{suf}"])
            mod.eval()
            with torch.no_grad():
                if reverse:
                    rev_in = torch.flip(layer_in, [0])
                    out = mod(rev_in)[0]
                    out = torch.flip(out, [0])
                else:
                    out = mod(layer_in)[0]
            outs[reverse] = out[:, 0, :]
        fwd, rev = outs[False], outs[True]
        cat = torch.cat([fwd, rev], dim=-1)  # [T, 512]
        prefix = f"rnn_l{layer}"
        stages[prefix + "_fwd"] = fwd.numpy().astype(np.float32)
        stages[prefix + "_rev"] = rev.numpy().astype(np.float32)
        stages[prefix] = cat.numpy().astype(np.float32)
        seq_layers.append(cat)
        layer_in = cat.unsqueeze(1)  # [T, 1, 512] for the next layer

    # Compare last-layer output with the stacked model.rnn output.
    diff = float((seq_layers[-1] - rnn_full["out"][:, 0, :]).abs().max())
    if diff > 2e-4:
        raise SystemExit(f"per-layer LSTM replay diverged from model.rnn (max_abs={diff:.3e})")

    stages["input_image"] = x_np
    logits = stages["logits"]
    if logits.ndim == 3:
        logits = logits[:, 0, :]
    stages["logits"] = np.ascontiguousarray(logits, dtype=np.float32)
    for k in list(stages):
        stages[k] = np.ascontiguousarray(stages[k], dtype=np.float32)
    return stages, T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="PyLaia weights.ckpt")
    ap.add_argument("--model", required=True, help="PyLaia model archive (architecture kwargs)")
    ap.add_argument("--syms", required=True, help="syms.txt (symbol table)")
    ap.add_argument("--pylaia-src", required=True, help="PyLaia source checkout (contains laia/)")
    ap.add_argument("--image", required=True, help="Line image (PNG/JPEG)")
    ap.add_argument("--output", required=True, help="Reference GGUF archive to write")
    args = ap.parse_args()

    model = build_model(args.checkpoint, args.model, args.pylaia_src)
    symbols = load_syms(args.syms)
    stages, T = reference_run(model, symbols, args.image, args.pylaia_src)
    logits = stages["logits"]
    text, conf = ctc_greedy_decode(logits, symbols)

    import gguf

    writer = gguf.GGUFWriter(args.output, arch="pylaia-reference")
    writer.add_string("general.source", "Teklia/pylaia-home-alcar")
    writer.add_string("general.license", "MIT")
    writer.add_string("pylaia.decoded", text)
    writer.add_float32("pylaia.confidence", conf)
    writer.add_uint32("pylaia.steps", T)
    writer.add_uint32("pylaia.input_width", int(stages["input_image"].shape[-1]))
    writer.add_uint32("pylaia.num_classes", int(logits.shape[-1]))
    order = ["input_image"]
    for i in range(len(CONV_CHANNELS)):
        if CONV_POOLS[i] > 0:
            order.append(f"conv{i}_act")
        order.append(f"conv{i}")
    order += ["seq"]
    for layer in range(RNN_LAYERS):
        order += [f"rnn_l{layer}_fwd", f"rnn_l{layer}_rev", f"rnn_l{layer}"]
    order += ["logits"]
    for name in order:
        writer.add_tensor(name, stages[name], raw_dtype=gguf.GGMLQuantizationType.F32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {args.output}; steps={T}; input_width={stages['input_image'].shape[-1]}; "
          f"decoded={text!r}; confidence={conf:.7f}; stages={len(order)}")


if __name__ == "__main__":
    main()
