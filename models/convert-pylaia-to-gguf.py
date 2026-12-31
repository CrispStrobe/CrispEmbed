#!/usr/bin/env python3
"""Convert the PyLaia HOME-Alcar line recognizer (Teklia/pylaia-home-alcar) to GGUF.

Teklia/pylaia-home-alcar (MIT) is a PyLaia LaiaCRNN loaded from its legacy
PyTorch Lightning checkpoint ``weights.ckpt`` and its ``model`` archive.  The
archive records the exact topology:

  * four 3x3 Conv2d(1, bias=False) + BatchNorm2d + LeakyReLU(0.01) blocks with
    channels 1 -> 12 -> 24 -> 48 -> 48 and max-pool sizes 2x2, 2x2, none, 2x2
    (height 128 -> 64 -> 32 -> 32 -> 16; width divided by 8),
  * ImagePoolingSequencer ``none-16``: [W, 16, 48] frames reshaped columnwise
    to [W, 48*16] with feature index ``c*16 + h``,
  * three stacked bidirectional LSTMs, 256 units per direction (gate order
    i, f, g, o; input widths 768, 512, 512),
  * one 512 -> 130 linear head (class 0 = ``<ctc>`` blank, 129 = ``<space>``).

The converter folds every eval-mode BatchNorm into its convolution (PyTorch
BatchNorm2d eps = 1e-5), keeps the LSTM, linear and convolution weights in their PyTorch C-order
layout (ggml's ne order is the reverse of the numpy shape, so ne0 = in), and writes
the alphabet and preprocessing constants into GGUF metadata so the native
runtime reproduces upstream preprocessing and greedy CTC decoding.

Usage:
  python3 models/convert-pylaia-to-gguf.py --checkpoint weights.ckpt --model model \
      --syms syms.txt --output pylaia-home-alcar-f16.gguf --fp16
  python3 models/convert-pylaia-to-gguf.py ... --parity-image line.png \
      --pylaia-src ../PyLaia --crispembed build/crispembed --parity-json parity.json
"""

import argparse
import io
import json
import pickle
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import numpy as np

LINE_HEIGHT = 128
HEIGHT_AFTER_CONV = 16
WIDTH_STRIDE = 8
MAX_WIDTH = 4096
CONV_KERNELS = ((3, 3), (3, 3), (3, 3), (3, 3))
CONV_STRIDES = ((1, 1), (1, 1), (1, 1), (1, 1))
CONV_POOLS = ((2, 2), (2, 2), (0, 0), (2, 2))
RNN_LAYERS = 3
RNN_UNITS = 256
BN_EPS = 1e-5  # torch.nn.BatchNorm2d default


def _stub_unpickler(pm, allow_torch_nn=True):
    """Stub unpickler for the laia/cjsonargparse references in the checkpoint."""
    import torch

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            root = mod.split(".")[0]
            if root in ("laia", "pytorch_lightning"):
                return type(name, (_Stub,), {"__module__": mod})
            if root == "cjsonargparse":
                return lambda v: v
            if allow_torch_nn and root == "torch":
                if mod == "torch.nn.modules.activation" and name in ("LeakyReLU", "ReLU", "Tanh"):
                    return getattr(torch.nn, name)
                if mod == "torch.nn.modules.rnn" and name in ("LSTM", "GRU", "RNN"):
                    return getattr(torch.nn, name)
            return super().find_class(mod, name)

    pm.Unpickler = U
    pm.load = lambda f, **kw: U(f, **kw).load()
    pm.loads = lambda d, **kw: U(io.BytesIO(d), **kw).load()
    return pm


class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, s):
        if isinstance(s, dict):
            self.__dict__.update(s)


def load_checkpoint(path):
    """Load the Lightning checkpoint via torch with a laia-stub unpickler."""
    import torch

    pm = types.ModuleType("crisp_pickle")
    pm.__name__ = "crisp_pickle"
    _stub_unpickler(pm)
    pm.PickleError = pickle.PickleError
    pm.UnpicklingError = pickle.UnpicklingError
    obj = torch.load(str(path), map_location="cpu", weights_only=False, pickle_module=pm)
    sd = obj["state_dict"] if isinstance(obj, dict) and "state_dict" in obj else obj
    out = {}
    for k, v in sd.items():
        if k.startswith("model."):
            k = k[len("model."):]
        if k.endswith("num_batches_tracked"):
            continue
        out[k] = v.detach().cpu().numpy().astype(np.float32)
    if "epoch" in obj:
        print(f"checkpoint epoch={obj.get('epoch')} global_step={obj.get('global_step')}")
    return out


def load_arch(model_path):
    """Parse the PyLaia `model` archive (module/name/args/kwargs zip pickle)."""
    pm = types.ModuleType("crisp_pickle")
    pm.__name__ = "crisp_pickle"
    _stub_unpickler(pm, allow_torch_nn=False)
    with zipfile.ZipFile(str(model_path)) as z:
        raw = z.read("archive/data.pkl")
    arch = pm.Unpickler(io.BytesIO(raw)).load()
    if arch.get("name") != "LaiaCRNN":
        raise SystemExit(f"unexpected PyLaia model class {arch.get('name')!r}")
    kw = dict(arch["kwargs"])
    # cjsonargparse wrappers come back as plain numbers; torch.nn classes from the
    # archive are mapped to names by the stub (allow_torch_nn=False -> callables).
    return kw


def load_syms(path):
    """Parse syms.txt like PyLaia's SymbolsTable: '<symbol> <index>' per line."""
    syms = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        sym, idx = parts
        syms[int(idx)] = sym
    if syms.get(0) != "<ctc>":
        raise SystemExit("syms.txt must map <ctc> to 0")
    n = max(syms) + 1
    if sorted(syms) != list(range(n)):
        raise SystemExit("syms.txt indices are not contiguous from 0")
    return [syms[i] for i in range(n)]


def _as_f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def build_tensors(sd):
    """Fold BatchNorm, transpose RNN/linear weights to ggml layout."""
    tensors = {}

    def need(key):
        if key not in sd:
            raise KeyError(f"checkpoint is missing {key}")
        return sd[key]

    nconv = sum(1 for k in sd if k.endswith(".conv.weight"))
    if nconv != 4:
        raise SystemExit(f"expected 4 conv blocks, checkpoint has {nconv}")
    for i in range(4):
        w = need(f"conv.{i}.conv.weight").astype(np.float64)  # OIHW
        gamma = need(f"conv.{i}.batchnorm.weight").astype(np.float64)
        beta = need(f"conv.{i}.batchnorm.bias").astype(np.float64)
        mean = need(f"conv.{i}.batchnorm.running_mean").astype(np.float64)
        var = need(f"conv.{i}.batchnorm.running_var").astype(np.float64)
        if w.shape != (sd[f"conv.{i}.batchnorm.weight"].shape[0], w.shape[1], 3, 3):
            raise SystemExit(f"unexpected conv.{i} weight shape {w.shape}")
        scale = gamma / np.sqrt(var + BN_EPS)
        w_folded = w * scale[:, None, None, None]
        b_folded = beta - mean * scale
        tensors[f"conv.{i}.weight"] = _as_f32(w_folded)
        tensors[f"conv.{i}.bias"] = _as_f32(b_folded)

    # PyTorch stores every matrix as [out, in] C-order (LSTM gates [4H, in],
    # linear head [classes, 512]); ggml's ne order is the reverse of the numpy
    # shape, so the same C-order bytes give ne0 = in and ne1 = out exactly as
    # ggml_mul_mat(W, x) expects.  No transpose is needed.
    for layer in range(RNN_LAYERS):
        for suffix in ("", "_reverse"):
            for part in ("weight_ih", "weight_hh"):
                src = need(f"rnn.{part}_l{layer}{suffix}")  # [4H, in] / [4H, hidden]
                if src.shape[0] != 4 * RNN_UNITS:
                    raise SystemExit(f"unexpected rnn.{part}_l{layer}{suffix} shape {src.shape}")
                tensors[f"rnn.blk.{layer}.{part}{suffix}"] = _as_f32(src)
            for part in ("bias_ih", "bias_hh"):
                tensors[f"rnn.blk.{layer}.{part}{suffix}"] = _as_f32(need(f"rnn.{part}_l{layer}{suffix}"))

    linear_w = need("linear.weight")  # [classes, 512]
    tensors["linear.weight"] = _as_f32(linear_w)
    tensors["linear.bias"] = _as_f32(need("linear.bias"))

    info = {
        "conv_channels": [int(sd[f"conv.{i}.batchnorm.weight"].shape[0]) for i in range(4)],
        "rnn_layers": RNN_LAYERS,
        "rnn_units": RNN_UNITS,
        "num_classes": int(linear_w.shape[0]),
        "linear_in": int(linear_w.shape[1]),
    }
    return tensors, info


def write_gguf(output, tensors, symbols, info, fp16, source_revision=None):
    import gguf

    classes = info["num_classes"]
    if len(symbols) != classes:
        raise ValueError(f"syms.txt has {len(symbols)} symbols but the head has {classes} classes")
    if symbols[0] != "<ctc>":
        raise ValueError("class 0 must be <ctc>")
    alphabet = symbols[1:]
    if len(info["conv_channels"]) != 4:
        raise ValueError(f"expected 4 conv blocks, got {info['conv_channels']}")
    if info["linear_in"] != 2 * info["rnn_units"]:
        raise ValueError(f"linear input {info['linear_in']} is not 2 * rnn_units {info['rnn_units']}")
    rnn0_in = int(tensors["rnn.blk.0.weight_ih"].shape[1])
    if rnn0_in != info["conv_channels"][-1] * HEIGHT_AFTER_CONV:
        raise ValueError(
            f"LSTM layer 0 input {rnn0_in} != conv channels {info['conv_channels'][-1]} * {HEIGHT_AFTER_CONV}")

    writer = gguf.GGUFWriter(str(output), arch="pylaia")
    writer.add_string("general.name", "pylaia-home-alcar-latin-line-ocr")
    writer.add_string("general.license", "MIT")
    writer.add_string("general.source", "Teklia/pylaia-home-alcar")
    if source_revision:
        writer.add_string("general.source.revision", source_revision)
    writer.add_uint32("pylaia.format_version", 1)
    writer.add_string("pylaia.version", "home-alcar")
    writer.add_uint32("pylaia.line_height", LINE_HEIGHT)
    writer.add_uint32("pylaia.height_after_conv", HEIGHT_AFTER_CONV)
    writer.add_uint32("pylaia.width_stride", WIDTH_STRIDE)
    writer.add_uint32("pylaia.max_width", MAX_WIDTH)
    writer.add_uint32("pylaia.num_classes", classes)
    writer.add_uint32("pylaia.blank_index", 0)
    writer.add_uint32("pylaia.space_index", symbols.index("<space>") if "<space>" in symbols else 0)
    writer.add_array("pylaia.alphabet", alphabet)
    writer.add_array("pylaia.conv_channels", [int(c) for c in info["conv_channels"]])
    writer.add_array("pylaia.conv_pools", [int(p[0]) for p in CONV_POOLS])
    writer.add_uint32("pylaia.rnn_layers", info["rnn_layers"])
    writer.add_uint32("pylaia.rnn_units", info["rnn_units"])

    for name in sorted(tensors):
        arr = tensors[name]
        dtype = gguf.GGMLQuantizationType.F32
        if fp16 and arr.ndim >= 2:
            arr = arr.astype(np.float16)
            dtype = gguf.GGMLQuantizationType.F16
        writer.add_tensor(name, arr, raw_dtype=dtype)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return sum(t.size for t in tensors.values())


def reference_text(checkpoint, model, syms, pylaia_src, image):
    """Run the real PyTorch reference through tools/dump_pylaia_reference.py."""
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "tools"))
    import dump_pylaia_reference as refmod  # noqa: E402

    symbols = refmod.load_syms(syms)
    model_obj = refmod.build_model(checkpoint, model, pylaia_src)
    stages, steps = refmod.reference_run(model_obj, symbols, image, pylaia_src)
    text, conf = refmod.ctc_greedy_decode(stages["logits"], symbols)
    return {"text": text, "confidence": conf, "steps": steps,
            "input_width": int(stages["input_image"].shape[-1])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="PyLaia weights.ckpt")
    ap.add_argument("--model", required=True, help="PyLaia model archive (architecture kwargs)")
    ap.add_argument("--syms", required=True, help="syms.txt")
    ap.add_argument("--output", required=True, help="Output GGUF path")
    ap.add_argument("--fp16", action="store_true", help="Store >=2-D tensors as F16 (1-D stays F32)")
    ap.add_argument("--source-revision", help="Optional upstream hub revision written to general.source.revision")
    ap.add_argument("--parity-image", help="Compare the PyTorch reference and the native CLI on this line image")
    ap.add_argument("--pylaia-src", help="PyLaia source checkout (required with --parity-image)")
    ap.add_argument("--crispembed", help="CrispEmbed CLI binary for the end-to-end parity text check")
    ap.add_argument("--parity-json", help="Optional path to write parity results as JSON")
    args = ap.parse_args()

    sd = load_checkpoint(args.checkpoint)
    arch = load_arch(args.model)
    if list(arch.get("cnn_num_features", [])) != [12, 24, 48, 48]:
        raise SystemExit(f"unexpected cnn_num_features {arch.get('cnn_num_features')}")
    pools = [list(p) if isinstance(p, (list, tuple)) else [p, p] for p in arch.get("cnn_poolsize", [])]
    if [list(p) for p in pools] != [list(p) for p in CONV_POOLS]:
        raise SystemExit(f"unexpected cnn_poolsize {arch.get('cnn_poolsize')}")
    if arch.get("image_sequencer") != "none-16":
        raise SystemExit(f"unexpected image_sequencer {arch.get('image_sequencer')}")
    if int(arch.get("rnn_layers", 0)) != RNN_LAYERS or int(arch.get("rnn_units", 0)) != RNN_UNITS:
        raise SystemExit("unexpected rnn configuration")
    if arch.get("vertical_text") not in (False, 0, None):
        raise SystemExit("vertical_text models are not supported")
    symbols = load_syms(args.syms)
    tensors, info = build_tensors(sd)
    total = write_gguf(args.output, tensors, symbols, info, args.fp16, args.source_revision)
    print(
        f"wrote {args.output}: {len(tensors)} tensors, {total} params, "
        f"conv {info['conv_channels']}, pools {[p[0] for p in CONV_POOLS]}, "
        f"{info['rnn_layers']}x BiLSTM {info['rnn_units']}, {info['num_classes']} classes, "
        f"line_height {LINE_HEIGHT}, width_stride {WIDTH_STRIDE}"
    )

    report = None
    if args.parity_image:
        if not args.pylaia_src:
            raise SystemExit("--parity-image requires --pylaia-src")
        ref = reference_text(args.checkpoint, args.model, args.syms, args.pylaia_src, args.parity_image)
        report = {
            "pytorch_text": ref["text"],
            "pytorch_confidence": ref["confidence"],
            "steps": ref["steps"],
            "input_width": ref["input_width"],
        }
        print(f"pytorch-reference: text={ref['text']!r} confidence={ref['confidence']:.7f} "
              f"steps={ref['steps']} input_width={ref['input_width']}")
        if args.crispembed:
            cmd = [args.crispembed, "-m", args.output, "--ocr", args.parity_image]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            cr_text = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
            report["crispembed_text"] = cr_text
            report["crispembed_rc"] = proc.returncode
            report["crispembed_stderr"] = proc.stderr[-2000:]
            ok = proc.returncode == 0 and cr_text == ref["text"]
            print(f"crispembed:        text={cr_text!r} rc={proc.returncode} match={ok}")
            report["match"] = ok
            if not ok:
                if args.parity_json:
                    Path(args.parity_json).write_text(json.dumps(report, ensure_ascii=False, indent=2))
                return 1
    if args.parity_json and report is not None:
        Path(args.parity_json).write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
