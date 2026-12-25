#!/usr/bin/env python3
"""End-to-end converter + numerical parity test for Kraken PP-OCRv6 (HTR-01).

Builds deterministic synthetic Kraken PP-OCRv6 checkpoints (tiny and small) with
unfused RepDWConv, BatchNorm, SELayer, LightSVTRNeck, and NFD medieval codecs,
converts them via models/convert-ppocrv6-to-gguf.py, runs an independent unfused
NumPy reference of kraken.lib.ppocr, and compares every stage + decoded text
against CrispEmbed's C++ test-ppocrv6-rec binary (via PPOCRV6_REF).

Can also verify real Hugging Face Kraken checkpoints via --real-safetensors.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import gguf
import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.numpy import save_file

REPO_ROOT = Path(__file__).resolve().parent.parent
CONVERTER = REPO_ROOT / "models" / "convert-ppocrv6-to-gguf.py"
STRUCT_CHECK = REPO_ROOT / "tests" / "test_ppocrv6_converter.py"
DEFAULT_BIN = REPO_ROOT / "build" / "test-ppocrv6-rec"


# ---------------------------------------------------------------------------
# Unfused NumPy reference of kraken.lib.ppocr (matches mittagessen/kraken)
# ---------------------------------------------------------------------------

def _gelu(x: np.ndarray) -> np.ndarray:
    # PyTorch nn.GELU(approximate='none') / core_cpu::gelu (tanh approx differs < 2e-4)
    return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _hardswish(x: np.ndarray) -> np.ndarray:
    return x * np.clip(x + 3.0, 0.0, 6.0) / 6.0


def _hardsigmoid(x: np.ndarray) -> np.ndarray:
    return np.clip(x + 3.0, 0.0, 6.0) / 6.0


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _bn2d(x: np.ndarray, w: np.ndarray, b: np.ndarray, mean: np.ndarray, var: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    scale = w / np.sqrt(var + eps)
    return (x - mean[:, None, None]) * scale[:, None, None] + b[:, None, None]


def _bn1d(x: np.ndarray, w: np.ndarray, b: np.ndarray, mean: np.ndarray, var: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    scale = w / np.sqrt(var + eps)
    return (x - mean[:, None]) * scale[:, None] + b[:, None]


def _conv2d(x: np.ndarray, w: np.ndarray, b: np.ndarray | None = None,
            stride: tuple[int, int] = (1, 1), pad: tuple[int, int] = (0, 0),
            groups: int = 1) -> np.ndarray:
    """Reference 2D conv on (C, H, W) input with (OC, IC/G, KH, KW) weights."""
    ic, h, width = x.shape
    oc, icg, kh, kw = w.shape
    sh, sw = stride
    ph, pw = pad
    if ph or pw:
        xp = np.pad(x, ((0, 0), (ph, ph), (pw, pw)), mode="constant")
    else:
        xp = x
    oh = (h + 2 * ph - kh) // sh + 1
    ow = (width + 2 * pw - kw) // sw + 1
    out = np.zeros((oc, oh, ow), dtype=np.float32)
    if groups == ic and oc == ic and icg == 1:
        for ky in range(kh):
            for kx in range(kw):
                patch = xp[:, ky:ky + oh * sh:sh, kx:kx + ow * sw:sw]
                out += patch * w[:, 0, ky, kx][:, None, None]
    else:
        assert groups == 1
        # im2col for speed
        cols = np.empty((ic * kh * kw, oh * ow), dtype=np.float32)
        idx = 0
        for c in range(ic):
            for ky in range(kh):
                for kx in range(kw):
                    cols[idx] = xp[c, ky:ky + oh * sh:sh, kx:kx + ow * sw:sw].reshape(-1)
                    idx += 1
        out = (w.reshape(oc, -1) @ cols).reshape(oc, oh, ow)
    if b is not None:
        out += b[:, None, None]
    return out


def _conv1d(x: np.ndarray, w: np.ndarray, b: np.ndarray | None = None,
            pad: int = 0, groups: int = 1) -> np.ndarray:
    # x: (C, W), w: (OC, IC/G, K)
    y = _conv2d(x[:, None, :], w[:, :, None, :], b=b, stride=(1, 1), pad=(0, pad), groups=groups)
    return y[:, 0, :]


def _same_pad_k2(x: np.ndarray, value: float = 0.0) -> np.ndarray:
    return np.pad(x, ((0, 0), (0, 1), (0, 1)), mode="constant", constant_values=value)


def _layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def kraken_numpy_forward(st_path: Path, img_rgb: np.ndarray, pad_x: int = 16) -> tuple[str, dict[str, np.ndarray]]:
    """Run unfused Kraken PP-OCRv6 forward pass directly from raw .safetensors."""
    with safe_open(str(st_path), framework="numpy") as src:
        meta_raw = (src.metadata() or {}).get("kraken_meta", "{}")
        km = json.loads(meta_raw)
        uid = next(iter(km))
        kmeta = km[uid]
        prefix = f"{uid}.nn."
        data = {}
        for k in src.keys():
            if k.endswith(".num_batches_tracked"):
                continue
            nk = k[len(prefix):] if k.startswith(prefix) else (k[3:] if k.startswith("nn.") else k)
            data[nk] = src.get_tensor(k).astype(np.float32, copy=False)

    variant = kmeta["variant"]
    H = int(kmeta["height"])
    num_classes = int(kmeta["num_classes"])
    codec = kmeta["codec"]
    vocab = [""] * (num_classes - 1)
    for g, ids in codec.items():
        vocab[int(ids[0]) - 1] = str(g)

    # Preprocess: exact match for same-height RGB image (no resize ambiguity)
    h_in, w_in, _ = img_rgb.shape
    assert h_in == H, f"expected height {H}, got {h_in}"
    arr = img_rgb.astype(np.float32) / 255.0
    max_val = 1.0 if pad_x > 0 else float(arr.max())
    seq_len = w_in + 2 * pad_x
    W = seq_len + 56  # RIGHT_CONTEXT = 56
    x = np.zeros((3, H, W), dtype=np.float32)
    x[:, :, pad_x:pad_x + w_in] = (max_val - arr).transpose(2, 0, 1)

    taps: dict[str, np.ndarray] = {"ppocrv6.input": x.copy()}

    def conv_bn(inp: np.ndarray, p: str, stride=(1, 1), pad=(0, 0), groups=1, bn_name="bn") -> np.ndarray:
        y = _conv2d(inp, data[f"{p}.conv.weight"], stride=stride, pad=pad, groups=groups)
        return _bn2d(y, data[f"{p}.{bn_name}.weight"], data[f"{p}.{bn_name}.bias"],
                     data[f"{p}.{bn_name}.running_mean"], data[f"{p}.{bn_name}.running_var"])

    # 1. Stem
    if variant == "tiny":
        x = _gelu(conv_bn(x, "backbone.conv1.conv1", stride=(2, 2), pad=(1, 1)))
        taps["ppocrv6.stem1"] = x.copy()
        x = conv_bn(x, "backbone.conv1.conv2", stride=(2, 2), pad=(1, 1))
        taps["ppocrv6.stem2"] = x.copy()
    else:
        x = _relu(conv_bn(x, "backbone.conv1.stem1", stride=(2, 2), pad=(1, 1)))
        taps["ppocrv6.large_stem1"] = x.copy()
        x2 = _relu(conv_bn(_same_pad_k2(x, 0.0), "backbone.conv1.stem2a", stride=(1, 1), pad=(0, 0)))
        taps["ppocrv6.large_stem2a"] = x2.copy()
        x2 = _relu(conv_bn(_same_pad_k2(x2, 0.0), "backbone.conv1.stem2b", stride=(1, 1), pad=(0, 0)))
        taps["ppocrv6.large_stem2b"] = x2.copy()
        xp = _same_pad_k2(x, float("-inf"))
        x1 = np.maximum(np.maximum(xp[:, :-1, :-1], xp[:, :-1, 1:]),
                        np.maximum(xp[:, 1:, :-1], xp[:, 1:, 1:]))
        cat = np.concatenate([x1, x2], axis=0)
        taps["ppocrv6.large_cat"] = cat.copy()
        x = _relu(conv_bn(cat, "backbone.conv1.stem3", stride=(2, 2), pad=(1, 1)))
        taps["ppocrv6.large_stem3"] = x.copy()
        x = _relu(conv_bn(x, "backbone.conv1.stem4", stride=(1, 1), pad=(0, 0)))
        taps["ppocrv6.large_stem"] = x.copy()

    # 2. Backbone stages (unfused RepDWConv + masked SE)
    valid_cols = min(x.shape[2], max(1, (seq_len + 3) // 4))
    for stage_num, si in ((2, 0), (3, 1), (4, 2), (5, 3)):
        bi = 0
        while True:
            bp = f"backbone.blocks{stage_num}.{bi}"
            if f"{bp}.channel_mixer.expand.conv.weight" not in data:
                break
            has_rep = f"{bp}.token_mixer.rep_dw.conv.conv.weight" in data
            if has_rep:
                rp = f"{bp}.token_mixer.rep_dw"
                c_out = conv_bn(x, f"{rp}.conv", stride=(1, 1), pad=(1, 1), groups=x.shape[0])
                c1_out = _conv2d(x, data[f"{rp}.conv1.weight"], stride=(1, 1), pad=(0, 0), groups=x.shape[0])
                y = _bn2d(c_out + c1_out + x, data[f"{rp}.bn.weight"], data[f"{rp}.bn.bias"],
                          data[f"{rp}.bn.running_mean"], data[f"{rp}.bn.running_var"])
            else:
                down = (bi == 0 and stage_num in (4, 5))
                y = conv_bn(x, f"{bp}.token_mixer.dw_conv", stride=(2 if down else 1, 1), pad=(1, 1), groups=x.shape[0])
            if f"{bp}.token_mixer.se.conv1.weight" in data:
                se_mean = y[:, :, :valid_cols].mean(axis=(1, 2), keepdims=True)
                g = _relu(_conv2d(se_mean, data[f"{bp}.token_mixer.se.conv1.weight"],
                                  data[f"{bp}.token_mixer.se.conv1.bias"]))
                g = _hardsigmoid(_conv2d(g, data[f"{bp}.token_mixer.se.conv2.weight"],
                                         data[f"{bp}.token_mixer.se.conv2.bias"]))
                y = y * g
            z = _gelu(conv_bn(y, f"{bp}.channel_mixer.expand"))
            out = conv_bn(z, f"{bp}.channel_mixer.compress")
            x = (y + out) if has_rep else out
            bi += 1
        taps[f"ppocrv6.stage{si + 1}"] = x.copy()

    # 3. avg_pool2d((h, 2))
    fh, fw = x.shape[1], x.shape[2]
    pw = fw // 2
    feat = x[:, :, :pw * 2].reshape(x.shape[0], fh, pw, 2).mean(axis=(1, 3), keepdims=False)[:, None, :]
    out_len = max(1, min(pw, seq_len // 8))

    # 4. Neck + Head
    if variant == "tiny":
        seq_c = feat[:, 0, :]  # (C, pw)
        g1 = _conv1d(seq_c, data["head.guide_layer.block.0.weight"], pad=2, groups=seq_c.shape[0])
        g1 = _hardswish(_bn1d(g1, data["head.guide_layer.block.1.weight"], data["head.guide_layer.block.1.bias"],
                              data["head.guide_layer.block.1.running_mean"], data["head.guide_layer.block.1.running_var"]))
        g2 = _conv1d(g1, data["head.guide_layer.block.3.weight"], pad=0, groups=1)
        g2 = _hardswish(_bn1d(g2, data["head.guide_layer.block.4.weight"], data["head.guide_layer.block.4.bias"],
                              data["head.guide_layer.block.4.running_mean"], data["head.guide_layer.block.4.running_var"]))
        seq = g2[:, :out_len].T  # (out_len, C)
        taps["ppocrv6.head_input"] = seq.copy()
        h1 = seq @ data["head.fc1.weight"].T + data["head.fc1.bias"]
        logits = h1 @ data["head.fc2.weight"].T + data["head.fc2.bias"]
    else:
        skip = _silu(conv_bn(feat, "neck.skip_conv", bn_name="norm"))
        z = _silu(conv_bn(feat, "neck.conv_reduce", bn_name="norm"))
        z[:, :, out_len:] = 0.0
        loc = _conv2d(z, data["neck.local_conv.0.weight"], pad=(0, 3), groups=z.shape[0])
        loc = _silu(_bn2d(loc, data["neck.local_conv.1.weight"], data["neck.local_conv.1.bias"],
                          data["neck.local_conv.1.running_mean"], data["neck.local_conv.1.running_var"]))
        z = z + loc
        z[:, :, out_len:] = 0.0
        # Flatten to (W', C)
        tok = z[:, 0, :].T  # (pw, D)
        D = tok.shape[1]
        heads = 8
        hd = D // heads
        for bi in range(2):
            sp = f"neck.svtr_block.{bi}"
            ln1 = _layernorm(tok, data[f"{sp}.norm1.weight"], data[f"{sp}.norm1.bias"], 1e-5)
            qkv = ln1 @ data[f"{sp}.mixer.qkv.weight"].T + data[f"{sp}.mixer.qkv.bias"]
            qkv = qkv.reshape(pw, 3, heads, hd)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # (pw, heads, hd)
            attn_out = np.zeros((pw, heads, hd), dtype=np.float32)
            for hd_i in range(heads):
                scores = (q[:, hd_i, :] @ k[:, hd_i, :].T) / math.sqrt(hd)
                scores[:, out_len:] = -1e9  # mask padded keys
                probs = _softmax(scores, axis=-1)
                attn_out[:, hd_i, :] = probs @ v[:, hd_i, :]
            attn_flat = attn_out.reshape(pw, D)
            tok = tok + (attn_flat @ data[f"{sp}.mixer.proj.weight"].T + data[f"{sp}.mixer.proj.bias"])
            ln2 = _layernorm(tok, data[f"{sp}.norm2.weight"], data[f"{sp}.norm2.bias"], 1e-5)
            mlp = _silu(ln2 @ data[f"{sp}.mlp.fc1.weight"].T + data[f"{sp}.mlp.fc1.bias"])
            mlp = mlp @ data[f"{sp}.mlp.fc2.weight"].T + data[f"{sp}.mlp.fc2.bias"]
            tok = tok + mlp
        tok = _layernorm(tok, data["neck.norm.weight"], data["neck.norm.bias"], 1e-6)
        tok = tok + skip[:, 0, :].T
        tok = tok[:out_len]
        taps["ppocrv6.head_input"] = tok.copy()
        logits = tok @ data["head.fc.weight"].T + data["head.fc.bias"]

    taps["ppocrv6.logits"] = logits.astype(np.float32)

    # Greedy CTC decode
    out_chars = []
    last = -1
    for t in range(logits.shape[0]):
        best = int(np.argmax(logits[t]))
        if best > 0 and best != last and best - 1 < len(vocab):
            out_chars.append(vocab[best - 1])
        last = best
    return "".join(out_chars), taps


# ---------------------------------------------------------------------------
# Synthetic deterministic Kraken checkpoint builder (tiny / small)
# ---------------------------------------------------------------------------

def build_synthetic_kraken_ckpt(out_st: Path, variant: str, height: int = 96, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    uid = f"00000000-0000-4000-8000-{seed:012d}"
    pfx = f"{uid}.nn."
    tensors: dict[str, np.ndarray] = {}

    def r_w(shape, scale=0.15):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def add_bn(name: str, c: int):
        tensors[pfx + name + ".weight"] = (0.7 + 0.6 * rng.random(c)).astype(np.float32)
        tensors[pfx + name + ".bias"] = (rng.standard_normal(c) * 0.1).astype(np.float32)
        tensors[pfx + name + ".running_mean"] = (rng.standard_normal(c) * 0.2).astype(np.float32)
        tensors[pfx + name + ".running_var"] = (0.5 + rng.random(c)).astype(np.float32)
        tensors[pfx + name + ".num_batches_tracked"] = np.array(10, dtype=np.int64)

    def add_conv_bn(name: str, oc: int, ic: int, kh: int, kw: int, groups: int = 1, bn_name: str = "bn"):
        tensors[pfx + name + ".conv.weight"] = r_w((oc, ic // groups, kh, kw), 0.12)
        add_bn(f"{name}.{bn_name}", oc)

    def add_linear(name: str, oc: int, ic: int, scale: float = 0.1):
        tensors[pfx + name + ".weight"] = r_w((oc, ic), scale)
        tensors[pfx + name + ".bias"] = (rng.standard_normal(oc) * 0.05).astype(np.float32)

    # Medieval diplomatic NFD codec (includes combining tilde, long s, ash, abbreviation)
    graphemes = [" ", "a", "e", "i", "n", "o", "r", "s", "t", "u", "ſ", "æ", "\u0303", "ꝑ", "."]
    codec = {g: [idx + 1] for idx, g in enumerate(graphemes)}
    num_classes = len(graphemes) + 1

    if variant == "tiny":
        add_conv_bn("backbone.conv1.conv1", 24, 3, 3, 3)
        add_conv_bn("backbone.conv1.conv2", 48, 24, 3, 3)
        stages = {
            2: [(48, 48, 1, True)],
            3: [(48, 48, 1, False)],
            4: [(48, 96, 2, False), (96, 96, 1, True)],
            5: [(96, 160, 2, False), (160, 160, 1, True)],
        }
    elif variant == "small":
        add_conv_bn("backbone.conv1.stem1", 48, 3, 3, 3)
        add_conv_bn("backbone.conv1.stem2a", 24, 48, 2, 2)
        add_conv_bn("backbone.conv1.stem2b", 48, 24, 2, 2)
        add_conv_bn("backbone.conv1.stem3", 48, 96, 3, 3)
        add_conv_bn("backbone.conv1.stem4", 96, 48, 1, 1)
        stages = {
            2: [(96, 96, 1, True)],
            3: [(96, 96, 1, False)],
            4: [(96, 192, 2, False), (192, 192, 1, True)],
            5: [(192, 384, 2, False), (384, 384, 1, True)],
        }
    else:
        raise ValueError(variant)

    for s_num, blks in stages.items():
        for bi, (ic, oc, stride_h, use_se) in enumerate(blks):
            bp = f"backbone.blocks{s_num}.{bi}"
            has_res = (ic == oc and stride_h == 1)
            if has_res:
                add_conv_bn(f"{bp}.token_mixer.rep_dw.conv", ic, ic, 3, 3, groups=ic)
                tensors[pfx + f"{bp}.token_mixer.rep_dw.conv1.weight"] = r_w((ic, 1, 1, 1), 0.15)
                add_bn(f"{bp}.token_mixer.rep_dw.bn", ic)
            else:
                add_conv_bn(f"{bp}.token_mixer.dw_conv", ic, ic, 3, 3, groups=ic)
            if use_se:
                mid = max(1, ic // 4)
                tensors[pfx + f"{bp}.token_mixer.se.conv1.weight"] = r_w((mid, ic, 1, 1), 0.12)
                tensors[pfx + f"{bp}.token_mixer.se.conv1.bias"] = r_w((mid,), 0.05)
                tensors[pfx + f"{bp}.token_mixer.se.conv2.weight"] = r_w((ic, mid, 1, 1), 0.12)
                tensors[pfx + f"{bp}.token_mixer.se.conv2.bias"] = r_w((ic,), 0.05)
            add_conv_bn(f"{bp}.channel_mixer.expand", ic * 2, ic, 1, 1)
            add_conv_bn(f"{bp}.channel_mixer.compress", oc, ic * 2, 1, 1)

    if variant == "tiny":
        tensors[pfx + "head.guide_layer.block.0.weight"] = r_w((160, 1, 5), 0.12)
        add_bn("head.guide_layer.block.1", 160)
        tensors[pfx + "head.guide_layer.block.3.weight"] = r_w((160, 160, 1), 0.08)
        add_bn("head.guide_layer.block.4", 160)
        add_linear("head.fc1", 80, 160, 0.1)
        add_linear("head.fc2", num_classes, 80, 0.25)
        # Bias slightly away from blank so synthetic image decodes non-empty text
        tensors[pfx + "head.fc2.bias"][0] = -0.6
    else:
        D = 120
        add_conv_bn("neck.skip_conv", D, 384, 1, 1, bn_name="norm")
        add_conv_bn("neck.conv_reduce", D, 384, 1, 1, bn_name="norm")
        tensors[pfx + "neck.local_conv.0.weight"] = r_w((D, 1, 1, 7), 0.12)
        add_bn("neck.local_conv.1", D)
        for bi in range(2):
            sp = f"neck.svtr_block.{bi}"
            tensors[pfx + f"{sp}.norm1.weight"] = (0.8 + 0.4 * rng.random(D)).astype(np.float32)
            tensors[pfx + f"{sp}.norm1.bias"] = r_w((D,), 0.05)
            add_linear(f"{sp}.mixer.qkv", D * 3, D, 0.08)
            add_linear(f"{sp}.mixer.proj", D, D, 0.08)
            tensors[pfx + f"{sp}.norm2.weight"] = (0.8 + 0.4 * rng.random(D)).astype(np.float32)
            tensors[pfx + f"{sp}.norm2.bias"] = r_w((D,), 0.05)
            add_linear(f"{sp}.mlp.fc1", D * 2, D, 0.08)
            add_linear(f"{sp}.mlp.fc2", D, D * 2, 0.08)
        tensors[pfx + "neck.norm.weight"] = (0.8 + 0.4 * rng.random(D)).astype(np.float32)
        tensors[pfx + "neck.norm.bias"] = r_w((D,), 0.05)
        add_linear("head.fc", num_classes, D, 0.25)
        tensors[pfx + "head.fc.bias"][0] = -0.6

    kmeta = {
        uid: {
            "_kraken_min_version": "7.0.0",
            "_tasks": ["recognition"],
            "_model": "PPOCRv6Model",
            "variant": variant,
            "num_classes": num_classes,
            "height": height,
            "codec": codec,
            "seg_type": "baselines",
            "one_channel_mode": "RGB",
            "legacy_polygons": False,
        }
    }
    save_file(tensors, str(out_st), metadata={"kraken_meta": json.dumps(kmeta)})


def write_ref_gguf(path: Path, taps: dict[str, np.ndarray]) -> None:
    w = gguf.GGUFWriter(str(path), arch="reference")
    for name, arr in taps.items():
        w.add_tensor(name, np.ascontiguousarray(arr.astype(np.float32)), raw_dtype=gguf.GGMLQuantizationType.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def verify_checkpoint(st_path: Path, test_bin: Path, tmp_dir: Path, label: str, fp32: bool = True) -> None:
    gguf_path = tmp_dir / f"{label}.gguf"
    cmd = [sys.executable, str(CONVERTER), "--model-dir", str(st_path), "--output", str(gguf_path)]
    if fp32:
        cmd.append("--fp32")
    subprocess.run(cmd, check=True)
    subprocess.run([sys.executable, str(STRUCT_CHECK), str(gguf_path)], check=True)

    # Read input height from converted GGUF
    reader = gguf.GGUFReader(str(gguf_path))
    source_fmt = bytes(reader.fields["ppocrv6.source_format"].parts[-1]).decode("utf-8")
    assert source_fmt == "kraken", source_fmt
    H = int(reader.fields["ppocrv6.input_height"].parts[-1][0])

    # Build a deterministic RGB manuscript-like stripe image of height H
    rng = np.random.default_rng(12345)
    img_w = 192
    img = np.full((H, img_w, 3), 235, dtype=np.uint8)
    for x in range(12, img_w - 12, 11):
        img[H // 5: 4 * H // 5, x:x + 4, :] = rng.integers(15, 70, size=(3 * H // 5, 4, 3), dtype=np.uint8)
    img_path = tmp_dir / f"{label}_line.png"
    Image.fromarray(img, mode="RGB").save(img_path)

    py_text, taps = kraken_numpy_forward(st_path, img, pad_x=16)
    ref_path = tmp_dir / f"{label}_ref.gguf"
    write_ref_gguf(ref_path, taps)

    env = os.environ.copy()
    env["PPOCRV6_REF"] = str(ref_path)
    env["CRISPEMBED_PPOCRV6_FORCE_CPU"] = "1"
    proc = subprocess.run([str(test_bin), str(gguf_path), str(img_path)],
                          capture_output=True, text=True, env=env, check=True)

    m_text = re.search(r"^text=(.*)$", proc.stdout, re.MULTILINE)
    assert m_text is not None, f"missing text= in stdout:\n{proc.stdout}"
    cpp_text = m_text.group(1)
    assert "parity=PASS" in proc.stdout, f"batch parity failed:\n{proc.stdout}"

    # Parse logits diff from stderr
    stderr = proc.stderr
    m_logits = re.search(r"\[ppocrv6-diff\] (?:ppocrv6\.)?logits .*?cos(?:_min)?=([0-9.]+).*?(PASS|FAIL)", stderr)
    assert m_logits is not None, f"missing logits diff in stderr:\n{stderr}"
    logits_cos = float(m_logits.group(1))
    logits_verdict = m_logits.group(2)

    m_max = re.search(r"\[ppocrv6-diff\] ppocrv6\.logits .*?max_abs=([0-9.eE+-]+)", stderr)
    max_abs_str = m_max.group(1) if m_max else "n/a"

    assert cpp_text == py_text, (
        f"[{label}] decoded text mismatch!\n  python={py_text!r}\n  cpp   ={cpp_text!r}\nstderr:\n{stderr}"
    )
    cos_floor = 0.99995 if fp32 else 0.999
    assert logits_verdict == "PASS" and logits_cos >= cos_floor, (
        f"[{label}] logits parity failed: cos={logits_cos} verdict={logits_verdict}\nstderr:\n{stderr}"
    )

    # Verify kill-switch CRISPEMBED_PPOCRV6_KRAKEN=0 rejects Kraken GGUFs cleanly
    env_off = os.environ.copy()
    env_off["CRISPEMBED_PPOCRV6_KRAKEN"] = "0"
    proc_off = subprocess.run([str(test_bin), str(gguf_path), str(img_path)],
                              capture_output=True, text=True, env=env_off)
    assert proc_off.returncode != 0, f"[{label}] expected CRISPEMBED_PPOCRV6_KRAKEN=0 to fail init"

    print(f"PASS [{label}] (fp32={fp32}, H={H}): text={cpp_text!r} logits_cos={logits_cos:.6f} max_abs={max_abs_str}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", type=Path, default=DEFAULT_BIN, help="Path to test-ppocrv6-rec binary")
    ap.add_argument("--real-safetensors", type=Path, nargs="*", default=[],
                    help="Optional real Kraken .safetensors files to verify alongside synthetic tests")
    args = ap.parse_args()

    if not args.bin.exists():
        raise SystemExit(f"missing test binary {args.bin}; build target test-ppocrv6-rec first")

    with tempfile.TemporaryDirectory(prefix="ppocrv6_kraken_test_") as td:
        tmp = Path(td)
        for variant, seed in (("tiny", 101), ("small", 202)):
            st_path = tmp / f"synth_{variant}.safetensors"
            build_synthetic_kraken_ckpt(st_path, variant=variant, height=96, seed=seed)
            verify_checkpoint(st_path, args.bin, tmp, f"synth_{variant}_f32", fp32=True)
            verify_checkpoint(st_path, args.bin, tmp, f"synth_{variant}_f16", fp32=False)

        for idx, real_st in enumerate(args.real_safetensors):
            verify_checkpoint(real_st, args.bin, tmp, f"real_{idx}_{real_st.stem}_f32", fp32=True)
            verify_checkpoint(real_st, args.bin, tmp, f"real_{idx}_{real_st.stem}_f16", fp32=False)

    print("ALL KRAKEN PP-OCRV6 PARITY CHECKS PASSED")


if __name__ == "__main__":
    main()
