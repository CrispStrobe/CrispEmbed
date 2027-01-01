#!/usr/bin/env python3
"""End-to-end Python↔C++ numerical parity test for Kraken BLLA (HTR-03).

Tests:
1. Model-free C++ unit tests (two-column + marginalia + separator split + blank page).
2. Synthetic deterministic BLLA GGUF (Conv+ReLU+GroupNorm+Lbx+Lby+Conv+Sigmoid)
   compared float-for-float against an independent NumPy reference of Kraken VGSL.
3. Optional real blla.mlmodel conversion & exact heatmap numerical parity (F32 & F16),
   plus CRISPEMBED_KRAKEN_BLLA=0 kill-switch verification.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import gguf
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
CONVERTER = REPO_ROOT / "models" / "convert-kraken-blla-to-gguf.py"
DEFAULT_BIN = REPO_ROOT / "build" / "test-kraken-blla"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def _conv2d_ref(x: np.ndarray, w: np.ndarray, b: np.ndarray, sh: int, sw: int) -> np.ndarray:
    ic, h, width = x.shape
    oc, _, kh, kw = w.shape
    ph, pw = kh // 2, kw // 2
    xp = np.pad(x, ((0, 0), (ph, ph), (pw, pw)), mode="constant") if (ph or pw) else x
    oh = (h + 2 * ph - kh) // sh + 1
    ow = (width + 2 * pw - kw) // sw + 1
    cols = np.empty((ic * kh * kw, oh * ow), dtype=np.float32)
    idx = 0
    for c in range(ic):
        for ky in range(kh):
            for kx in range(kw):
                cols[idx] = xp[c, ky:ky + oh * sh:sh, kx:kx + ow * sw:sw].reshape(-1)
                idx += 1
    out = (w.reshape(oc, -1) @ cols).reshape(oc, oh, ow)
    return out + b[:, None, None]


def _group_norm_ref(x: np.ndarray, num_groups: int, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    c, h, width = x.shape
    xg = x.reshape(num_groups, c // num_groups, h, width).astype(np.float64)
    mean = xg.mean(axis=(1, 2, 3), keepdims=True)
    var = ((xg - mean) ** 2).mean(axis=(1, 2, 3), keepdims=True)
    yn = ((xg - mean) / np.sqrt(var + 1e-5)).reshape(c, h, width).astype(np.float32)
    return yn * w[:, None, None] + b[:, None, None]


def _lstm_dir_ref(seq: np.ndarray, w_ih: np.ndarray, w_hh: np.ndarray, b: np.ndarray, reverse: bool) -> np.ndarray:
    # seq: [T, I], w_ih: [4H, I], w_hh: [4H, H], b: [4H] (i, f, g, o)
    T, _ = seq.shape
    H = w_hh.shape[1]
    proj = seq @ w_ih.T + b[None, :]
    h = np.zeros((H,), dtype=np.float32)
    c = np.zeros((H,), dtype=np.float32)
    out = np.zeros((T, H), dtype=np.float32)
    order = range(T - 1, -1, -1) if reverse else range(T)
    for t in order:
        gates = proj[t] + w_hh @ h
        ig = _sigmoid(gates[0:H])
        fg = _sigmoid(gates[H:2 * H])
        gg = np.tanh(gates[2 * H:3 * H])
        og = _sigmoid(gates[3 * H:4 * H])
        c = fg * c + ig * gg
        h = og * np.tanh(c)
        out[t] = h
    return out


def _bilstm_2d_ref(x: np.ndarray, vertical: bool, fw_ih, fw_hh, fb, bw_ih, bw_hh, bb) -> np.ndarray:
    c, h, width = x.shape
    H = fw_hh.shape[1]
    out = np.zeros((2 * H, h, width), dtype=np.float32)
    if not vertical:
        for y in range(h):
            seq = x[:, y, :].T  # [W, C]
            hf = _lstm_dir_ref(seq, fw_ih, fw_hh, fb, False)
            hb = _lstm_dir_ref(seq, bw_ih, bw_hh, bb, True)
            out[:H, y, :] = hf.T
            out[H:, y, :] = hb.T
    else:
        for xx in range(width):
            seq = x[:, :, xx].T  # [H, C]
            hf = _lstm_dir_ref(seq, fw_ih, fw_hh, fb, False)
            hb = _lstm_dir_ref(seq, bw_ih, bw_hh, bb, True)
            out[:H, :, xx] = hf.T
            out[H:, :, xx] = hb.T
    return out


def numpy_blla_forward(layer_specs: list[str], tensors: dict[str, np.ndarray], img_rgb: np.ndarray) -> np.ndarray:
    arr = img_rgb.astype(np.float32) / 255.0
    x = (float(arr.max()) - arr).transpose(2, 0, 1).copy()  # [3, H, W]
    for spec in layer_specs:
        parts = spec.split(":")
        kind, idx = parts[0], int(parts[1])
        p = f"blla.l{idx}."
        if kind == "conv":
            ic, oc, kh, kw, sh, sw = map(int, parts[2:8])
            act = parts[8]
            w = tensors[p + "w"].reshape(oc, ic, kh, kw)
            b = tensors[p + "b"]
            x = _conv2d_ref(x, w, b, sh, sw)
            if act == "relu":
                x = np.maximum(x, 0.0)
        elif kind == "gn":
            ng = int(parts[2])
            x = _group_norm_ref(x, ng, tensors[p + "w"], tensors[p + "b"])
        elif kind in ("bilstm_x", "bilstm_y"):
            x = _bilstm_2d_ref(
                x,
                kind == "bilstm_y",
                tensors[p + "fwd.w_ih"],
                tensors[p + "fwd.w_hh"],
                tensors[p + "fwd.b"],
                tensors[p + "bwd.w_ih"],
                tensors[p + "bwd.w_hh"],
                tensors[p + "bwd.b"],
            )
    return _sigmoid(x).astype(np.float32)


def read_heatmap_bin(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    c, h, w = struct.unpack("<3i", raw[:12])
    return np.frombuffer(raw[12:], dtype="<f4").reshape(c, h, w).copy()


def compare_heatmaps(label: str, ref: np.ndarray, got: np.ndarray, max_tol: float, cos_tol: float) -> None:
    assert ref.shape == got.shape, f"[{label}] shape mismatch: ref={ref.shape} got={got.shape}"
    diff = np.abs(ref - got)
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    dot = float(np.dot(ref.ravel().astype(np.float64), got.ravel().astype(np.float64)))
    denom = float(np.linalg.norm(ref.ravel().astype(np.float64)) * np.linalg.norm(got.ravel().astype(np.float64)) + 1e-30)
    cos = dot / denom
    assert max_abs <= max_tol and cos >= cos_tol, (
        f"[{label}] parity FAILED: max_abs={max_abs:.6g} (tol={max_tol}) cos={cos:.7f} (tol={cos_tol})"
    )
    print(f"PASS [{label}] shape={got.shape} cos={cos:.7f} max_abs={max_abs:.4g} mean_abs={mean_abs:.4g}")


GENIZAH_LIKE_SPECS = [
    # Same 17-layer topology as isaacmg/kraken-genizah-segmenter (7 convs incl.
    # 7x7 stride-2 stem, 3x3 stride-2, three 3x3, 1x1 + GN(4), separable
    # horizontal/vertical BiLSTM pairs, 1x1 output head).
    "conv:0:3:8:7:7:2:2:relu",
    "gn:1:4:8",
    "conv:2:8:12:3:3:2:2:relu",
    "gn:3:4:12",
    "conv:4:12:12:3:3:1:1:relu",
    "gn:5:4:12",
    "conv:6:12:16:3:3:1:1:relu",
    "gn:7:4:16",
    "conv:8:16:16:3:3:1:1:relu",
    "gn:9:4:16",
    "bilstm_x:10:16:6",
    "bilstm_y:11:12:6",
    "conv:12:12:8:1:1:1:1:relu",
    "gn:13:4:8",
    "bilstm_y:14:8:5",
    "bilstm_x:15:10:5",
    "conv:16:10:4:1:1:1:1:linear",
]


def build_synthetic_blla_gguf(out_gguf: Path, height: int = 64, seed: int = 77,
                              specs: list[str] | None = None) -> tuple[list[str], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    if specs is None:
        specs = [
            "conv:0:3:8:7:7:2:2:relu",
            "gn:1:4:8",
            "conv:2:8:16:3:3:2:2:relu",
            "gn:3:4:16",
            "bilstm_x:4:16:8",
            "bilstm_y:5:16:8",
            "conv:6:16:8:1:1:1:1:relu",
            "gn:7:4:8",
            "bilstm_y:8:8:6",
            "bilstm_x:9:12:6",
            "conv:10:12:4:1:1:1:1:linear",
        ]
    tensors: dict[str, np.ndarray] = {}

    def rw(shape, s=0.18):
        return (rng.standard_normal(shape) * s).astype(np.float32)

    for sp in specs:
        parts = sp.split(":")
        kind, idx = parts[0], int(parts[1])
        p = f"blla.l{idx}."
        if kind == "conv":
            ic, oc, kh, kw = map(int, parts[2:6])
            tensors[p + "w"] = rw((oc, ic, kh, kw))
            tensors[p + "b"] = rw((oc,), 0.05)
        elif kind == "gn":
            ch = int(parts[3])
            tensors[p + "w"] = (0.7 + 0.6 * rng.random(ch)).astype(np.float32)
            tensors[p + "b"] = rw((ch,), 0.05)
        else:
            ic, hs = int(parts[2]), int(parts[3])
            for d in ("fwd", "bwd"):
                tensors[f"{p}{d}.w_ih"] = rw((4 * hs, ic))
                tensors[f"{p}{d}.w_hh"] = rw((4 * hs, hs))
                b = rw((4 * hs,), 0.1)
                b[hs:2 * hs] += 1.5
                tensors[f"{p}{d}.b"] = b

    writer = gguf.GGUFWriter(str(out_gguf), arch="kraken_blla")
    writer.add_string("general.name", "synth-kraken-blla")
    writer.add_string("general.license", "Apache-2.0")
    writer.add_uint32("blla.input_height", height)
    writer.add_uint32("blla.input_width", 0)
    writer.add_uint32("blla.input_channels", 3)
    writer.add_uint32("blla.num_classes", 4)
    writer.add_uint32("blla.start_sep_idx", 0)
    writer.add_uint32("blla.end_sep_idx", 1)
    writer.add_uint32("blla.baseline_idx", 2)
    writer.add_uint32("blla.region_idx", 3)
    writer.add_array("blla.layer_specs", specs)
    named = [f"l{sp.split(':')[1]}" for sp in specs]
    writer.add_array("blla.layer_names", named)
    for k in sorted(tensors):
        v = tensors[k]
        if v.ndim == 4:
            v = v.reshape(v.shape[0], -1)
        writer.add_tensor(k, v, raw_dtype=gguf.GGMLQuantizationType.F32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return specs, tensors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--real-mlmodel", type=Path, default=None,
                    help="Optional real blla.mlmodel for full real-weight parity check")
    args = ap.parse_args()

    if not args.bin.exists():
        raise SystemExit(f"missing test binary {args.bin}; build target test-kraken-blla first")

    # 1. Model-free C++ unit tests
    subprocess.run([str(args.bin), "--unit"], check=True)

    with tempfile.TemporaryDirectory(prefix="kraken_blla_test_") as td:
        tmp = Path(td)

        # 2. Synthetic F32 parity test
        synth_gguf = tmp / "synth_blla.gguf"
        specs, tensors = build_synthetic_blla_gguf(synth_gguf, height=64)
        rng = np.random.default_rng(99)
        img = rng.integers(20, 245, size=(64, 80, 3), dtype=np.uint8)
        img_path = tmp / "synth_page.png"
        Image.fromarray(img, mode="RGB").save(img_path)

        ref_hm = numpy_blla_forward(specs, tensors, img)
        dump_bin = tmp / "synth_hm.bin"
        proc = subprocess.run([str(args.bin), str(synth_gguf), str(img_path),
                               "--dump-heatmap", str(dump_bin), "--threads", "2"],
                              capture_output=True, text=True, check=True)
        parsed = json.loads(proc.stdout)
        assert parsed["width"] == 80 and parsed["height"] == 64
        got_hm = read_heatmap_bin(dump_bin)
        compare_heatmaps("synth_blla_f32", ref_hm, got_hm, max_tol=1e-5, cos_tol=0.999999)

        # 2b. Genizah 17-layer topology + Pillow LANCZOS preprocessing path
        # (source height 96 != model height 64, width = int(w*64/96)).
        gen_specs = GENIZAH_LIKE_SPECS
        gen_gguf = tmp / "synth_genizah.gguf"
        gen_specs, gen_tensors = build_synthetic_blla_gguf(gen_gguf, height=64, seed=123, specs=gen_specs)
        rng2 = np.random.default_rng(101)
        img2 = rng2.integers(20, 245, size=(96, 120, 3), dtype=np.uint8)
        img2_path = tmp / "synth_genizah_page.png"
        Image.fromarray(img2, mode="RGB").save(img2_path)
        # Reference preprocessing mirrors kraken's pil_fixed_resize (LANCZOS,
        # width = int(w*height/h)) + /255 + tensor_invert(max - im).
        resized = np.asarray(Image.fromarray(img2, mode="RGB").resize((80, 64), Image.Resampling.LANCZOS))
        ref_gen = numpy_blla_forward(gen_specs, gen_tensors, resized)
        dump_gen = tmp / "synth_genizah_hm.bin"
        proc_gen = subprocess.run([str(args.bin), str(gen_gguf), str(img2_path),
                                   "--dump-heatmap", str(dump_gen), "--threads", "2"],
                                  capture_output=True, text=True, check=True)
        parsed_gen = json.loads(proc_gen.stdout)
        assert parsed_gen["width"] == 120 and parsed_gen["height"] == 96
        got_gen = read_heatmap_bin(dump_gen)
        assert got_gen.shape[2] == 20, f"expected resized width 80 -> heatmap W 20, got {got_gen.shape}"
        compare_heatmaps("synth_genizah_resize_f32", ref_gen, got_gen, max_tol=1e-5, cos_tol=0.999999)

        # Verify kill-switch CRISPEMBED_KRAKEN_BLLA=0
        env_off = os.environ.copy()
        env_off["CRISPEMBED_KRAKEN_BLLA"] = "0"
        proc_off = subprocess.run([str(args.bin), str(synth_gguf), str(img_path)],
                                  capture_output=True, text=True, env=env_off)
        assert proc_off.returncode != 0, "expected CRISPEMBED_KRAKEN_BLLA=0 to fail init"

        # 3. Optional real blla.mlmodel parity check (resized to H=256 via CRISPEMBED_BLLA_MAX_HEIGHT for fast exact diff)
        if args.real_mlmodel is not None:
            sys.path.insert(0, str(CONVERTER.parent))
            import importlib.util
            spec_mod = importlib.util.spec_from_file_location("blla_conv", str(CONVERTER))
            mod = importlib.util.module_from_spec(spec_mod)
            spec_mod.loader.exec_module(mod)
            _, real_specs, real_tensors = mod.parse_mlmodel(args.real_mlmodel)

            img_r = rng.integers(20, 245, size=(256, 192, 3), dtype=np.uint8)
            img_r_path = tmp / "real_probe.png"
            Image.fromarray(img_r, mode="RGB").save(img_r_path)
            ref_real = numpy_blla_forward(real_specs, real_tensors, img_r)

            for tag, extra_args, max_tol, cos_tol in (
                ("real_blla_f32", ["--fp32"], 1e-4, 0.999999),
                ("real_blla_f16", [], 5e-3, 0.9999),
            ):
                out_g = tmp / f"{tag}.gguf"
                subprocess.run([sys.executable, str(CONVERTER), "--input", str(args.real_mlmodel),
                                "--output", str(out_g)] + extra_args, check=True)
                out_hm = tmp / f"{tag}.bin"
                env = os.environ.copy()
                env["CRISPEMBED_BLLA_MAX_HEIGHT"] = "256"
                subprocess.run([str(args.bin), str(out_g), str(img_r_path),
                                "--dump-heatmap", str(out_hm), "--threads", "4"],
                               capture_output=True, text=True, env=env, check=True)
                got_real = read_heatmap_bin(out_hm)
                compare_heatmaps(tag, ref_real, got_real, max_tol=max_tol, cos_tol=cos_tol)

    print("ALL KRAKEN BLLA PARITY CHECKS PASSED")


if __name__ == "__main__":
    main()
