#!/usr/bin/env python3
"""Convert a Kraken 7 TorchVGSL segmentation model (.safetensors) to CrispEmbed GGUF.

Reads the ``kraken_meta`` JSON metadata that kraken 7 stores in the safetensors
file, parses the VGSL specification and maps the UUID-prefixed tensors into the
canonical ``kraken_blla`` GGUF layout consumed by src/kraken_blla.cpp:

  * convolution weights (``<prefix>.nn.<Name>.co.{weight,bias}``) -> blla.l<i>.{w,b}
  * GroupNorm affine parameters (``<prefix>.nn.<Name>.layer.{weight,bias}``) -> blla.l<i>.{w,b}
  * bidirectional torch LSTM weights (``...layer.weight_ih_l0`` etc., both
    directions) -> blla.l<i>.{fwd,bwd}.{w_ih,w_hh,b}; bias_ih + bias_hh summed
    exactly as torch.nn.LSTM does
  * output layer (dim=2 heatmap ``O{...}2lN``) -> 1x1 conv, activation linear in
    the graph (kraken keeps sigmoid output layers as logits and applies sigmoid
    after nearest upsampling, which is pointwise equivalent)
  * the VGSL spec, input geometry and class indices go into blla.* metadata

No PyTorch or kraken installation is required (only Python stdlib + numpy + gguf).
Validated against kraken 7.0.3 (Apollo/ALMAnaCH); the checkpoint's own metadata
records ``_kraken_min_version`` 5.0.0 and the same VGSL ops exist in kraken 5.3.

Usage:
  python3 models/convert-kraken-safetensors-to-gguf.py \
    --input ktivseg_e10.safetensors \
    --output kraken-genizah-blla-f16.gguf \
    --source-repo isaacmg/kraken-genizah-segmenter
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import struct
from pathlib import Path
from typing import Any

import gguf
import numpy as np


# ---------------------------------------------------------------------------
# safetensors reader (stdlib + numpy)
# ---------------------------------------------------------------------------

_DTYPE_MAP = {
    "F32": np.float32,
    "F16": np.float16,
    "F64": np.float64,
    "BF16": np.uint16,  # converted manually below
}


def read_safetensors(path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    raw = path.read_bytes()
    if len(raw) < 8:
        raise SystemExit(f"{path}: truncated safetensors file")
    header_len = struct.unpack("<Q", raw[:8])[0]
    if 8 + header_len > len(raw):
        raise SystemExit(f"{path}: corrupt safetensors header length")
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    metadata = header.pop("__metadata__", {}) or {}
    data = raw[8 + header_len :]
    tensors: dict[str, np.ndarray] = {}
    for name, info in header.items():
        dtype = info["dtype"]
        if dtype not in _DTYPE_MAP:
            raise SystemExit(f"{path}: unsupported safetensors dtype {dtype} for {name}")
        np_dtype = _DTYPE_MAP[dtype]
        begin, end = info["data_offsets"]
        arr = np.frombuffer(data[begin:end], dtype=np.dtype(np_dtype).newbyteorder("<"))
        if dtype == "BF16":
            arr = (arr.astype(np.uint32) << 16).view(np.float32)
        else:
            arr = arr.astype(np.float32, copy=False)
        tensors[name] = arr.reshape(info["shape"])
    return metadata, tensors


# ---------------------------------------------------------------------------
# VGSL parser (the subset used by Kraken segmentation models)
# ---------------------------------------------------------------------------

def _parse_name(raw: str | None) -> str | None:
    # The VGSL patterns capture the text between the braces.
    return raw


def parse_vgsl(vgsl: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Parse a sequential VGSL spec into the input header and ordered layers."""
    spec = vgsl.strip()
    if not spec.startswith("[") or not spec.endswith("]"):
        raise SystemExit(f"non-sequential VGSL spec unsupported: {vgsl!r}")
    tokens = spec[1:-1].split()
    if not tokens:
        raise SystemExit(f"empty VGSL spec: {vgsl!r}")
    m = re.match(r"(\d+),(\d+),(\d+),(\d+)", tokens[0])
    if not m:
        raise SystemExit(f"cannot parse VGSL input header: {tokens[0]!r}")
    batch, height, width, channels = (int(x) for x in m.groups())
    shape = (batch, channels, height, width)  # NCHW, width may be 0 (dynamic)
    layers: list[dict[str, Any]] = []
    idx = 0
    for tok in tokens[1:]:
        name = None
        rec: dict[str, Any] | None = None

        # Cr{C_0}7,7,64,2,2  (also Cl, Cs, Ct, Clr, Cm; optional T/dilation)
        cm = re.match(
            r"^C(?P<trans>T)?(?P<nl>s|t|r|lr|l|m)(?:\{(?P<name>\w+)\})?"
            r"(?P<kh>\d+),(?P<kw>\d+),(?P<out>\d+)"
            r"(?:,(?P<sh>\d+),(?P<sw>\d+))?"
            r"(?:,(?P<dh>\d+),(?P<dw>\d+))?$",
            tok,
        )
        if cm:
            if cm.group("trans"):
                raise SystemExit(f"transposed convolution unsupported: {tok}")
            kh, kw, out = int(cm.group("kh")), int(cm.group("kw")), int(cm.group("out"))
            sh = int(cm.group("sh") or 1)
            sw = int(cm.group("sw") or 1)
            dh = int(cm.group("dh") or 1)
            dw = int(cm.group("dw") or 1)
            if dh != 1 or dw != 1:
                raise SystemExit(f"convolution dilation unsupported by kraken_blla runtime: {tok}")
            ph = (kh - 1) // 2
            pw = (kw - 1) // 2
            if (kh - 1) // 2 != ph or (kw - 1) // 2 != pw:
                raise SystemExit(f"asymmetric padding unsupported: {tok}")
            _, in_c, in_h, in_w = shape
            oh = max((in_h + 2 * ph - kh) // sh + 1, 1) if in_h else 0
            ow = max((in_w + 2 * pw - kw) // sw + 1, 1) if in_w else 0
            nl = cm.group("nl")
            if nl == "r":
                act = "relu"
            elif nl == "l":
                act = "linear"
            elif nl == "s":
                # kraken ActConv2D keeps sigmoid outputs as logits; the runtime
                # applies sigmoid after the full network.
                act = "linear"
            else:
                raise SystemExit(f"unsupported conv nonlinearity {nl!r} in {tok}")
            name = _parse_name(cm.group("name"))
            rec = {
                "kind": "conv", "name": name, "in_ch": in_c, "out_ch": out,
                "kh": kh, "kw": kw, "sh": sh, "sw": sw, "act": act,
                "name_hint": f"conv_{idx}",
            }
            shape = (shape[0], out, oh, ow)

        # Gn{Gn_1}32
        if rec is None:
            gm = re.match(r"^Gn(?:\{(?P<name>\w+)\})?(?P<groups>\d+)$", tok)
            if gm:
                groups = int(gm.group("groups"))
                in_c = shape[1]
                if in_c % groups != 0:
                    raise SystemExit(f"GroupNorm groups {groups} does not divide channels {in_c} in {tok}")
                name = _parse_name(gm.group("name"))
                rec = {
                    "kind": "gn", "name": name, "groups": groups, "in_ch": in_c,
                    "name_hint": f"groupnorm_{idx}",
                }

        # Lbx{L_10}32 / Lby{...}32 / Lf/Lr ... (only bidirectional non-summarizing)
        if rec is None:
            lm = re.match(
                r"^L(?P<dir>f|r|b)(?P<dim>x|y)(?P<sum>s)?(?P<legacy>c|o)?"
                r"(?:\{(?P<name>\w+)\})?(?P<out>\d+)$",
                tok,
            )
            if lm:
                if lm.group("dir") != "b":
                    raise SystemExit(f"only bidirectional LSTMs are supported by kraken_blla runtime: {tok}")
                if lm.group("sum"):
                    raise SystemExit(f"summarizing LSTM unsupported: {tok}")
                if lm.group("legacy"):
                    raise SystemExit(f"legacy {lm.group('legacy')} LSTM unsupported: {tok}")
                hidden = int(lm.group("out"))
                in_c = shape[1]
                name = _parse_name(lm.group("name"))
                rec = {
                    "kind": "bilstm_x" if lm.group("dim") == "x" else "bilstm_y",
                    "name": name, "in_ch": in_c, "hidden": hidden,
                    "name_hint": f"lstm_{idx}",
                }
                shape = (shape[0], 2 * hidden, shape[2], shape[3])

        # O{l_16}2l4  (heatmap output: 1x1 conv with linear-in-graph sigmoid head)
        if rec is None:
            om = re.match(
                r"^O(?:\{(?P<name>\w+)\})?(?P<dim>2|1|0)(?P<type>l|s|c)(?P<aug>a)?(?P<out>\d+)$",
                tok,
            )
            if om:
                if om.group("dim") != "2":
                    raise SystemExit(f"only heatmap (dim=2) output layers are supported for segmentation: {tok}")
                if om.group("type") not in ("l", "s"):
                    raise SystemExit(f"unsupported output layer type: {tok}")
                out = int(om.group("out"))
                in_c = shape[1]
                name = _parse_name(om.group("name"))
                rec = {
                    "kind": "conv", "name": name, "in_ch": in_c, "out_ch": out,
                    "kh": 1, "kw": 1, "sh": 1, "sw": 1, "act": "linear",
                    "is_output": True, "name_hint": f"output_{idx}",
                }
                shape = (shape[0], out, shape[2], shape[3])

        if rec is None:
            raise SystemExit(f"unsupported VGSL layer: {tok!r}")
        rec["index"] = idx
        rec["name"] = rec["name"] or rec["name_hint"]
        if idx == len(tokens) - 2:
            rec["is_output"] = True
        layers.append(rec)
        idx += 1

    header = {
        "batch": batch, "height": height, "width": width, "channels": channels,
        "output_shape": shape,
    }
    return header, layers


# ---------------------------------------------------------------------------
# tensor mapping
# ---------------------------------------------------------------------------

def _get(tensors: dict[str, np.ndarray], key: str, prefix: str) -> np.ndarray:
    full = f"{prefix}.nn.{key}"
    if full not in tensors:
        raise SystemExit(f"missing tensor {full}")
    return tensors[full]


def extract_weights(
    tensors: dict[str, np.ndarray], layers: list[dict[str, Any]], prefix: str
) -> tuple[list[str], list[str], dict[str, np.ndarray]]:
    layer_specs: list[str] = []
    layer_names: list[str] = []
    out: dict[str, np.ndarray] = {}
    for layer in layers:
        i = layer["index"]
        name = layer["name"]
        p = f"blla.l{i}."
        if layer["kind"] == "conv":
            w = _get(tensors, f"{name}.co.weight", prefix)
            b = _get(tensors, f"{name}.co.bias", prefix)
            want = (layer["out_ch"], layer["in_ch"], layer["kh"], layer["kw"])
            if tuple(w.shape) != want:
                raise SystemExit(f"{name}: conv weight shape {tuple(w.shape)} != {want}")
            if tuple(b.shape) != (layer["out_ch"],):
                raise SystemExit(f"{name}: conv bias shape {tuple(b.shape)} != ({layer['out_ch']},)")
            layer_specs.append(
                f"conv:{i}:{layer['in_ch']}:{layer['out_ch']}:{layer['kh']}:{layer['kw']}:"
                f"{layer['sh']}:{layer['sw']}:{layer['act']}"
            )
            out[p + "w"] = w.astype(np.float32)
            out[p + "b"] = b.astype(np.float32)
        elif layer["kind"] == "gn":
            w = _get(tensors, f"{name}.layer.weight", prefix)
            b = _get(tensors, f"{name}.layer.bias", prefix)
            if tuple(w.shape) != (layer["in_ch"],) or tuple(b.shape) != (layer["in_ch"],):
                raise SystemExit(f"{name}: GroupNorm parameter shape mismatch")
            layer_specs.append(f"gn:{i}:{layer['groups']}:{layer['in_ch']}")
            out[p + "w"] = w.astype(np.float32)
            out[p + "b"] = b.astype(np.float32)
        elif layer["kind"] in ("bilstm_x", "bilstm_y"):
            in_c, hidden = layer["in_ch"], layer["hidden"]
            layer_specs.append(f"{layer['kind']}:{i}:{in_c}:{hidden}")

            def direction(suffix: str, tag: str) -> None:
                w_ih = _get(tensors, f"{name}.layer.weight_ih_l0{suffix}", prefix)
                w_hh = _get(tensors, f"{name}.layer.weight_hh_l0{suffix}", prefix)
                b_ih = _get(tensors, f"{name}.layer.bias_ih_l0{suffix}", prefix)
                b_hh = _get(tensors, f"{name}.layer.bias_hh_l0{suffix}", prefix)
                if tuple(w_ih.shape) != (4 * hidden, in_c):
                    raise SystemExit(f"{name}{suffix}: weight_ih shape {tuple(w_ih.shape)} != {(4 * hidden, in_c)}")
                if tuple(w_hh.shape) != (4 * hidden, hidden):
                    raise SystemExit(f"{name}{suffix}: weight_hh shape {tuple(w_hh.shape)} != {(4 * hidden, hidden)}")
                if tuple(b_ih.shape) != (4 * hidden,) or tuple(b_hh.shape) != (4 * hidden,):
                    raise SystemExit(f"{name}{suffix}: LSTM bias shape mismatch")
                out[f"{p}{tag}.w_ih"] = w_ih.astype(np.float32)
                out[f"{p}{tag}.w_hh"] = w_hh.astype(np.float32)
                # torch.nn.LSTM adds both input and recurrent biases to the gates.
                out[f"{p}{tag}.b"] = (b_ih + b_hh).astype(np.float32)

            direction("", "fwd")
            direction("_reverse", "bwd")
        else:
            raise SystemExit(f"unknown layer kind {layer['kind']}")
        layer_names.append(name)
    return layer_specs, layer_names, out


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Kraken 7 TorchVGSL .safetensors to CrispEmbed GGUF")
    ap.add_argument("--input", required=True, type=Path, help="Path to ktivseg_eXX.safetensors")
    ap.add_argument("--output", required=True, type=Path, help="Output GGUF file path")
    ap.add_argument("--model-name", default="kraken-genizah-blla-e10", help="GGUF general.name")
    ap.add_argument("--source-repo", default="isaacmg/kraken-genizah-segmenter",
                    help="GGUF general.source metadata")
    ap.add_argument("--source-revision", default="0f58d3f88bd0c5a17a493ebd1dde2ba3712952ae",
                    help="Upstream HF revision recorded in metadata")
    ap.add_argument("--fp32", action="store_true", help="Keep all weights in F32")
    ap.add_argument("--f16-body", action="store_true",
                    help="Standard F16 body: >=2-D tensors F16, 1-D + head F32 (measured to dip below the 0.999 row gate on real crops; experimental)")
    ap.add_argument("--f16-glob", action="append", default=None, metavar="GLOB",
                    help="Tensor-name glob(s) stored F16 in the qualified F16 policy (default: blla.l4.w; all others F32)")
    ap.add_argument("--keep-f32", action="append", default=[], metavar="GLOB",
                    help="Additional tensor-name glob(s) to keep F32 under --f16-body")
    args = ap.parse_args()

    metadata, tensors = read_safetensors(args.input)
    if "kraken_meta" not in metadata:
        raise SystemExit(f"{args.input}: missing kraken_meta safetensors metadata")
    kmeta = json.loads(metadata["kraken_meta"])
    if not isinstance(kmeta, dict) or len(kmeta) != 1:
        raise SystemExit(f"{args.input}: expected one model under a single UUID prefix, got {list(kmeta) if isinstance(kmeta, dict) else type(kmeta)}")
    prefix = next(iter(kmeta))
    info = kmeta[prefix]
    if info.get("_model") != "TorchVGSLModel":
        raise SystemExit(f"{args.input}: unsupported model type {info.get('_model')!r}")
    if "segmentation" not in (info.get("_tasks") or []):
        raise SystemExit(f"{args.input}: model is not a segmentation task: {info.get('_tasks')}")
    vgsl = info.get("vgsl", "")
    if not vgsl:
        raise SystemExit(f"{args.input}: kraken_meta has no VGSL spec")

    header, layers = parse_vgsl(vgsl)
    layer_specs, layer_names, weights = extract_weights(tensors, layers, prefix)

    if header["width"] != 0:
        raise SystemExit(f"{args.input}: expected dynamic-width VGSL input (height,N,0,C), got {vgsl!r}")
    if header["channels"] != 3:
        raise SystemExit(f"{args.input}: expected RGB (3-channel) input, got {header['channels']}")

    cm = info.get("class_mapping") or {
        "aux": {"_start_separator": 0, "_end_separator": 1},
        "baselines": {"default": 2},
        "regions": {"text": 3},
    }
    aux = cm.get("aux", {})
    baselines = cm.get("baselines", {})
    regions = cm.get("regions", {})
    start_sep_idx = int(aux.get("_start_separator", 0))
    end_sep_idx = int(aux.get("_end_separator", 1))
    baseline_idx = int(next(iter(baselines.values()), 2))
    region_idx = int(next(iter(regions.values()), 3))
    num_classes = int(header["output_shape"][1])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    last_idx = max(l["index"] for l in layers)
    # F16 policy (measured, see docs/kraken-genizah-blla.md): only the C_4
    # 3x3 conv (128->128) is stored F16 in the qualified F16 file; every other
    # weight stays F32. Standard body-wide F16 (--f16-body) passes on a narrow
    # crop but dips below the 0.999 per-row stage gate on wider real crops:
    # C_8 rows fall to cos 0.9980, Gn_13 rows to 0.9943/0.9986, and single
    # F16 tensors C_0/C_2/C_6/C_8/C_12 each fail at least one of four real
    # crops; only C_4 (blla.l4.w) passed all four.
    if args.f16_body:
        f16_names = {"*"}
    elif args.fp32:
        f16_names = set()
    else:
        f16_names = set(args.f16_glob if args.f16_glob is not None else ["blla.l4.w"])

    writer = gguf.GGUFWriter(str(args.output), arch="kraken_blla")
    writer.add_string("general.name", args.model_name)
    writer.add_string("general.license", "Apache-2.0")
    writer.add_string("general.source", args.source_repo)
    writer.add_string("general.source_revision", args.source_revision)
    writer.add_string("blla.vgsl", vgsl)
    writer.add_uint32("blla.input_height", int(header["height"]))
    writer.add_uint32("blla.input_width", int(header["width"]))
    writer.add_uint32("blla.input_channels", int(header["channels"]))
    writer.add_uint32("blla.num_classes", num_classes)
    writer.add_uint32("blla.start_sep_idx", start_sep_idx)
    writer.add_uint32("blla.end_sep_idx", end_sep_idx)
    writer.add_uint32("blla.baseline_idx", baseline_idx)
    writer.add_uint32("blla.region_idx", region_idx)
    writer.add_uint32("blla.topline", 1 if info.get("topline", False) else 0)
    writer.add_array("blla.layer_specs", layer_specs)
    writer.add_array("blla.layer_names", layer_names)

    count = 0
    for name in sorted(weights):
        if len(name) >= 64:
            raise SystemExit(f"GGUF tensor name exceeds 63 bytes: {name}")
        val = weights[name]
        if val.ndim == 4:
            val = val.reshape(val.shape[0], -1)
        # 1-D vectors (biases, GroupNorm gamma/beta) and the final output head
        # always stay F32. In the default qualified F16 policy only the globs
        # in --f16-glob (default blla.l4.w) are stored F16; --f16-body stores
        # every >=2-D tensor F16 except --keep-f32 matches.
        critical = (
            val.ndim < 2
            or name.startswith(f"blla.l{last_idx}.")
            or any(fnmatch.fnmatch(name, pat) for pat in args.keep_f32)
        )
        if args.f16_body:
            is_f16 = not critical and any(fnmatch.fnmatch(name, pat) for pat in f16_names)
        else:
            is_f16 = (not args.fp32) and any(fnmatch.fnmatch(name, pat) for pat in f16_names)
        raw = val.astype(np.float16) if is_f16 else val.astype(np.float32, copy=False)
        raw_dtype = gguf.GGMLQuantizationType.F16 if is_f16 else gguf.GGMLQuantizationType.F32
        writer.add_tensor(name, raw, raw_dtype=raw_dtype)
        count += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(
        f"wrote {args.output} ({count} tensors, {len(layer_specs)} layers, "
        f"H={header['height']}, W={header['width']}, C={header['channels']}, "
        f"classes={num_classes}, {args.output.stat().st_size / 1048576:.2f} MiB)"
    )


if __name__ == "__main__":
    main()
