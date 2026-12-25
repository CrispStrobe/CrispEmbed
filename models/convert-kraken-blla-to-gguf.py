#!/usr/bin/env python3
"""Convert a Kraken BLLA baseline/region segmentation model (.mlmodel) to CrispEmbed GGUF.

Reads Kraken's CoreML protobuf specification (e.g. small-models-for-glam/kraken-blla-base
blla.mlmodel, Apache-2.0) directly using only Python stdlib + numpy + gguf (no coremltools
or PyTorch required).

Usage:
  python models/convert-kraken-blla-to-gguf.py \
    --input blla.mlmodel \
    --output kraken-blla-base-f16.gguf
"""

from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path
from typing import Any

import gguf
import numpy as np


# ---------------------------------------------------------------------------
# Minimal wire-level protobuf decoder (CoreML NeuralNetwork spec)
# ---------------------------------------------------------------------------

def _read_varint(buf: bytes, idx: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[idx]
        idx += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, idx
        shift += 7


def _parse_msg(buf: bytes, start: int = 0, end: int | None = None) -> list[tuple[int, int, Any]]:
    if end is None:
        end = len(buf)
    idx = start
    fields: list[tuple[int, int, Any]] = []
    while idx < end:
        tag, idx = _read_varint(buf, idx)
        fnum = tag >> 3
        wtype = tag & 7
        if wtype == 0:
            v, idx = _read_varint(buf, idx)
            fields.append((fnum, wtype, v))
        elif wtype == 1:
            fields.append((fnum, wtype, buf[idx:idx + 8]))
            idx += 8
        elif wtype == 2:
            ln, idx = _read_varint(buf, idx)
            fields.append((fnum, wtype, buf[idx:idx + ln]))
            idx += ln
        elif wtype == 5:
            fields.append((fnum, wtype, buf[idx:idx + 4]))
            idx += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wtype} at offset {idx}")
    return fields


def _decode_weight_params(raw: bytes) -> np.ndarray:
    """Decode CoreML WeightParams.floatValue (field 1, packed or repeated float32)."""
    chunks: list[np.ndarray] = []
    for fnum, wtype, val in _parse_msg(raw):
        if fnum == 1 and wtype == 2:
            chunks.append(np.frombuffer(val, dtype="<f4").copy())
        elif fnum == 1 and wtype == 5:
            chunks.append(np.array([struct.unpack("<f", val)[0]], dtype=np.float32))
        elif fnum == 2 and wtype == 2:
            # float16Value stored as raw bytes
            chunks.append(np.frombuffer(val, dtype="<f2").astype(np.float32))
    if not chunks:
        return np.zeros((0,), dtype=np.float32)
    return chunks[0] if len(chunks) == 1 else np.concatenate(chunks)


def _decode_packed_uints(raw: bytes) -> list[int]:
    out: list[int] = []
    i = 0
    while i < len(raw):
        v, i = _read_varint(raw, i)
        out.append(v)
    return out


def _parse_vgsl_input(vgsl: str) -> tuple[int, int, int, int]:
    m = re.match(r"\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)", vgsl)
    if not m:
        raise ValueError(f"cannot parse VGSL input header from: {vgsl!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))


def _decode_custom_int_params(custom_fields: list[tuple[int, int, Any]]) -> dict[str, int]:
    """Decode CustomLayerParams.parameters map<string, CustomLayerParamValue> (field 30)."""
    out: dict[str, int] = {}
    for fnum, wtype, val in custom_fields:
        if fnum != 30 or wtype != 2:
            continue
        key = None
        param_bytes = None
        for ef, ewt, ev in _parse_msg(val):
            if ef == 1 and ewt == 2:
                key = ev.decode("utf-8")
            elif ef == 2 and ewt == 2:
                param_bytes = ev
        if key is not None and param_bytes is not None:
            for pf, pwt, pv in _parse_msg(param_bytes):
                # CustomLayerParamValue.intValue is field 30 (int32 varint)
                if pf == 30 and pwt == 0:
                    out[key] = int(pv)
    return out


def _decode_activation(act_bytes: bytes) -> str:
    """Decode CoreML ActivationParams oneof field number to activation name."""
    for fnum, _, _ in _parse_msg(act_bytes):
        if fnum == 5:
            return "linear"
        if fnum == 10:
            return "relu"
        if fnum == 15:
            return "leaky_relu"
        if fnum == 30:
            return "tanh"
        if fnum == 40:
            return "sigmoid"
    return "linear"


def _decode_lstm_direction(wp_bytes: bytes, hidden_size: int, input_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode one direction of CoreML LSTMWeightParams into PyTorch (i, f, g, o) tensors."""
    parts: dict[int, np.ndarray] = {}
    for fnum, wtype, val in _parse_msg(wp_bytes):
        if wtype == 2 and fnum in (1, 2, 3, 4, 20, 21, 22, 23, 40, 41, 42, 43):
            parts[fnum] = _decode_weight_params(val)
    # CoreML LSTMWeightParams fields 1..4 = (i, f, g, o) weight_ih;
    # 20..23 = (i, f, g, o) weight_hh; 40..43 = (i, f, g, o) bias.
    w_ih = np.concatenate([parts[f].reshape(hidden_size, input_size) for f in (1, 2, 3, 4)], axis=0)
    w_hh = np.concatenate([parts[f].reshape(hidden_size, hidden_size) for f in (20, 21, 22, 23)], axis=0)
    if all(f in parts for f in (40, 41, 42, 43)):
        bias = np.concatenate([parts[f].reshape(hidden_size) for f in (40, 41, 42, 43)], axis=0)
    else:
        bias = np.zeros((4 * hidden_size,), dtype=np.float32)
    return w_ih.astype(np.float32), w_hh.astype(np.float32), bias.astype(np.float32)


def parse_mlmodel(mlmodel_path: Path) -> tuple[dict[str, Any], list[str], dict[str, np.ndarray]]:
    raw = mlmodel_path.read_bytes()
    top = _parse_msg(raw)

    user_meta: dict[str, str] = {}
    nn_bytes: bytes | None = None
    for fnum, wtype, val in top:
        if fnum == 2 and wtype == 2:
            for df, dwt, dv in _parse_msg(val):
                if df == 100 and dwt == 2:
                    for mf, mwt, mv in _parse_msg(dv):
                        if mf == 100 and mwt == 2:
                            ent = {k: v.decode("utf-8", "replace") for k, _, v in _parse_msg(mv)}
                            if 1 in ent and 2 in ent:
                                user_meta[ent[1]] = ent[2]
        elif fnum == 500 and wtype == 2:
            nn_bytes = val

    if nn_bytes is None:
        raise SystemExit(f"{mlmodel_path}: missing CoreML neuralNetwork payload (field 500)")

    kmeta = json.loads(user_meta.get("kraken_meta", "{}"))
    vgsl = user_meta.get("vgsl") or kmeta.get("vgsl", "")
    if not vgsl:
        raise SystemExit(f"{mlmodel_path}: missing VGSL metadata")

    # Decode every CoreML NeuralNetworkLayer into a sequential list
    raw_layers = [val for fnum, wtype, val in _parse_msg(nn_bytes) if fnum == 1 and wtype == 2]
    layer_records: list[dict[str, Any]] = []
    for lb in raw_layers:
        lf = _parse_msg(lb)
        name = next((v.decode("utf-8") for fn, wt, v in lf if fn == 1 and wt == 2), "")
        rec: dict[str, Any] = {"name": name, "kind": None, "payload": None}
        for fn, wt, v in lf:
            if fn >= 100 and wt == 2:
                rec["kind"] = fn
                rec["payload"] = v
                break
        layer_records.append(rec)

    layer_specs: list[str] = []
    tensors: dict[str, np.ndarray] = {}
    out_idx = 0
    i = 0
    while i < len(layer_records):
        rec = layer_records[i]
        kind = rec["kind"]

        if kind == 100:  # ConvolutionLayerParams
            cf = _parse_msg(rec["payload"])
            oc = next(v for fn, wt, v in cf if fn == 1 and wt == 0)
            ic = next(v for fn, wt, v in cf if fn == 2 and wt == 0)
            ksize = [3, 3]
            stride = [1, 1]
            w_arr = None
            b_arr = None
            for fn, wt, v in cf:
                if fn == 20 and wt == 2:
                    ksize = _decode_packed_uints(v)
                elif fn == 30 and wt == 2:
                    stride = _decode_packed_uints(v)
                elif fn == 90 and wt == 2:
                    w_arr = _decode_weight_params(v)
                elif fn == 91 and wt == 2:
                    b_arr = _decode_weight_params(v)
            if w_arr is None:
                raise SystemExit(f"conv layer {rec['name']} missing weights")
            kh, kw = ksize[0], ksize[1]
            sh, sw = stride[0], stride[1]
            w_arr = w_arr.reshape(oc, ic, kh, kw)
            if b_arr is None or b_arr.size == 0:
                b_arr = np.zeros((oc,), dtype=np.float32)

            # Check whether the immediately following layer is its Activation (field 130)
            act = "linear"
            if i + 1 < len(layer_records) and layer_records[i + 1]["kind"] == 130:
                act = _decode_activation(layer_records[i + 1]["payload"])
                i += 1
            # Kraken's final ActConv2D(nl='s') keeps logits pre-upsample and applies sigmoid after upsample.
            if rec["name"].startswith("l_") and act == "sigmoid":
                act = "linear"

            layer_specs.append(f"conv:{out_idx}:{ic}:{oc}:{kh}:{kw}:{sh}:{sw}:{act}")
            tensors[f"blla.l{out_idx}.w"] = w_arr
            tensors[f"blla.l{out_idx}.b"] = b_arr
            out_idx += 1

        elif kind == 500:  # CustomLayerParams (GroupNorm)
            cf = _parse_msg(rec["payload"])
            cls_name = next((v.decode("utf-8") for fn, wt, v in cf if fn == 10 and wt == 2), "")
            if cls_name != "groupnorm":
                raise SystemExit(f"unsupported CoreML custom layer {cls_name!r} in {rec['name']}")
            params = _decode_custom_int_params(cf)
            weights = [_decode_weight_params(v) for fn, wt, v in cf if fn == 20 and wt == 2]
            if len(weights) != 2:
                raise SystemExit(f"GroupNorm {rec['name']} expected 2 weight tensors, got {len(weights)}")
            num_groups = int(params.get("num_groups", 32))
            in_ch = int(params.get("in_channels", weights[0].size))
            layer_specs.append(f"gn:{out_idx}:{num_groups}:{in_ch}")
            tensors[f"blla.l{out_idx}.w"] = weights[0].reshape(in_ch)
            tensors[f"blla.l{out_idx}.b"] = weights[1].reshape(in_ch)
            out_idx += 1

        elif kind == 310:  # PermuteLayerParams before vertical BiLSTM (Lby)
            if i + 1 >= len(layer_records) or layer_records[i + 1]["kind"] != 430:
                raise SystemExit(f"unexpected permute layer {rec['name']} not followed by BiDirectionalLSTM")
            i += 1
            rec = layer_records[i]
            lf = _parse_msg(rec["payload"])
            in_sz = next(v for fn, wt, v in lf if fn == 1 and wt == 0)
            hid_sz = next(v for fn, wt, v in lf if fn == 2 and wt == 0)
            wps = [v for fn, wt, v in lf if fn == 20 and wt == 2]
            if len(wps) != 2:
                raise SystemExit(f"BiLSTM {rec['name']} expected 2 weightParams, got {len(wps)}")
            fw_ih, fw_hh, fb = _decode_lstm_direction(wps[0], hid_sz, in_sz)
            bw_ih, bw_hh, bb = _decode_lstm_direction(wps[1], hid_sz, in_sz)
            layer_specs.append(f"bilstm_y:{out_idx}:{in_sz}:{hid_sz}")
            tensors[f"blla.l{out_idx}.fwd.w_ih"] = fw_ih
            tensors[f"blla.l{out_idx}.fwd.w_hh"] = fw_hh
            tensors[f"blla.l{out_idx}.fwd.b"] = fb
            tensors[f"blla.l{out_idx}.bwd.w_ih"] = bw_ih
            tensors[f"blla.l{out_idx}.bwd.w_hh"] = bw_hh
            tensors[f"blla.l{out_idx}.bwd.b"] = bb
            out_idx += 1

        elif kind == 430:  # Horizontal BiLSTM (Lbx)
            lf = _parse_msg(rec["payload"])
            in_sz = next(v for fn, wt, v in lf if fn == 1 and wt == 0)
            hid_sz = next(v for fn, wt, v in lf if fn == 2 and wt == 0)
            wps = [v for fn, wt, v in lf if fn == 20 and wt == 2]
            if len(wps) != 2:
                raise SystemExit(f"BiLSTM {rec['name']} expected 2 weightParams, got {len(wps)}")
            fw_ih, fw_hh, fb = _decode_lstm_direction(wps[0], hid_sz, in_sz)
            bw_ih, bw_hh, bb = _decode_lstm_direction(wps[1], hid_sz, in_sz)
            layer_specs.append(f"bilstm_x:{out_idx}:{in_sz}:{hid_sz}")
            tensors[f"blla.l{out_idx}.fwd.w_ih"] = fw_ih
            tensors[f"blla.l{out_idx}.fwd.w_hh"] = fw_hh
            tensors[f"blla.l{out_idx}.fwd.b"] = fb
            tensors[f"blla.l{out_idx}.bwd.w_ih"] = bw_ih
            tensors[f"blla.l{out_idx}.bwd.w_hh"] = bw_hh
            tensors[f"blla.l{out_idx}.bwd.b"] = bb
            out_idx += 1

        else:
            raise SystemExit(f"unsupported CoreML layer {rec['name']!r} (field {kind})")
        i += 1

    _, height, width, channels = _parse_vgsl_input(vgsl)
    meta_out = {
        "vgsl": vgsl,
        "input_height": height,
        "input_width": width,
        "input_channels": channels,
        "class_mapping": kmeta.get("class_mapping") or {
            "aux": {"_start_separator": 0, "_end_separator": 1},
            "baselines": {"default": 2},
            "regions": {"text": 3},
        },
        "topline": bool(kmeta.get("topline", False)),
    }
    return meta_out, layer_specs, tensors


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Kraken BLLA .mlmodel to CrispEmbed GGUF")
    ap.add_argument("--input", required=True, type=Path, help="Path to Kraken blla.mlmodel")
    ap.add_argument("--output", required=True, type=Path, help="Output GGUF file path")
    ap.add_argument("--model-name", default="kraken-blla-base", help="GGUF general.name")
    ap.add_argument("--source-repo", default="small-models-for-glam/kraken-blla-base",
                    help="GGUF general.source metadata")
    ap.add_argument("--fp32", action="store_true", help="Keep all weights in F32 (default: F16 for 2D/4D body)")
    args = ap.parse_args()

    meta, layer_specs, tensors = parse_mlmodel(args.input)
    cls_map = meta["class_mapping"]
    aux = cls_map.get("aux", {})
    baselines = cls_map.get("baselines", {})
    regions = cls_map.get("regions", {})

    start_sep_idx = int(aux.get("_start_separator", 0))
    end_sep_idx = int(aux.get("_end_separator", 1))
    baseline_idx = int(next(iter(baselines.values()), 2))
    region_idx = int(next(iter(regions.values()), 3))

    last_spec = layer_specs[-1].split(":")
    num_classes = int(last_spec[3]) if last_spec[0] == "conv" else 4
    last_idx = len(layer_specs) - 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(args.output), arch="kraken_blla")
    writer.add_string("general.name", args.model_name)
    writer.add_string("general.license", "Apache-2.0")
    writer.add_string("general.source", args.source_repo)
    writer.add_string("blla.vgsl", meta["vgsl"])
    writer.add_uint32("blla.input_height", int(meta["input_height"]))
    writer.add_uint32("blla.input_width", int(meta["input_width"]))
    writer.add_uint32("blla.input_channels", int(meta["input_channels"]))
    writer.add_uint32("blla.num_classes", num_classes)
    writer.add_uint32("blla.start_sep_idx", start_sep_idx)
    writer.add_uint32("blla.end_sep_idx", end_sep_idx)
    writer.add_uint32("blla.baseline_idx", baseline_idx)
    writer.add_uint32("blla.region_idx", region_idx)
    writer.add_uint32("blla.topline", 1 if meta["topline"] else 0)
    writer.add_array("blla.layer_specs", layer_specs)

    dtype = gguf.GGMLQuantizationType.F32 if args.fp32 else gguf.GGMLQuantizationType.F16
    count = 0
    for name in sorted(tensors):
        if len(name) >= 64:
            raise SystemExit(f"GGUF tensor name exceeds 63 bytes: {name}")
        val = tensors[name]
        if val.ndim == 4:
            val = val.reshape(val.shape[0], -1)
        # Keep 1D vectors (biases, GroupNorm gamma/beta) and final output head in F32.
        critical = val.ndim < 2 or name.startswith(f"blla.l{last_idx}.")
        raw = val.astype(np.float32, copy=False) if (args.fp32 or critical) else val.astype(np.float16)
        raw_dtype = gguf.GGMLQuantizationType.F32 if (args.fp32 or critical) else dtype
        writer.add_tensor(name, raw, raw_dtype=raw_dtype)
        count += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {args.output} ({count} tensors, {len(layer_specs)} layers, "
          f"H={meta['input_height']}, classes={num_classes}, "
          f"{args.output.stat().st_size / 1048576:.2f} MiB)")


if __name__ == "__main__":
    main()
