#!/usr/bin/env python3
"""Quantization sweep for the HeOCR 48 px CRNN family (crispembed-quantize).

For each model: reference logits come from ONNX Runtime on the float-MatMul
rewritten published graph (exactly dequantized dynamic-int8 weights) with the
upstream Pillow preprocessing; reference text comes from the upstream heocr
0.4.31 CrnnReader.  Each recipe is quantized from the F16 GGUF with
crispembed-quantize; the native test-heocr-crnn binary runs the same lines and
writes its logits, which are compared frame-by-frame (argmax, cosine).

Usage:
  python3 tools/sweep_heocr_crnn_quant.py --gguf-dir DIR --workdir DIR \
      --manifest panels/rivok-manifest.json --fixture tests/data/heocr-crnn/line.png \
      --onnx-root /path/heocr-siblings --heocr-pkg /path/heocr-pkg \
      --quantize build/crispembed-quantize --test-bin build/test-heocr-crnn \
      --output tests/results/heocr-crnn/20270101/quant-sweep.json
"""

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MODELS = [
    # name, version, onnx path relative to --onnx-root, source repo, gguf prefix, convention-aware
    ("print", "1.1", "print/heocr-reader-print-v1.1.onnx", "HeOCR/heocr-reader-print", "heocr-print-v1.1", False),
    ("modern", "1.1", "modern/heocr-reader-modern-v1.1.onnx", "HeOCR/heocr-reader-modern", "heocr-modern-v1.1", False),
    ("literature", "1.0", "literature/heocr-reader-literature-v1.0.onnx", "HeOCR/heocr-reader-literature",
     "heocr-literature-v1.0", False),
    ("pointed", "2.0", "pointed/heocr-reader-pointed-v2.0.onnx", "HeOCR/heocr-reader-pointed",
     "heocr-pointed-v2.0", True),
    ("fullypointed", "1.0", "fullypointed/heocr-reader-fullypointed-v1.0.onnx", "HeOCR/heocr-reader-fullypointed",
     "heocr-fullypointed-v1.0", True),
    ("table", "1.2", "table/heocr-reader-table-v1.2.onnx", "HeOCR/heocr-reader-table", "heocr-table-v1.2", False),
]

RECIPES = [
    ("F16", None, []),
    ("q8_0", "q8_0", []),
    ("q6_k", "q6_k", []),
    ("q5_k", "q5_k", []),
    ("q4_k", "q4_k", []),
    ("q4_0", "q4_0", []),
    ("iq4_nl", "iq4_nl", []),
    ("q8_0+head_f32", "q8_0", ["head.weight=f32"]),
    ("q6_k+head_f32", "q6_k", ["head.weight=f32"]),
    ("q4_k+head_f32", "q4_k", ["head.weight=f32"]),
    ("q4_k+head_f32+qkv_q8+out_q8", "q4_k",
     ["head.weight=f32", "enc.blk.*.attn.qkv.weight=q8_0", "enc.blk.*.attn.out.weight=q8_0"]),
]


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def tensor_type_counts(path):
    import gguf
    r = gguf.GGUFReader(str(path))
    counts = {}
    key_types = {}
    for t in r.tensors:
        name = str(t.tensor_type.name)
        counts[name] = counts.get(name, 0) + 1
        if t.name in ("head.weight", "enc.blk.0.attn.qkv.weight", "enc.blk.0.ffn.down.weight", "cnn.0.weight",
                      "positional.pos.weight"):
            key_types[t.name] = name
    return counts, key_types


def ref_logits_for_image(dump_mod, sess, meta, img, palette_convention):
    from PIL import Image
    from heocr.ocr.crnn import input_width
    height = int(meta.get("heocr.crnn.height", "48"))
    resample = meta.get("heocr.crnn.resample", "bilinear")
    width_px = input_width(*img.size, height)
    resized = img.convert("L").resize((width_px, height), Image.Resampling[resample.upper()])
    pixels = (1.0 - np.asarray(resized, dtype=np.float32) / 255.0)[None, None, :, :]
    feeds = {"image": pixels}
    if palette_convention is not None:
        feeds["convention"] = np.asarray([palette_convention], dtype=np.int64)
    out = sess.run(None, feeds)[0][0]
    return out, width_px // 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf-dir", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--manifest", required=True, help="Rivok panel manifest JSON (first 6 rows used)")
    ap.add_argument("--fixture", help="optional extra fixture image (first in the stress set)")
    ap.add_argument("--image-root", help="directory used to resolve manifest file basenames")
    ap.add_argument("--onnx-root", required=True)
    ap.add_argument("--heocr-pkg", required=True)
    ap.add_argument("--quantize", required=True)
    ap.add_argument("--test-bin", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--lines", type=int, default=6)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.heocr_pkg).resolve()))
    work = Path(args.workdir)
    work.mkdir(parents=True, exist_ok=True)
    dump = load_module("dump_crnn", ROOT / "tools/dump_heocr_crnn_reference.py")

    manifest = json.loads(Path(args.manifest).read_text())
    images = []
    if args.fixture and os.path.exists(args.fixture):
        images.append(str(args.fixture))
    for row in manifest["rows"]:
        if len(images) >= args.lines:
            break
        f = row["file"]
        cand = None
        if os.path.exists(f):
            cand = f
        elif args.image_root:
            for c in (os.path.join(args.image_root, os.path.basename(f)),
                      os.path.join(args.image_root, f)):
                if os.path.exists(c):
                    cand = c
                    break
        if cand and cand not in images:
            images.append(cand)
    if len(images) < args.lines:
        raise SystemExit(f"only found {len(images)} stress images (wanted {args.lines}); pass --image-root")

    from PIL import Image
    import onnx
    import onnxruntime as ort
    from heocr.ocr.crnn import CrnnReader

    result = {
        "stress_set": {
            "lines": len(images),
            "images": images,
            "reference": "ONNX Runtime on the float-MatMul rewritten graph (dynamic-int8 weights exactly dequantized)",
            "decoded_reference": "upstream heocr 0.4.31 CrnnReader.read_many(gated=False)",
        },
        "models": {},
    }
    for name, version, onnx_rel, source, prefix, convention_aware in MODELS:
        onnx_path = Path(args.onnx_root) / onnx_rel
        model = onnx.load(str(onnx_path), load_external_data=False)
        md = {p.key: p.value for p in model.metadata_props}
        has_int8 = any(n.op_type == "MatMulInteger" for n in model.graph.node)
        run_model = dump.float_matmul_model(model) if has_int8 else model
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        sess = ort.InferenceSession(run_model.SerializeToString(), sess_options=options,
                                    providers=["CPUExecutionProvider"])
        has_convention = any(i.name == "convention" for i in model.graph.input)
        reader = CrnnReader(str(onnx_path), sha256_file(onnx_path))
        from heocr.ocr.convention import CONVENTIONS, CantillationRouter, infer_convention
        router = None
        if has_convention and "heocr.crnn.cantillation_router" in md:
            router = CantillationRouter(md["heocr.crnn.cantillation_router"])

        refs = []
        for img_path in images:
            img = Image.open(img_path)
            if img.mode == "RGBA":
                bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
                img = Image.alpha_composite(bg, img)
            resolved = None
            if has_convention:
                tag = router.classify(img, "") if router is not None else infer_convention("")
                resolved = CONVENTIONS.index(tag)
            logits, steps = ref_logits_for_image(dump, sess, md, img, resolved)
            reading = reader.read_many([img], gated=False, alternatives=False)[0]
            refs.append({
                "image": img_path, "logits": logits.astype(np.float32), "decoded": reading.text,
                "convention": resolved, "steps": steps,
            })

        model_dir = work / name
        model_dir.mkdir(parents=True, exist_ok=True)
        f16_path = Path(args.gguf_dir) / f"{prefix}-f16.gguf"
        if not f16_path.exists():
            raise SystemExit(f"missing F16 GGUF {f16_path}")
        entries = {}
        for recipe_name, qtype, overrides in RECIPES:
            if qtype is None:
                qpath = f16_path
            else:
                qpath = model_dir / f"{prefix}-{recipe_name.replace('+', '_').replace('*', 'star')}.gguf"
                if not qpath.exists():
                    cmd = [args.quantize, str(f16_path), str(qpath), qtype]
                    for ov in overrides:
                        cmd += ["--tensor-type", ov]
                    proc = subprocess.run(cmd, capture_output=True, text=True)
                    if proc.returncode != 0:
                        entries[recipe_name] = {"error": proc.stderr[-800:]}
                        continue
            counts, key_types = tensor_type_counts(qpath)
            logits_dir = model_dir / f"logits-{recipe_name.replace('+', '_')}"
            logits_dir.mkdir(parents=True, exist_ok=True)
            cmd = [args.test_bin, str(qpath)] + images + ["--fields", "--logits-dir", str(logits_dir)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            rows = [ln.split("\t") for ln in proc.stdout.strip().splitlines() if ln.count("\t") >= 5]
            lines_equal = 0
            argmax_mismatch = 0
            total_steps = 0
            cos_global = []
            cos_min = []
            decoded_mismatch = []
            if proc.returncode != 0 or len(rows) != len(refs):
                entries[recipe_name] = {
                    "error": f"native rc={proc.returncode} rows={len(rows)} stderr={proc.stderr[-400:]}",
                    "bytes": qpath.stat().st_size, "tensor_types": counts, "key_tensor_types": key_types,
                }
                continue
            for row, ref in zip(rows, refs):
                path_out, text, conf, accepted, conv, total_ms = row[0], row[1], row[2], row[3], row[4], row[5]
                if text == ref["decoded"]:
                    lines_equal += 1
                else:
                    decoded_mismatch.append({"image": ref["image"], "native": text, "ref": ref["decoded"]})
                base = os.path.basename(ref["image"])
                lp = logits_dir / f"{base}.logits.f32"
                meta_prefix = logits_dir / f"{base}.logits.f32.json"
                steps_native = json.loads(meta_prefix.read_text())["steps"] if meta_prefix.exists() else 0
                mine = np.fromfile(lp, dtype=np.float32).reshape(steps_native, -1) if steps_native else None
                r = ref["logits"]
                if mine is None or mine.shape != r.shape:
                    argmax_mismatch += int(r.shape[0])
                    total_steps += int(r.shape[0])
                    continue
                am = mine.argmax(axis=1)
                ar = r.argmax(axis=1)
                argmax_mismatch += int((am != ar).sum())
                total_steps += int(r.shape[0])
                a = mine.ravel().astype(np.float64)
                b = r.ravel().astype(np.float64)
                cg = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))) if np.linalg.norm(a) * np.linalg.norm(b) > 0 else 0.0
                cos_global.append(cg)
                row_cos = []
                for i in range(r.shape[0]):
                    ra = mine[i].astype(np.float64)
                    rb = r[i].astype(np.float64)
                    denom = np.linalg.norm(ra) * np.linalg.norm(rb)
                    row_cos.append(float(ra @ rb / denom) if denom > 0 else 0.0)
                cos_min.append(min(row_cos))
            entries[recipe_name] = {
                "bytes": qpath.stat().st_size,
                "sha256": sha256_file(qpath),
                "tensor_types": counts,
                "key_tensor_types": key_types,
                "lines_equal": lines_equal,
                "lines_total": len(refs),
                "argmax_mismatches": argmax_mismatch,
                "total_steps": total_steps,
                "logits_cos_global_min": min(cos_global) if cos_global else None,
                "logits_cos_global_mean": float(sum(cos_global) / len(cos_global)) if cos_global else None,
                "logits_cos_row_min": min(cos_min) if cos_min else None,
                "decoded_mismatches": decoded_mismatch,
            }
            print(f"{name} {recipe_name}: {lines_equal}/{len(refs)} lines, argmax {argmax_mismatch}/{total_steps}, "
                  f"cos_global_min {entries[recipe_name]['logits_cos_global_min']}", flush=True)
        result["models"][name] = entries
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    print("wrote", args.output)


if __name__ == "__main__":
    main()
