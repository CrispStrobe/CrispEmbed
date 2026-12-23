"""Private CPU precision audit. The worker has no publishing credentials."""
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

BARS = {"f16": .98, "q8_0": .97, "q4_k": .94}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cosine(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    require(a.shape == b.shape and a.size > 0, "tensor size mismatch")
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    require(np.isfinite(denom) and denom > 0, "non-finite or zero norm")
    return float(np.dot(a, b) / denom)


def score(folder, baseline, ids):
    """Read one position at a time. Never reduce over a partial sequence."""
    gold = np.load(baseline.with_suffix(".npy"), mmap_mode="r")
    require(gold.ndim == 2 and len(gold) == len(ids) > 0, "reference length")
    require(ids[-1] in (151643, 151645), "reference has no EOS")
    require(len(list(folder.glob("c0_decode*_logits.f32"))) == len(ids) - 1, "decode count")
    rows = []
    for i, ref in enumerate(gold):
        name = f"decode{i}_logits" if i else "prefill_logits_last"
        got = np.fromfile(folder / f"c0_{name}.f32", dtype="<f4")
        sim = cosine(ref, got)
        rows.append((sim, float(np.max(np.abs(ref - got))), int(got.argmax()), int(ref.argmax())))
    ref = np.load(baseline.with_suffix(".merger.npy")).reshape(-1)
    got = np.fromfile(folder / "c0_vis_merger_output.f32", dtype="<f4")
    worst = min(range(len(rows)), key=lambda i: rows[i][0])
    return dict(positions=len(rows), minimum=rows[worst][0], worst_index=worst,
                max_abs=max(x[1] for x in rows), merger_cosine=cosine(ref, got),
                merger_max_abs=float(np.max(np.abs(ref - got))),
                changed=[i for i, x in enumerate(rows) if x[2] != x[3]],
                reference_choice_changes=[i for i, x in enumerate(rows) if x[3] != ids[i]],
                cosines=[x[0] for x in rows])


def expected_shapes(source):
    """Translate the pinned FireRed safetensors header into GGML dimension order."""
    keys = {"model.language_model.embed_tokens.weight": "l.embed_tokens.weight",
            "model.language_model.norm.weight": "l.output_norm.weight",
            "model.visual.pos_embed.weight": "v.pos_embed.weight"}
    for suffix in ("weight", "bias"):
        keys[f"model.visual.patch_embed.proj.{suffix}"] = f"v.patch_embed.{suffix}"
        for i in range(24):
            for src, dst in (("norm1", "norm1"), ("norm2", "norm2"), ("attn.proj", "attn_proj"),
                             ("attn.qkv", "attn_qkv"), ("mlp.linear_fc1", "ffn_fc1"), ("mlp.linear_fc2", "ffn_fc2")):
                keys[f"model.visual.blocks.{i}.{src}.{suffix}"] = f"v.blk.{i}.{dst}.{suffix}"
        for i in range(4):
            src = "merger" if not i else f"deepstack_merger_list.{i-1}"
            dst = "merger" if not i else f"deepstack.{i-1}"
            for layer in ("norm", "fc1", "fc2"):
                name = layer if layer == "norm" else "linear_" + layer
                keys[f"model.visual.{src}.{name}.{suffix}"] = f"v.{dst}.{layer}.{suffix}"
    decoder = {"input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm",
               "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm",
               "self_attn.o_proj": "attn_o"}
    decoder.update({f"self_attn.{k}_proj": f"attn_{k}" for k in ("q", "k", "v")})
    decoder.update({f"mlp.{k}_proj": f"ffn_{k}" for k in ("gate", "up", "down")})
    for i in range(28):
        for src, dst in decoder.items():
            keys[f"model.language_model.layers.{i}.{src}.weight"] = f"l.blk.{i}.{dst}.weight"
    require(set(source) == set(keys), "unexpected source tensor set")
    shapes = {target: source[name]["shape"][::-1] for name, target in keys.items()}
    require(len(shapes) == 625, "unexpected FireRed tensor count")
    patch = shapes["v.patch_embed.weight"]
    shapes["v.patch_embed.weight"] = [int(np.prod(patch[:-1])), patch[-1]]
    return shapes


def shape_digest(shapes):
    return hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_layout(entries):
    # Derived by applying expected_shapes to the upstream model.safetensors header
    # at FireRedTeam/FireRed-OCR revision 7bf5e9d91d3bb6bf91a3b6bc66d163096b696e50.
    shapes = {key: value[1] for key, value in entries.items()}
    require(shape_digest(shapes) == "bbb59881ef09ae6c6bcfde707b23100b5120df9cffe8fd3da280a124ca4b305e",
            "GGUF keys or dimensions differ from pinned source")
    for key, (kind, _) in entries.items():
        if "norm" in key or key.endswith(".bias"):
            require(kind == "F32", f"unprotected norm or bias: {key}")


def inventory(path):
    import gguf
    reader = gguf.GGUFReader(path)
    entries = {t.name: [t.tensor_type.name, list(map(int, t.shape))] for t in reader.tensors}
    require(len(entries) == len(reader.tensors), "duplicate tensor")
    require(reader.fields["general.name"].contents() == "FireRed-OCR", "model identity")
    verify_layout(entries)
    return entries


def stage_chunks(model, out):
    """Avoid large-file placeholders when retrieving private Kaggle outputs."""
    parts = []
    with model.open("rb") as src:
        while data := src.read(256 * 1024**2):
            dest = out / f"{model.name}.part{len(parts):03d}"
            dest.write_bytes(data)
            parts.append([dest.name, len(data), hashlib.sha256(data).hexdigest()])
    return parts


def verify_report(report, old):
    """Check all retained scores before retrieving any multi-GB private outputs."""
    require(report.get("finished") and report.get("build_mode") == "portable", "partial or native build")
    require(report["source"] == old["source"] and report["source_files"] == old["source_sha256"],
            "source mismatch")
    cases = old["upstream"]["cases"]
    require(len(cases) == 5 and set(report["precision"]) == set(BARS), "incomplete panel")
    eligible = []
    for kind, bar in BARS.items():
        row = report["precision"][kind]
        require(set(row["cases"]) == set(cases) and row["bar"] == bar, "missing case or wrong threshold")
        minimum = float("inf")
        exact = report["models"][kind] == old["models"][kind]
        for case, ref in cases.items():
            r = row["cases"][case]
            require(report["steps"][f"precision-{kind}-{case}"]["rc"] == 0, "CLI failure")
            values = np.asarray(r["cosines"], dtype=float)
            require(values.shape == (len(ref["ids"]),) and len(values) == r["positions"],
                    "partial logit trace")
            require(np.isfinite(values).all() and np.max(np.abs(values)) <= 1.000001,
                    "invalid cosine")
            require(np.isfinite(r["merger_cosine"]) and r["minimum"] == min(values)
                    and r["worst_index"] == int(np.argmin(values)), "invalid minimum or merger")
            minimum = min(minimum, r["minimum"])
            control = old["cli"][f"{kind}-{case}"]
            exact = exact and r["reference_ids_exact"] and control["ids_exact"]
            require(control["correct"] and control["eos"] and not control["id_dump"], "bad CLI control")
        require(minimum == row["minimum"] and row["passes_cosine"] == (minimum > bar),
                "inconsistent decision")
        require(row["same_decoded_controls"] == exact, "stale decoded control")
        if minimum > bar and exact:
            parts = row["private_parts"]
            require(sum(p[1] for p in parts) == old["models"][kind]["bytes"], "incomplete parts")
            for index, (name, size, digest) in enumerate(parts):
                require(name == f"firered-{kind}.gguf.part{index:03d}" and size > 0
                        and len(bytes.fromhex(digest)) == 32, "invalid staged part")
            eligible.append(kind)
        else:
            require("private_parts" not in row, "unexpected private candidate")
    return eligible


def audit(h, files, report, save, need):
    runs = json.loads((h.OUT / "upstream.json").read_text())
    old = json.loads(Path(h.LANE, "hosted-ngram.json").read_text())
    require(old["source"] == report["source"], "checkpoint mismatch")
    check = report["precision"] = {}
    shapes = None
    for kind, path in files.items():
        inv = inventory(path)
        layout = {key: value[1] for key, value in inv.items()}
        if shapes is None:
            shapes = layout
        require(layout == shapes, "quantized tensor inventory drift")
        (h.OUT / f"{kind}-inventory.json").write_text(json.dumps(inv, sort_keys=True))
        check[kind] = dict(cases={}, bar=BARS[kind], tensors=len(inv),
                           same_weights=old["models"][kind] == report["models"][kind])
        save()
    for case, (image, _) in h.CASES.items():
        gold = runs["cases"][case]
        ids = gold["ids"]
        require(gold["native_prompt"] and gold["eos"], "source profile")
        base = h.ROOT / case
        forced = base.with_suffix(".ids")
        forced.write_text(" ".join(map(str, ids)))
        for kind, path in files.items():
            with tempfile.TemporaryDirectory(dir=h.ROOT) as temp:
                need(f"precision-{kind}-{case}", ["env",
                     f"CRISPEMBED_QWEN2VL_FORCE_IDS={forced}",
                     f"CRISPEMBED_QWEN2VL_STAGE_DUMP={temp}",
                     f"CRISPEMBED_QWEN2VL_STAGE_DUMP_STEPS={len(ids)}",
                     "build/crispembed", "-m", path, "--ocr", image, "--ocr-max-tokens", len(ids),
                     "--ocr-prompt", runs["prompt"], "-t", 4], 900)
                result = score(Path(temp), base, ids)
            result["reference_ids_exact"] = ids == old["upstream"]["cases"][case]["ids"]
            check[kind]["cases"][case] = result
            save()
    for kind, row in check.items():
        row["minimum"] = min(x["minimum"] for x in row["cases"].values())
        row["passes_cosine"] = row["minimum"] > row["bar"]
        row["same_decoded_controls"] = row["same_weights"] and all(
            x["reference_ids_exact"] and old["cli"][f"{kind}-{c}"]["ids_exact"]
            for c, x in row["cases"].items())
        if row["passes_cosine"] and row["same_decoded_controls"]:
            row["private_parts"] = stage_chunks(files[kind], h.OUT)
        save()
    report["finished"] = True
    save()
