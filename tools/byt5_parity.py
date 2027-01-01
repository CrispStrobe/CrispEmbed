#!/usr/bin/env python3
"""Dump Transformers references, then compare the standalone CrispEmbed ByT5 probe."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

try:
    import resource
except ImportError:
    resource = None


CASES = (
    "videt homo aīam ſuã cupidam",
    "metalloꝝ & plantarū",
    "aſtrorum nume¬rum↵ſicut ignoramus",
)


def write_reference(model_dir, output, cases, max_new_tokens, synthetic, device):
    import gguf
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer, ByT5Tokenizer, T5Config, T5ForConditionalGeneration

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    if synthetic:
        torch.manual_seed(6142027)
        config = T5Config(
            tokenizer_class="ByT5Tokenizer", vocab_size=384, num_layers=2,
            num_decoder_layers=2, d_model=48, d_ff=71, d_kv=8, num_heads=2,
            feed_forward_proj="gated-gelu", dropout_rate=0.0, pad_token_id=0,
            decoder_start_token_id=0, eos_token_id=1, scale_decoder_outputs=False,
            tie_word_embeddings=False,
        )
        # T5Config infers input-weight tying during initialization. The Salamanca
        # checkpoint stores distinct tensors, so set the options on the instance.
        config.tie_word_embeddings = False
        config.scale_decoder_outputs = False
        model = T5ForConditionalGeneration(config)
        model.save_pretrained(model_dir)
        tokenizer = ByT5Tokenizer(extra_ids=125)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        config = T5Config.from_pretrained(model_dir, local_files_only=True)
        config.tie_word_embeddings = False
        config.scale_decoder_outputs = False
        model = T5ForConditionalGeneration.from_pretrained(
            model_dir, local_files_only=True, attn_implementation="eager",
            config=config, dtype=torch.float32,
        )
    model.to(device).eval()
    output.mkdir()
    provenance = {
        "synthetic": synthetic, "max_new_tokens": max_new_tokens, "cases": len(cases),
        "transformers": importlib.metadata.version("transformers"),
        "torch": torch.__version__, "device": device, "weights": {},
    }
    with safe_open(str(model_dir / "model.safetensors"), framework="numpy") as source:
        for key in ("shared.weight", "encoder.embed_tokens.weight", "decoder.embed_tokens.weight", "lm_head.weight"):
            tensor = model.get_parameter(key).detach().cpu().contiguous().numpy()
            digest = hashlib.sha256(tensor.tobytes()).hexdigest()
            if hashlib.sha256(source.get_tensor(key).tobytes()).hexdigest() != digest:
                raise ValueError(f"Transformers did not preserve the source bytes for {key}")
            provenance["weights"][key] = digest

    with torch.inference_mode():
        for i, text in enumerate(cases):
            folder = output / f"case-{i:03d}"
            folder.mkdir()
            raw = text.encode("utf-8")
            inputs = tokenizer(text, return_tensors="pt").to(device)
            if len(raw) >= 512 or inputs.input_ids[0].tolist() != [byte + 3 for byte in raw] + [1]:
                raise ValueError(f"Case {i} is outside the literal ByT5 UTF-8 input contract")
            (folder / "input.txt").write_bytes(raw)
            inputs.input_ids.cpu().numpy().astype("<i4").tofile(folder / "inputs.i32")
            encoder_output = model.encoder(**inputs)
            encoder = encoder_output.last_hidden_state[0].detach().cpu().numpy().astype("<f4")
            encoder.tofile(folder / "encoder.f32")
            generated = model.generate(
                **inputs, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens, use_cache=True,
            )[0]
            generated.cpu().numpy().astype("<i4").tofile(folder / "generated.i32")
            text = tokenizer.decode(generated, skip_special_tokens=True)
            (folder / "output.txt").write_bytes(text.encode("utf-8"))
            history = generated[:-1]
            history.cpu().numpy().astype("<i4").tofile(folder / "teacher_ids.i32")
            logits = model(
                encoder_outputs=encoder_output, attention_mask=inputs.attention_mask,
                decoder_input_ids=history.unsqueeze(0), use_cache=False,
            ).logits[0].detach().cpu().numpy().astype("<f4")
            logits[0].tofile(folder / "step0.f32")
            logits.tofile(folder / "teacher.f32")
            writer = gguf.GGUFWriter(folder / "taps.gguf", "byt5-reference")
            writer.add_tensor("encoder", encoder)
            writer.add_tensor("step0", logits[:1])
            writer.add_tensor("teacher", logits)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
    (output / "source.json").write_text(json.dumps(provenance, indent=2) + "\n")


def compare(reference, native_bin, native_gguf, out, atol, final_cos_min, gpu):
    source = json.loads((reference / "source.json").read_bytes())
    directory = out.parent / (out.stem + "-native")
    directory.mkdir()
    outcomes = []
    env = os.environ | {"CRISPEMBED_PIX2STRUCT_ENC_GPU": "1" if gpu else "0"}
    for expected in sorted(reference.glob("case-*")):
        actual = directory / expected.name
        run = subprocess.run(
            [native_bin, native_gguf, expected / "input.txt", actual, str(source["max_new_tokens"]), expected],
            env=env, text=True, capture_output=True,
        )
        if run.returncode != 0:
            raise RuntimeError(f"{expected.name}: native probe failed ({run.returncode})\n{run.stderr}")
        proof = [json.loads(line) for line in run.stdout.splitlines() if line.startswith("{")]
        stages = [row for row in proof if "stage" in row]
        timing = [row for row in proof if "backend" in row]
        if [stage["stage"] for stage in stages] != ["encoder", "step0", "teacher"] or not all(
            t["found"] and t["native_finite"] and t["elements"] > 0 for t in stages
        ) or len(timing) != 1:
            raise ValueError(f"{expected.name}: incomplete crispembed-diff stages")
        if gpu and timing[0]["backend"].lower().startswith("cpu"):
            raise RuntimeError(f"{expected.name}: requested GPU but the native probe ran on CPU")
        for stage in stages:
            stage["strict_absolute_pass"] = stage["max_abs_error"] <= atol
        row = {
            "case": expected.name, "input": (expected / "input.txt").read_bytes().decode("utf-8"),
            "input_ids_exact": (actual / "inputs.i32").read_bytes() == (expected / "inputs.i32").read_bytes(),
            "reference_text": (expected / "output.txt").read_bytes().decode("utf-8"),
            "native_text": (actual / "output.txt").read_bytes().decode("utf-8", errors="ignore"),
            "runtime": timing[0],
            "stages": stages, "final_cosine_pass": stages[-1]["cos_min"] > final_cos_min,
            "first_strict_absolute_failure": next((t["stage"] for t in stages if not t["strict_absolute_pass"]), None),
        }
        source_ids = np.fromfile(expected / "generated.i32", dtype="<i4").tolist()
        native_ids = np.fromfile(actual / "generated.i32", dtype="<i4").tolist()
        row.update(generated_ids_exact=source_ids == native_ids, text_exact=row["reference_text"] == row["native_text"],
                   reference_eos=source_ids[-1] == 1, native_eos=native_ids[-1] == 1,
                   reference_ids=source_ids, native_ids=native_ids)
        first = next((i for i, (a, b) in enumerate(zip(source_ids, native_ids)) if a != b), None)
        if first is None and len(source_ids) != len(native_ids):
            first = min(len(source_ids), len(native_ids))
        row["first_generated_id_difference"] = first
        if first is not None and 0 < first < len(source_ids):
            for label, folder in (("native", actual), ("reference", expected)):
                width = np.fromfile(folder / "step0.f32", dtype="<f4").size
                logits = np.fromfile(folder / "teacher.f32", dtype="<f4").reshape(-1, width)[first - 1]
                top = np.argsort(-logits, kind="stable")[:2]
                row[f"{label}_top2_at_split"] = [{"id": int(j), "logit": float(logits[j])} for j in top]
                row[f"{label}_margin_at_split"] = float(logits[top[0]] - logits[top[1]])
        outcomes.append(row)
    if not outcomes or len(outcomes) != source["cases"]:
        raise ValueError("Reference case inventory is incomplete")
    report = {"source": source, "strict_atol": atol, "final_cos_min_threshold_exclusive": final_cos_min,
              "backend_requested": "gpu" if gpu else "cpu", "decoder": "ggml", "cases": outcomes}
    if resource is not None:
        peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        report["native_peak_rss_bytes"] = int(peak if sys.platform == "darwin" else peak * 1024)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return all(row["input_ids_exact"] and row["final_cosine_pass"] for row in outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    reference = commands.add_parser("reference")
    reference.add_argument("model_dir", type=Path)
    reference.add_argument("output", type=Path)
    reference.add_argument("--cases", type=Path, help="JSON array of literal historical text strings")
    reference.add_argument("--max-new-tokens", type=int, default=128, choices=range(1, 384), metavar="N")
    reference.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    reference.add_argument("--synthetic", action="store_true", help="Create a tiny random asymmetric test checkpoint")
    replay = commands.add_parser("compare")
    for key in ("reference", "native_bin", "native_gguf", "output"):
        replay.add_argument(key, type=Path)
    replay.add_argument("--atol", type=float, default=1e-4)
    replay.add_argument("--final-cos-min", type=float, default=0.99)
    replay.add_argument("--gpu", action="store_true", help="Request a GPU backend")
    args = parser.parse_args()
    if args.action == "reference":
        cases = json.loads(args.cases.read_bytes()) if args.cases else CASES
        write_reference(args.model_dir, args.output, cases, args.max_new_tokens, args.synthetic, args.device)
    else:
        raise SystemExit(0 if compare(
            args.reference, args.native_bin.resolve(), args.native_gguf, args.output,
            args.atol, args.final_cos_min, args.gpu,
        ) else 1)


if __name__ == "__main__":
    main()
