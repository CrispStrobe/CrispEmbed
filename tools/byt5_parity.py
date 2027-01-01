#!/usr/bin/env python3
"""Dump Transformers references, then compare the standalone CrispEmbed ByT5 probe."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess

import numpy as np


CASES = (
    "videt homo aīam ſuã cupidam",
    "metalloꝝ & plantarū",
    "aſtrorum nume¬rum↵ſicut ignoramus",
)


def write_reference(model_dir, output, cases, max_new_tokens, synthetic):
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer, ByT5Tokenizer, T5Config, T5ForConditionalGeneration

    torch.set_num_threads(2)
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
    model.eval()
    output.mkdir()
    provenance = {
        "synthetic": synthetic, "max_new_tokens": max_new_tokens, "cases": len(cases),
        "transformers": importlib.metadata.version("transformers"),
        "torch": torch.__version__, "weights": {},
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
            inputs = tokenizer(text, return_tensors="pt")
            if len(raw) >= 512 or inputs.input_ids[0].tolist() != [byte + 3 for byte in raw] + [1]:
                raise ValueError(f"Case {i} is outside the literal ByT5 UTF-8 input contract")
            (folder / "input.txt").write_bytes(raw)
            inputs.input_ids.numpy().astype("<i4").tofile(folder / "inputs.i32")
            encoder = model.encoder(**inputs).last_hidden_state
            encoder.detach().cpu().numpy().astype("<f4").tofile(folder / "encoder.f32")
            initial = model(**inputs, decoder_input_ids=torch.tensor([[0]]), use_cache=False).logits
            initial.detach().cpu().numpy().astype("<f4").tofile(folder / "step0.f32")
            generated = model.generate(
                **inputs, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens, use_cache=True,
            )[0]
            generated.numpy().astype("<i4").tofile(folder / "generated.i32")
            text = tokenizer.decode(generated, skip_special_tokens=True)
            (folder / "output.txt").write_bytes(text.encode("utf-8"))
    (output / "source.json").write_text(json.dumps(provenance, indent=2) + "\n")


def compare(reference, native_bin, native_gguf, out, atol, ggml_decode):
    source = json.loads((reference / "source.json").read_bytes())
    directory = out.parent / (out.stem + "-native")
    directory.mkdir()
    outcomes = []
    env = os.environ | {"CRISPEMBED_PIX2STRUCT_ENC_GPU": "0",
                        "CRISPEMBED_PIX2STRUCT_GGML_DECODE": "1" if ggml_decode else "0"}
    for expected in sorted(reference.glob("case-*")):
        actual = directory / expected.name
        subprocess.run(
            [native_bin, native_gguf, expected / "input.txt", actual, str(source["max_new_tokens"])],
            check=True, env=env,
        )
        row = {"case": expected.name, "stages": {}}
        for name, dtype in (("inputs.i32", "<i4"), ("encoder.f32", "<f4"), ("step0.f32", "<f4"),
                            ("generated.i32", "<i4"), ("output.txt", None)):
            if dtype is None:
                # The reference tokenizer drops malformed Unicode byte sequences.
                a = (actual / name).read_bytes().decode("utf-8", errors="ignore")
                b = (expected / name).read_bytes().decode("utf-8")
                row["stages"][name] = {"pass": a == b}
            elif dtype == "<i4":
                identical = (actual / name).read_bytes() == (expected / name).read_bytes()
                row["stages"][name] = {"pass": identical}
            else:
                a = np.fromfile(actual / name, dtype=dtype).astype(np.float64)
                b = np.fromfile(expected / name, dtype=dtype).astype(np.float64)
                valid = a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
                settings = {"actual_elements": a.size, "expected_elements": b.size}
                if valid and a.size:
                    error = float(np.max(np.abs(a - b)))
                    settings.update(max_abs_error=error, max_abs_reference=float(np.max(np.abs(b))))
                row["stages"][name] = {"pass": valid and bool(a.size) and error <= atol, **settings}
        row["first_failure"] = next((name for name, stage in row["stages"].items() if not stage["pass"]), None)
        outcomes.append(row)
    if not outcomes or len(outcomes) != source["cases"]:
        raise ValueError("Reference case inventory is incomplete")
    report = {"source": source, "atol": atol, "ggml_decode": ggml_decode, "cases": outcomes}
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return all(row["first_failure"] is None for row in outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    reference = commands.add_parser("reference")
    reference.add_argument("model_dir", type=Path)
    reference.add_argument("output", type=Path)
    reference.add_argument("--cases", type=Path, help="JSON array of literal historical text strings")
    reference.add_argument("--max-new-tokens", type=int, default=128, choices=range(1, 384), metavar="N")
    reference.add_argument("--synthetic", action="store_true", help="Create a tiny random asymmetric test checkpoint")
    replay = commands.add_parser("compare")
    for key in ("reference", "native_bin", "native_gguf", "output"):
        replay.add_argument(key, type=Path)
    replay.add_argument("--atol", type=float, default=1e-4)
    replay.add_argument("--ggml-decode", action="store_true")
    args = parser.parse_args()
    if args.action == "reference":
        cases = json.loads(args.cases.read_bytes()) if args.cases else CASES
        write_reference(args.model_dir, args.output, cases, args.max_new_tokens, args.synthetic)
    else:
        raise SystemExit(0 if compare(
            args.reference, args.native_bin.resolve(), args.native_gguf, args.output,
            args.atol, args.ggml_decode,
        ) else 1)


if __name__ == "__main__":
    main()
