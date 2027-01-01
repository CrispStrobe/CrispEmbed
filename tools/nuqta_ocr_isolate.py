#!/usr/bin/env python3
"""Replay native Nuqta vision boundaries through the original last block and inspect recurrent rows."""
import argparse
import hashlib
import json
from pathlib import Path

from nuqta_ocr_dump import SOURCE, check, digest, profile
from nuqta_ocr_report import summarize

CACHE = "cached.cache.0.recurrent_states"
PREFIX = "prefill.vision."
PROBE = PREFIX + "probe.11."


def raw_tensor(directory, key, shape):
    import numpy as np
    path = directory / (key + ".f32")
    if path.stat().st_size != int(np.prod(shape)) * 4:
        raise ValueError(f"Incorrect native size for {key}")
    data = np.fromfile(path, dtype="<f4").reshape(shape)
    if not np.isfinite(data).all():
        raise ValueError(f"Nonfinite values in {key}")
    return data


def check_stats(values, expected, fields):
    """Match the C++ F32 differences and double-precision reductions."""
    import numpy as np
    diff = np.abs(values - expected).astype(np.float64)
    measured = [diff.max(), diff.mean(), np.sqrt(np.mean(diff * diff)),
                np.sqrt(np.sum(np.square(values, dtype=np.float64))),
                np.sqrt(np.sum(np.square(expected, dtype=np.float64)))]
    return (int(fields[0]) == values.size and int(fields[8]) == int(diff.argmax()) // diff.shape[-1]
            and np.allclose(measured, list(map(float, fields[3:8])), rtol=1e-7, atol=0))


def cache_rows(native, original):
    """Match crispembed_diff's contiguous last-axis rows and zero-vector convention."""
    import numpy as np
    if (native.shape != original.shape or native.ndim != 4 or native.shape[0] != 1
            or not native.size or not np.isfinite(native).all() or not np.isfinite(original).all()):
        raise ValueError("Invalid recurrent state")
    a, b = [v.reshape(-1, v.shape[-1]).astype(np.float64) for v in (native, original)]
    aa, bb, ab = (np.sum(x, axis=1) for x in (a*a, b*b, a*b))
    if min(aa.sum(), bb.sum()) <= 1e-18:
        raise ValueError("Zero total state")
    valid = (aa > 1e-18) & (bb > 1e-18)
    cos = np.divide(ab, np.sqrt(aa * bb), out=((aa <= 1e-18) & (bb <= 1e-18)).astype(float), where=valid)
    i = int(cos.argmin())
    negative = cos < 0
    return dict(rows=len(cos), negative=int(negative.sum()), min_cos=float(cos[i]),
                global_cos=float(ab.sum() / np.sqrt(aa.sum() * bb.sum())),
                negative_ref_energy_fraction=float(bb[negative].sum() / bb.sum()),
                worst_head=i // native.shape[-2], worst_row=i % native.shape[-2],
                worst_native_norm=float(np.sqrt(aa[i])), worst_ref_norm=float(np.sqrt(bb[i])),
                worst_max_abs=float(np.max(np.abs(a[i] - b[i]))))


def error(got, expected):
    import torch
    if got.shape != expected.shape or not torch.isfinite(got).all() or not torch.isfinite(expected).all():
        raise ValueError("Invalid boundary")
    delta = (got - expected).abs()
    return dict(max_abs=delta.max().item(), row=delta.argmax().item() // delta.shape[-1])


def trace(blocks, source, native):
    """Feed each native block boundary through every remaining original block."""
    import torch

    if len(blocks) != 12:
        raise ValueError("Unexpected vision depth")
    ref = lambda key: torch.from_numpy(source[PREFIX + key])
    got = lambda key: torch.from_numpy(native(PREFIX + key))
    expected = ref("layer.11")
    cu = torch.tensor([0, len(expected)], dtype=torch.int32)
    positions = tuple(ref("rotary_" + t) for t in ("cos", "sin"))

    def suffix(start, state, validate=False):
        for index in range(start, 12):
            state = blocks[index](state, cu_seqlens=cu, position_embeddings=positions)
            if validate and not torch.equal(state, ref(f"layer.{index}")):
                raise ValueError(f"Original replay mismatch at block {index}")
        return state

    suffix(0, ref("embedded"), True)
    trials = {"patch_only": suffix(0, got("patch_embed") + ref("position")),
              "embedded": suffix(0, got("embedded"))}
    for i in range(11):
        trials[f"layer.{i}"] = suffix(i + 1, got(f"layer.{i}"))
    return {key: error(value, expected) for key, value in trials.items()}


def vision(block, source, native):
    """Use a single original module for every suffix. Each trial changes only its stated input."""
    import torch
    hidden, attn = PREFIX + "layer.10", PROBE + "attention"
    last = PREFIX + "layer.11"
    ref = lambda key: torch.from_numpy(source[key])
    got = lambda key: torch.from_numpy(native(key))
    x, y = ref(hidden), ref(attn)
    u, v = got(hidden), got(attn)
    positions = tuple(ref(PREFIX + "rotary_" + t) for t in ("cos", "sin"))
    cu = torch.tensor([0, x.shape[0]], dtype=torch.int32)
    if source["input.image_grid_thw"].shape != (1, 3) or source["input.image_grid_thw"][0, 0] != 1:
        raise ValueError("Expected one static image")
    expected = ref(last)

    def complete(z):
        return block(z, cu_seqlens=cu, position_embeddings=positions)

    def suffix(residual):
        return residual + block.mlp(block.norm2(residual))

    if not torch.equal(complete(x), expected) or not torch.equal(suffix(x + y), expected):
        raise ValueError("The original block failed its exact replay")
    # Local operation errors use native inputs on both sides. A full-block
    # replay instead measures how much of the upstream error survives.
    r = u + v
    norm = got(PROBE + "norm2")
    up = got(PROBE + "up")
    act = got(PROBE + "activation")
    down = got(PROBE + "down")
    if not torch.equal(r + down, got(last)):
        raise ValueError("Inconsistent native residual")
    local = dict(norm2=error(block.norm2(r), norm), up=error(block.mlp.linear_fc1(norm), up),
                 activation=error(block.mlp.act_fn(up), act), down=error(block.mlp.linear_fc2(act), down))
    trials = dict(native=got(last), layer10=complete(u), residual_only=suffix(u + y),
                  attention_only=suffix(x + v), both_inputs=suffix(r), norm2=r + block.mlp(norm))
    return dict(local=local, output={k: error(value, expected) for k, value in trials.items()})


def analyze(directory, model, variants):
    import numpy as np
    import torch
    import tokenizers
    import transformers

    capture = json.loads((directory / "capture.json").read_text())
    if (capture["revision"] != profile.SOURCE_REVISION or capture["source_hashes"] != SOURCE
            or capture["versions"]["tokenizers"] != tokenizers.__version__
            or capture["versions"]["transformers"] != transformers.__version__
            or capture["versions"]["torch"] != torch.__version__ or capture["threads"] != 4):
        raise ValueError("Unexpected model or CPU configuration")
    check(model, SOURCE)
    check(directory, {"reference.npz": capture["artifacts"]["reference.npz"]})
    torch.set_num_threads(4)
    tokenizer = tokenizers.Tokenizer.from_file(str(model / "tokenizer.json"))
    if {"f32", "both"}.intersection(variants):
        original = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
            model, local_files_only=True, trust_remote_code=False, dtype=torch.float32, attn_implementation="eager"
        ).eval()
        block = original.model.visual.blocks[11]
    results = {}
    with np.load(directory / "reference.npz") as source, torch.inference_mode():
        for label in variants:
            path = directory.parent / "raw" / (directory.name + "-" + label)
            log = directory.parent / "log" / (path.name + ".diff")
            precision = {"f32": "f32", "both": "f32", "attn": "q4_k", "first": "q4_k"}[label]
            run = summarize(log, capture["f32"]["ids"], precision)
            decoded = tokenizer.decode(run["different_ids"] or capture["f32"]["ids"], skip_special_tokens=True)
            if run["native"] != dict(prompt_tokens=capture["prompt_tokens"], decoded=decoded):
                raise ValueError("Missing PNG and token controls")
            comparisons = {fields[1]: fields[2:] for line in log.read_text().split("\n")
                           if (fields := line.split()) and fields[0] == "DIFF"}

            hashes = {}

            def native(key):
                expected = source[key]
                values = raw_tensor(path, key, expected.shape)
                if not check_stats(values, expected, comparisons[key]):
                    raise ValueError(f"Mismatched dump for {key}")
                hashes[key] = hashlib.sha256(values.tobytes()).hexdigest()
                return values

            cache = cache_rows(native(CACHE), source[CACHE])
            if not np.allclose([cache["min_cos"], cache["global_cos"]], list(map(float, comparisons[CACHE][1:3])),
                               rtol=1e-7, atol=1e-8):
                raise ValueError("Recurrent rows disagree with native log")
            result = dict(cache=cache, comparisons=run["comparisons"], log_sha256=digest(log),
                          strict=run["strict_failures"], calibrated=run["calibrated_failures"],
                          min_score_cos=run["worst_score"]["global_cos"], greedy_ids_equal=run["greedy_ids_equal"],
                          text=run["native"]["decoded"], stop=run["stop"])
            if precision == "f32":
                result["vision"] = vision(block, source, native)
                result["suffixes"] = trace(original.model.visual.blocks, source, native)
            result["native_sha256"] = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
            results[label] = result
    return dict(reference=capture["artifacts"]["official-delta.gguf"], runs=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("variants", choices=["f32", "both", "attn", "first"], nargs="+")
    args = parser.parse_args()
    print(json.dumps(analyze(args.directory, args.model, args.variants), indent=2, ensure_ascii=False))
