"""Convert FireRed-OCR using the shared Qwen3-VL layout and tokenizer.

Supply a local snapshot with tokenizer files, or a Hugging Face model ID.
Use --fp16 to write F16 matrices with F32 norms and biases.

The BPE data is checked before conversion and read back afterwards. The output
appears only if both agree, because the runtime prints comma-separated token IDs
for a file without a tokenizer. general.name is always FireRed-OCR, because the
runtime uses it to turn off the repeated n-gram ban that corrupts HTML tables.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

# IDs hardcoded in src/qwen2vl_ocr.cpp for the prompt and for stopping.
RUNTIME_IDS = {
    "<|im_start|>": 151644, "<|im_end|>": 151645, "<|vision_start|>": 151652,
    "<|vision_end|>": 151653, "<|image_pad|>": 151655,
    "system": 8948, "user": 872, "assistant": 77091, "Ċ": 198,
}
EOS = "<|im_end|>"
NAME = "FireRed-OCR"


def source_file(model, name):
    folder = Path(model)
    if folder.is_dir():
        return folder / name
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError
    try:
        return Path(hf_hub_download(model, name))
    except EntryNotFoundError:
        return folder / name


def read_tokenizer(model):
    """Return the ordered tokens and merges, or raise ValueError."""
    data = json.loads(source_file(model, "tokenizer.json").read_text(encoding="utf-8"))
    table = dict(data["model"]["vocab"])
    table.update((t["content"], t["id"]) for t in data.get("added_tokens", []))
    tokens = sorted(table, key=table.get)
    if not tokens or [table[t] for t in tokens] != list(range(len(tokens))):
        raise ValueError("tokenizer.json token IDs are not contiguous from zero")
    for token, index in RUNTIME_IDS.items():
        if table.get(token) != index:
            raise ValueError(f"{token!r} has ID {table.get(token)}, the runtime expects {index}")

    merges = [m if isinstance(m, str) else " ".join(m) for m in data["model"].get("merges", [])]
    if not merges:
        raise ValueError("tokenizer.json has no merges")
    for merge in merges:
        left, _, right = merge.partition(" ")
        if not {left, right, left + right} <= table.keys():
            raise ValueError(f"merge {merge!r} is outside the vocabulary")
    # The shared converter prefers merges.txt, so a stale copy would win silently.
    path = source_file(model, "merges.txt")
    if path.exists():
        lines = [x.strip() for x in path.read_text(encoding="utf-8").split("\n")]
        if [x for x in lines if x and not x.startswith("#version:")] != merges:
            raise ValueError("merges.txt differs from tokenizer.json")

    eos = json.loads(source_file(model, "tokenizer_config.json").read_text(encoding="utf-8")).get("eos_token")
    eos = eos.get("content") if isinstance(eos, dict) else eos
    if eos != EOS:
        raise ValueError(f"EOS is {eos!r}, the runtime stops on {EOS!r}")
    return tokens, merges


def check_output(path, tokens, merges):
    import gguf
    fields = gguf.GGUFReader(path).fields
    expected = {"general.name": NAME, "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.merges": merges,
                "tokenizer.ggml.eos_token_id": RUNTIME_IDS[EOS]}
    for name, value in expected.items():
        field = fields.get(name)
        if field is None or field.contents() != value:
            # A traceback retaining the memory map prevents Windows from
            # removing the rejected temporary file.
            del field, fields
            raise ValueError(f"{name} differs from the source model")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()
    local = Path(args.model).is_dir()
    if not local and args.model.split("/")[-1] != NAME:
        raise ValueError(f"{args.model} is not a local snapshot or a {NAME} model ID")
    tokens, merges = read_tokenizer(args.model)
    converter = Path(__file__).with_name("convert-qwen3vl-to-gguf.py")
    # Follow a symlink so that the replace stays on the target's filesystem.
    output = Path(args.output).resolve()
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".firered-ocr-") as folder:
        staged = Path(folder) / "model.gguf"
        subprocess.run([sys.executable, str(converter), "--model", args.model, "--model-name", NAME,
                        "--output", str(staged), "--require-tokenizer", "--dtype",
                        "f16" if args.fp16 else "f32"], check=True)
        check_output(staged, tokens, merges)
        os.replace(staged, output)


if __name__ == "__main__":
    main()
