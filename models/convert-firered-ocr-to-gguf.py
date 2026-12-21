"""Convert FireRed-OCR using the shared Qwen3-VL layout and tokenizer.

Supply a local snapshot with tokenizer files, or a Hugging Face model ID.
Use --fp16 to write F16 matrices with F32 norms and biases.
"""

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()
    converter = Path(__file__).with_name("convert-qwen3vl-to-gguf.py")
    subprocess.run([sys.executable, str(converter), "--model", args.model,
                    "--output", args.output, "--require-tokenizer", "--dtype",
                    "f16" if args.fp16 else "f32"], check=True)


if __name__ == "__main__":
    main()
