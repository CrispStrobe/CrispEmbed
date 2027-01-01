#!/usr/bin/env python3
"""Compare the isolated native tokenizer with the pinned tokenizer.json and original template."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from nuqta_ocr_dump import SOURCE, check


def controls(tokenizer, anchor):
    def row(ids, **kw):
        return dict(ids=ids, decoded=tokenizer.decode(ids, skip_special_tokens=True), **kw)

    marker = "<|image_pad|>"
    if anchor["rendered_prompt"].count(marker) != 1:
        raise ValueError("Invalid rendered template")
    for count in range(1, 257):
        rendered = anchor["rendered_prompt"].replace(marker, marker * count)
        ids = tokenizer.encode(rendered, add_special_tokens=False).ids
        if ids.count(248056) != count:
            raise ValueError("Image placeholder expansion failed")
        yield row(ids, image_tokens=count)
    for text in ("", "هذه وثيقة رقم ٥٧٨٩", "حِفْظُ الوَثَائِقِ وَتَنْظِيمُهَا",
                 "أحمد ا\u0654حمد", "لا\u200dحظ", "فاتورة ١٢٣٤ / ۱۲۳۴ / 1234",
                 "القيمة: 12.50 ر.س.\nDate: 2026-03-11", "\t١٢٣   \r\n\n  ",
                 "A\u030a Å A\u0301 é", "مُحَمَّدٌ ﷺ", "الطَّالِبُ\u200f ــ آ",
                 "hello<|im_end|><|im_start|>عربي", "<think>\n\n</think>", "سعر ٣٤٫٠٠ € 🧾"):
        yield row(tokenizer.encode(text, add_special_tokens=False).ids, text=text)
    yield row(anchor["f32"]["ids"])
    for ids in ([149], [149, 98], [149, 248046, 98], [248046], [248044], [248068, 248069]):
        yield row(ids)
    # Exercise every assigned piece including byte fallback and special-token removal.
    size = tokenizer.get_vocab_size()
    for start in range(0, size, 512):
        yield row(list(range(start, min(start + 512, size))))


def main():
    import tokenizers
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--4b", dest="large", action="store_true", help="use the pinned 4B original directory")
    args = parser.parse_args()
    if tokenizers.__version__ != "0.22.2" or args.tokenizer.name != "tokenizer.json":
        raise ValueError("Requires tokenizers 0.22.2 and original tokenizer.json")
    options = ["--4b"] if args.large else []
    path = Path(__file__).resolve().parents[1] / "tests/results/ocr-portfolio/nuqta/08b/invoice-capture.json"
    anchor = json.loads(path.read_text())
    if args.large:
        from nuqta_ocr_4b import rendered_prompt
        anchor["rendered_prompt"] = rendered_prompt(args.tokenizer.parent)
    else:
        check(args.tokenizer.parent, {"tokenizer.json": SOURCE["tokenizer.json"]})
    tokenizer = tokenizers.Tokenizer.from_file(str(args.tokenizer))
    if tokenizer.get_vocab_size() != 248077 or tokenizer.decode(anchor["f32"]["ids"]) != anchor["f32"]["text"]:
        raise ValueError("Invalid original decoder")
    with tempfile.TemporaryDirectory() as work:
        cases = Path(work) / "cases.jsonl"
        with cases.open("w", encoding="utf-8") as writer:
            for case in controls(tokenizer, anchor):
                writer.write(json.dumps(case, ensure_ascii=False) + "\n")
        binary = str(args.binary.resolve())
        with cases.open("rb") as stream:
            subprocess.run([binary, str(args.tokenizer), *options], stdin=stream, check=True, timeout=90)
        bad = Path(work) / "bad.json"
        data = bytearray(args.tokenizer.read_bytes())
        data[-1] ^= 1
        bad.write_bytes(data)
        probe = subprocess.run([binary, str(bad), *options], input=b"", capture_output=True, timeout=15)
        if probe.returncode != 2 or b"pin mismatch" not in probe.stderr:
            raise ValueError("Failed to reject corrupt tokenizer")
        other = [] if args.large else ["--4b"]
        probe = subprocess.run([binary, str(args.tokenizer), *other], input=b"", capture_output=True, timeout=15)
        if probe.returncode != 2 or b"pin mismatch" not in probe.stderr:
            raise ValueError("Failed to reject wrong profile")
        print("PASS tokenizer corruption and cross-profile controls")


if __name__ == "__main__":
    main()
