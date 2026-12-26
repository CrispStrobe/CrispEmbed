"""Read one page or aligned line crops, preserving every candidate and original spelling."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import re
import runpy
import unicodedata

CONVERTER = runpy.run_path(str(Path(__file__).resolve().parents[1] / "models/convert-qwen35-ocr-to-gguf.py"))
LECTOR = CONVERTER["LECTOR"]
STOP = {1: "eos", 2: "token_limit", 3: "context_limit", 4: "error", 5: "repetition"}


def repeated_passage(raw):
    """Flag adjacent copies, including the two-copy failure missed by unlooping."""
    words = raw.split()
    for width in range(6, min(32, len(words) // 2) + 1):
        for start in range(len(words) - 2 * width + 1):
            mid = start + width
            if words[start] == words[mid] and words[start:mid] == words[mid:mid + width]:
                return True
    return False


def reading(label, raw, stop, box, expected_lines=None):
    # A separate retrieval field never replaces the source or silently expands abbreviations.
    search = unicodedata.normalize("NFC", raw).casefold().replace("æ", "ae").replace("œ", "oe")
    row = dict(model=label, box=box, raw=raw, search=search, stop=stop,
               review=stop not in ("eos", "line") or not raw.strip())
    if label.startswith("lector-"):
        row["repeated_passage"] = repeated_passage(raw)
        row["review"] |= row["repeated_passage"]
        if expected_lines is not None:
            count = sum(bool(line.strip()) for line in raw.splitlines())
            row.update(expected_lines=expected_lines, observed_lines=count)
            row["review"] |= count != expected_lines
    return row


def page_image(image, side):
    from PIL import Image
    image = image.convert("RGB")
    scale = side / max(image.size)
    if scale < 1:
        image = image.resize(tuple(max(1, round(d * scale)) for d in image.size), Image.Resampling.LANCZOS)
    return image


def reference(name, image, device, trace=None):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForImageTextToText, AutoProcessor
    revision, _, side = LECTOR[name]
    model = "julioalonzom/" + name
    root = Path(snapshot_download(model, revision=revision,
                                 allow_patterns=["*.json", "*.jinja", "*.safetensors", "prompt.txt"]))
    prompt = CONVERTER["lector_profile"](root, name, model, revision)["default_prompt"]
    processor = AutoProcessor.from_pretrained(root, local_files_only=True)
    processor.image_processor.min_pixels = 262144
    processor.image_processor.max_pixels = side**2
    messages = [dict(role="user", content=[dict(type="image"), dict(type="text", text=prompt)])]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = processor(text=[text], images=[page_image(image, side)], return_tensors="pt").to(device)
    if trace is not None:
        trace.update(revision=revision, grid=inputs.image_grid_thw.tolist(), prompt_ids=inputs.input_ids[0].tolist())
    net = AutoModelForImageTextToText.from_pretrained(root, dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    with torch.inference_mode():
        ids = net.generate(**inputs, max_new_tokens=3500, do_sample=False, repetition_penalty=1.0,
                           use_cache=True)[:, inputs.input_ids.shape[1]:]
    if trace is not None:
        trace["token_ids"] = ids[0].tolist()
    raw = processor.batch_decode(ids, skip_special_tokens=True)[0]
    return raw, "eos" if ids[0, -1].item() == 248046 else "token_limit"


def native(lib, kind, path, images, threads, trace=None):
    ptr, integer, string = C.c_void_p, C.c_int, C.c_char_p
    tess = kind == "tess"
    prefix = "tesseract_lstm_" if tess else "qwen35_ocr_"

    def bind(symbol, result, *args):
        f = getattr(lib, prefix + symbol)
        f.argtypes, f.restype = args, result
        return f

    init = bind("init", ptr, string, integer)
    free = bind("free", None, ptr)
    ctx = init(os.fsencode(path), threads)
    if not ctx:
        raise RuntimeError(f"Failed to load {path}")
    try:
        extra = [] if tess else [integer, string]
        read = bind("recognize" if tess else "recognize_raw", ptr, ptr, string, integer, integer,
                    *extra, C.POINTER(integer))
        if not tess:
            if kind == "medusa":
                if not bind("is_medusa02", integer, ptr)(ctx):
                    raise ValueError("Expected a Medusa line checkpoint")
            elif bind("lector_size", integer, ptr)(ctx) != int(kind[7]):
                raise ValueError("Lector model does not match the requested profile")
            last = bind("last_stop", integer, ptr)
        for crop in images:
            image = page_image(crop, LECTOR[kind][2]) if kind in LECTOR else crop.convert("L" if tess else "RGB")
            length = integer()
            args = [] if tess else [3, None]
            result = read(ctx, image.tobytes(), *image.size, *args, C.byref(length))
            if not result or length.value < 0:
                raise RuntimeError(f"Recognition failed for {path}")
            if trace is not None and not tess:
                count = integer()
                tokens = bind("token_ids", C.POINTER(integer), ptr, C.POINTER(integer))(ctx, C.byref(count))
                if not tokens or not 1 <= count.value <= 4096:
                    raise RuntimeError("Missing or invalid native token stream")
                trace["token_ids"] = tokens[:count.value]
            yield C.string_at(result, length.value).decode(), "line" if tess else STOP.get(last(ctx), "error")
    finally:
        free(ctx)


def regions(size, boxes):
    w, h = size
    if not boxes:
        return [[0, 0, w, h]]
    for box in boxes:
        x, y, right, bottom = box
        if not (0 <= x < right <= w and 0 <= y < bottom <= h):
            raise ValueError(f"Invalid crop {box} for {size}")
    return boxes


def main():
    from PIL import Image, ImageOps
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("--lib")
    p.add_argument("--reference", choices=LECTOR)
    p.add_argument("--trace", action="store_true", help="Include generated token IDs and reference prompt/grid")
    p.add_argument("--device", default="cpu")
    p.add_argument("--model", action="append", default=[], metavar="KIND=GGUF")
    p.add_argument("--box", nargs=4, type=int, action="append", metavar=("X", "Y", "RIGHT", "BOTTOM"))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--expected-lines", type=int, help="Expected nonblank lines per Lector crop")
    args = p.parse_args()
    if not args.reference and not args.model:
        p.error("Supply --reference or --model")
    if args.model and not args.lib:
        p.error("Native inference needs --lib")
    models = []
    for spec in args.model:
        kind, _, path = spec.partition("=")
        if not path or kind not in (*LECTOR, "medusa", "tess"):
            p.error("Choose lector-4b-v2, lector-2b-v1, medusa or tess and a GGUF path")
        models.append((kind, path))
    if (args.reference or any(k in LECTOR for k, _ in models)) and any(k not in LECTOR for k, _ in models):
        p.error("Run page and line models separately")
    if args.expected_lines is not None and (args.expected_lines < 1 or any(k not in LECTOR for k, _ in models)):
        p.error("--expected-lines needs a positive count and Lector page models")
    with Image.open(args.image) as source:
        image = ImageOps.exif_transpose(source)
    boxes = regions(image.size, args.box)
    if args.reference and len(boxes) != 1:
        p.error("Reference mode expects a single page")
    results = [[] for _ in boxes]

    trace = {} if args.trace else None

    def record(index, label, raw, stop):

        row = reading(label, raw, stop, boxes[index], args.expected_lines)
        if trace is not None:
            row.update(trace)
            trace.clear()
        if label.startswith("lector-"):
            # Retain unmodified Markdown even when the upstream loop guard removes content.
            clean = re.sub(r"^\|.*$\n?", "", raw, flags=re.M)
            row["unlooped"] = re.sub(r"(.{12,1500}?)\1{2,}", r"\1", clean, flags=re.S)
            row["review"] |= row["unlooped"] != raw
        results[index].append(row)

    if args.reference:
        record(0, args.reference + ":reference", *reference(args.reference, image.crop(boxes[0]), args.device, trace))
    if models:
        os.environ["CRISPEMBED_QWEN35_OCR"] = "1"
        os.environ["CRISPEMBED_QWEN35_QUANT"] = "1"
        for kind, path in models:
            if kind != "tess":
                os.environ["CRISPEMBED_MEDUSA_HTR" if kind == "medusa" else "CRISPEMBED_LECTOR_OCR"] = "1"
        lib = C.CDLL(args.lib)
        for kind, path in models:
            crops = (image.crop(box) for box in boxes)
            for i, (raw, stop) in enumerate(native(lib, kind, path, crops, args.threads, trace)):
                record(i, kind + ":" + Path(path).name, raw, stop)
    for rows in results:
        print(json.dumps(dict(image=args.image, disagree=len({r["raw"] for r in rows}) > 1, readings=rows),
                         ensure_ascii=False))


if __name__ == "__main__":
    main()
