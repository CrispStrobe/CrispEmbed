"""Reduce full-page IBM and native Granite traces without publishing the raw pages."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import re
import unicodedata

from collect import describe
from granite_panel import form_diagnostics, form_numbers, score

TOKENIZER = "b56a82c4210f65ff0eb4df4d27f927c629ff4e17ca399e49fd0172e8f988359f"
SOURCE = "bf66a8244401a8e26d2ff429aa82df8550a289e5"
JPEG_REV = "90052fda6364876948d74849947f3a2119ffc7ad"
RESIZE = "cd1e91b089d7486d1e84b7319d46a8fbc4ab0c99"
NATIVE = "64eab396dea8adc2ea8646619aec363fedb0e10a"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def normalize(text):
    text = html.unescape(re.sub(r"<[^>]*>", "", text))
    return " ".join(unicodedata.normalize("NFC", text).split())


def prefix(a, b):
    return next((i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]), min(len(a), len(b)))


def decision(ids, top, index, tokenizer):
    if index == len(ids):
        return None
    a, x, b, y = top[index]
    return dict(chosen=ids[index], first=a, second=b, logits=[x, y], margin=x-y,
                pieces=[tokenizer.decode([i], skip_special_tokens=False) for i in (a, b)])


def compare(folder, gold_dir, panel, receipt, tokenizer, *, pixels=False, resize=False, jpeg=None):
    if pixels and (resize or jpeg is not None):
        raise ValueError("The native resize test cannot inject tiles")
    revision = "dc673752d1bde7064c96598c631ec2ec7dc8972b" if pixels else (RESIZE if resize else NATIVE)
    src = json.loads((folder / "source.json").read_bytes())
    status = json.loads((folder / "status.json").read_bytes())
    raw = (folder / "native.txt").read_text()
    page = src["page"]
    info = panel["inputs"][page]
    if jpeg is not None:
        revision = JPEG_REV
        decoder, mode = folder.name.split("-")
        if decoder not in ("stb", "pil") or mode not in ("torch", "pillow") or resize:
            raise ValueError("Invalid JPEG comparison")
        if (status["decoder"] != decoder or status["resize"] != mode
                or status["rgb_sha256"] != jpeg[page][decoder + "_sha256"]
                or src["image_sha256"] != jpeg[page]["sha256"]):
            raise ValueError("Mismatched JPEG decoder, resize or RGB digest")
        resize = decoder == "pil" and mode == "torch"
    label = (gold_dir / Path(page).with_suffix(".txt")).read_bytes()
    if (src["source"] != SOURCE or src["commit"] != revision or src["transformers"] != "4.57.6"
            or src["weights"] != receipt["revision"] or status["f16"] != receipt["source_sha256"]
            or src["image_sha256"] != info["image_sha256"] or digest(label) != info["gold_sha256"]):
        raise ValueError(f"Unmatched source or input for {page}")
    gold = normalize(label.decode())
    native = [int(x) for x in re.findall(r"^generated (\d+)$", raw, re.M)]
    top = [[int(a), float(x), int(b), float(y)] for a, x, b, y in
           re.findall(r"^top (\d+) (\S+) (\d+) (\S+)$", raw, re.M)]
    reference = src["generated"]
    if status["rc"] not in (0, 1):
        raise ValueError("Native replay failed")
    if not native or not reference or len(native) != len(top) or len(reference) != len(src["top"]):
        raise ValueError("Incomplete token trace")
    if any(i != pred[0] for i, pred in zip(reference, src["top"])):
        raise ValueError("Python generation differs from raw greedy logits")
    if any(i != pred[0] for i, pred in zip(native, top)):
        raise ValueError("Native greedy trace mismatch")
    prompt = re.search(r"^prompt_ids exact=(\d) elements=(\d+)$", raw, re.M)
    if not prompt or int(prompt[2]) != len(src["ids"]):
        raise ValueError("Missing or unequal prompt length")
    parity = describe(raw)
    expected = {"prompt_ids", "packed", "prefill_logits", "generated_ids"}
    expected.update(f"llm_layer_{i}_out" for i in range(40))
    for tile in range(1 + info["grid"][0] * info["grid"][1]):
        expected.update(f"tile_{tile}_{name}" for name in
                        ("pixels", "vis_patch_embed", "vis_layer_3", "vis_layer_7", "vis_layer_15",
                         "vis_layer_26", "projector"))
    if "length mismatch generated_ids " in raw:
        parity["stages"]["generated_ids"] = dict(status="length_mismatch", cos=None)
        parity["counts"]["length_mismatch"] = 1
        parity["first_failure"] = parity["first_failure"] or "generated_ids"
    if set(parity["stages"]) != expected or len(expected) != src["taps"]:
        raise ValueError(f"Stage mismatch: {set(parity['stages']) ^ expected}")
    if any(v.get("status") == "unavailable" for v in parity["stages"].values()):
        raise ValueError("Invalid measurement")
    if (pixels or resize) and any(v["max_abs"] != 0 for k, v in parity["stages"].items() if k.endswith("_pixels")):
        raise ValueError("Normalized tiles differ from Python")
    i = prefix(reference, native)
    eos = src["eos"] if isinstance(src["eos"], list) else [src["eos"]]

    def metrics(ids):
        text = normalize(tokenizer.decode(ids, skip_special_tokens=False))
        row = score(gold, text)
        row.update(tokens=len(ids), eos=ids[-1] in eos)
        if "form" in page:
            row.update(form_diagnostics(gold, text), form_numbers=form_numbers(text))
        return row

    python = metrics(reference)
    cpp = metrics(native)
    # IBM enables clean_up_tokenization_spaces. Compare like-for-like raw token
    # decoding above, and preserve the processor's punctuation cleanup separately.
    processor_text = normalize(src["text"])
    decoded = normalize(tokenizer.decode(reference, skip_special_tokens=False))
    if processor_text not in (decoded, decoded.replace(" ?", "?")):
        raise ValueError("Unexpected token decoding difference")
    processor_output = score(gold, processor_text)
    processor_output["removed_question_spaces"] = len(decoded) - len(processor_text)
    prior = panel["runs"]["granite-vision-3.3-2b-f16-anyres"]["pages"][page]
    return dict(page=page, commit=revision, reference_pixels=pixels,
                prompt_sha256=digest(json.dumps(src["ids"]).encode()),
                reference_ids_sha256=digest(json.dumps(reference).encode()),
                native_ids_sha256=digest(json.dumps(native).encode()),
                image_sha256=src["image_sha256"], processor=src["processor"],
                torch=src["torch"], torchvision=src["torchvision"], transformers=src["transformers"],
                prompt_tokens=len(src["ids"]), prompt_exact=prompt[1] == "1", common_prefix=i,
                exact=reference == native, strict_rc=status["rc"], python=python, native=cpp,
                processor_output=processor_output,
                same_text_as_archived_f16=prior["text_sha256"] == cpp["text_sha256"],
                first_difference=None if reference == native else dict(index=i,
                    python=decision(reference, src["top"], i, tokenizer), native=decision(native, top, i, tokenizer)),
                **parity)


def fallback(folder, receipt):
    source = json.loads((folder / "source.json").read_bytes())
    status = json.loads((folder / "status.json").read_bytes())
    log = (folder / "native.txt").read_text()
    restored = re.search(r"restored (\d+) cached positions at decode step (\d+)", log)
    tokens = [int(x) for x in re.findall(r"^generated (\d+)$", log, re.M)]
    if (not restored or int(restored[2]) != 4 or int(restored[1]) != len(source["ids"]) + 4
            or source["source"] != SOURCE or source["page"] != "fox.png"
            or source["image_sha256"] != "d139a96e514217e63970cea943e93b82a02521108ce2a2367069a14d57c87f39"
            or source["commit"] != "52d4a9c057a527bcf5b3d7d8767fa819b4e8162a"
            or status["f16"] != receipt["source_sha256"] or "prompt_ids exact=1 " not in log):
        raise ValueError("Missing or incorrect fallback")
    result = describe(log)
    if status["rc"] or tokens != source["generated"] or result["counts"] != {"PASS": 72}:
        raise ValueError("Forced fallback parity failed")
    return dict(commit=source["commit"], page=source["page"], image_sha256=source["image_sha256"],
                prompt_tokens=len(source["ids"]), restored=int(restored[1]), decode_step=int(restored[2]),
                exact=True, tokens=tokens, **result)


if __name__ == "__main__":
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--jpeg", action="store_true")
    args = parser.parse_args()
    tok = args.root / "granite-tokens/tokenizer.json"
    if digest(tok.read_bytes()) != TOKENIZER:
        raise ValueError("Tokenizer changed")
    tokenizer = Tokenizer.from_file(str(tok))
    panel = json.loads((args.results / "granite-panel.json").read_bytes())
    receipt = json.loads((args.results / "granite-published.json").read_bytes())
    if args.jpeg:
        decode = json.loads((args.results / "granite-decode.json").read_bytes())["pages"]
        baseline = json.loads((args.results / "granite-source-pages.json").read_bytes())["native_torch_resize"]
        cases = {}
        for case in ("pil-pillow", "pil-torch", "stb-pillow", "stb-torch"):
            row = compare(args.root / "granitejpeg" / case, args.root / "grid-compare",
                          panel, receipt, tokenizer, jpeg=decode)
            for key in ("image_sha256", "reference_ids_sha256", "prompt_sha256", "prompt_tokens",
                        "processor", "torch", "torchvision", "transformers"):
                if row[key] != baseline[key]:
                    raise ValueError(f"{case} reference mismatch: {key}")
            if not row["prompt_exact"] or not row["native"]["eos"]:
                raise ValueError(f"{case} incomplete decode or prompt mismatch")
            row["rgb_sha256"] = decode[row["page"]][case.split("-")[0] + "_sha256"]
            cases[case] = row
        report = dict(source=SOURCE, native=JPEG_REV, tokenizer_sha256=TOKENIZER,
                      f16=receipt["source_sha256"], cases=cases)
        (args.results / "granite-jpeg-pages.json").write_bytes((json.dumps(report, indent=1) + "\n").encode())
        raise SystemExit(0)
    rows = [compare(args.root / name, args.root / "grid-compare", panel, receipt, tokenizer)
            for name in ("sourceform", "sourceprint")]
    if {r["page"] for r in rows} != {"real_en-form-economic-journal-67.jpg", "real_de-degraded-freiligrath-46.jpg"}:
        raise ValueError("Unexpected pages")
    injected = compare(args.root / "sourcepixels", args.root / "grid-compare", panel, receipt, tokenizer, pixels=True)
    resized = compare(args.root / "sourcenative", args.root / "grid-compare", panel, receipt, tokenizer, resize=True)
    for control in (injected, resized):
        for key in ("image_sha256", "reference_ids_sha256", "prompt_sha256", "prompt_tokens",
                    "processor", "torch", "torchvision"):
            if control[key] != rows[1][key]:
                raise ValueError(f"Unmatched pixel control: {key}")
    report = dict(source=SOURCE, native=NATIVE, tokenizer_sha256=TOKENIZER, f16=receipt["source_sha256"],
                  pixel_control=injected, native_torch_resize=resized,
                  rows=rows, fallback=fallback(args.root / "sourcefallback", receipt))
    (args.results / "granite-source-pages.json").write_bytes((json.dumps(report, indent=1) + "\n").encode())
