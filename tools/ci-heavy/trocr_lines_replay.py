"""Compare isolated printed lines against Microsoft's original TrOCR and the native DBNet pipeline."""
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp

import gguf
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw, ImageFont
from rapidfuzz.distance import Levenshtein
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

OUT = Path(os.environ["HEAVY_OUT"])
TMP = Path(os.environ["HEAVY_SCRATCH"])
SOURCE = "microsoft/trocr-small-printed"
REV = "04e994ab854b0089d4929f48c2b4dbe2ce78a340"
PIN = "6336865663c9068c3dae952dd514f30fd76d99b1"
LINES = ["PRINTED DOCUMENT", "The quick brown fox", "0123456789", "Invoice 30172",
         "TOTAL 42.50", "14 March 2026", "AB-204/75", "London Bridge", "RIVER STREET", "Test 004"]


def cases():
    font = ImageFont.truetype("DejaVuSans.ttf", 36)
    for i, gold in enumerate(LINES):
        box = font.getbbox(gold)
        image = Image.new("RGB", (box[2] - box[0] + 20, box[3] - box[1] + 16), "white")
        ImageDraw.Draw(image).text((10 - box[0], 8 - box[1]), gold, font=font,
                                   fill="darkblue" if i == 9 else "black")
        path = TMP / f"line{i}.png"
        image.save(path)
        yield path, gold


def score(text, gold, reference):
    return dict(length=len(text), edits=Levenshtein.distance(text, gold) if text else None,
                folded=Levenshtein.distance(text.casefold(), gold.casefold()) if text else None,
                upstream_match=bool(text) and text == reference)


def bake(inputs):
    torch.set_num_threads(4)
    proc = TrOCRProcessor.from_pretrained(SOURCE, revision=REV, use_fast=False)
    model = VisionEncoderDecoderModel.from_pretrained(SOURCE, revision=REV, dtype=torch.float32).eval()
    with torch.inference_mode():
        for i, (path, gold) in enumerate(inputs):
            x = proc(images=Image.open(path).convert("RGB"), return_tensors="pt").pixel_values
            if i == 0:
                enc = model.encoder(pixel_values=x, output_hidden_states=True)
                writer = gguf.GGUFWriter(str(OUT / "trocr.gguf"), "trocr_ref")
                for idx, value in enumerate(enc.hidden_states):
                    writer.add_tensor(f"enc_layer_{idx-1}" if idx else "enc_embed", value[0].numpy().copy())
                writer.add_tensor("enc_output", enc.last_hidden_state[0].numpy().copy())
                writer.write_header_to_file()
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
                writer.close()
            ids = model.generate(x, do_sample=False, num_beams=1, max_new_tokens=64)
            yield proc.batch_decode(ids, skip_special_tokens=True)[0].strip()


def main():
    inputs = list(cases())
    texts = list(bake(inputs))
    assert all(texts)
    report = dict(source=REV, weights=PIN, images=[hashlib.sha256(p.read_bytes()).hexdigest() for p, _ in inputs],
                  gold=[len(s) for _, s in inputs], rows={"python": [score(t, g, t) for t, (_, g) in zip(texts, inputs)]})
    sp.check_call(["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release"])
    sp.check_call(["cmake", "--build", "build", "-j4", "--target", "crispembed-cli", "crispembed-quantize"])
    det = hf_hub_download("cstr/dbnet-ic15-GGUF", "dbnet-ic15-f16.gguf",
                          revision="980de5fa2523c5b8257fca82f51a5b5de13c9716")
    files = {q: hf_hub_download("cstr/trocr-small-printed-GGUF", f"trocr-small-printed-{q}.gguf", revision=PIN)
             for q in ["f16", "q8_0", "q4_k"]}
    files["protected"] = TMP / "trocr-small-printed-protected-q4_k.gguf"
    sp.check_call(["build/crispembed-quantize", files["f16"], files["protected"], "q4_k", "--tensor-type", "enc.*=f16"])
    report["pipeline"] = {}
    for q, model in files.items():
        for mode in ["default", "pillow"]:
            key = q + "-" + mode
            results = report["rows"][key] = []
            for i, (path, gold) in enumerate(inputs):
                env = dict(os.environ, CRISPEMBED_TROCR_PILLOW=str(int(mode == "pillow")),
                           CRISPEMBED_DEBUG_ALLOW_OCR_Q4="1")
                if i == 0:
                    env["MATH_OCR_DIFF_REF"] = str(OUT / "trocr.gguf")
                r = sp.run(["build/crispembed", "-m", model, "--ocr", path, "-t", "4"],
                           env=env, text=True, capture_output=True, timeout=100)
                if i == 0:
                    (OUT / f"{key}.log").write_text(r.stderr)
                results.append(dict(rc=r.returncode, **score(r.stdout.strip(), gold, texts[i])))
            (OUT / "lines.json").write_text(json.dumps(report, indent=1))
        for override in ("0", "1"):
            for sample in ["fox.png", "cc0/commons_example_receipt.png", "cc0/simple_form.png"]:
                image = Path("tests/regression/images") / sample
                r = sp.run(["build/crispembed", "--ocr-pipeline", image, "--ocr-engine", "dbnet_trocr",
                            "--ocr-det", det, "--ocr-rec", model, "--json", "-t", "4"], text=True,
                           env=dict(os.environ, CRISPEMBED_DEBUG_ALLOW_OCR_Q4=override), capture_output=True, timeout=240)
                data = json.loads(r.stdout) if r.stdout.strip().startswith("{") else {}
                report["pipeline"][f"{q}-{override}-{image.stem}"] = dict(
                    rc=r.returncode, refused="refusing TrOCR" in r.stderr,
                    length=len(data.get("full_text", "")), regions=data.get("n_regions"))
            (OUT / "lines.json").write_text(json.dumps(report, indent=1))
    assert all(not x.get("rc") for arm in report["rows"].values() for x in arm)
    for key, row in report["pipeline"].items():
        if key.startswith(("q4_k-0-", "protected-0-")):
            assert row["refused"] and row["rc"] != 0 and row["regions"] is None, (key, row)
        else:
            assert row["rc"] == 0 and row["regions"] is not None, (key, row)


if __name__ == "__main__":
    main()
