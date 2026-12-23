"""Separate DBNet pixel coverage from TrOCR transcription on low-resolution fixtures."""
import json
import os
from pathlib import Path
import re
import subprocess as sp
from huggingface_hub import hf_hub_download
from rapidfuzz.distance import Levenshtein

OUT = Path(os.environ["HEAVY_OUT"])
ROOT = Path("tests/regression/images")
DET = "980de5fa2523c5b8257fca82f51a5b5de13c9716"
REC = "6336865663c9068c3dae952dd514f30fd76d99b1"


def main():
    det = hf_hub_download("cstr/dbnet-ic15-GGUF", "dbnet-ic15-f16.gguf", revision=DET)
    rec = hf_hub_download("cstr/trocr-small-printed-GGUF", "trocr-small-printed-f16.gguf", revision=REC)
    sp.check_call(["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release"])
    sp.check_call(["cmake", "--build", "build", "-j4", "--target", "test-ocr-detect", "crispembed-cli",
                   "test-granite-anyres", "test-ocr-orchestrator", "test-ocr-pipeline-pool"])
    for target in ("test-granite-anyres", "test-ocr-orchestrator", "test-ocr-pipeline-pool"):
        with (OUT / f"{target}.log").open("w") as log:
            sp.check_call(["build/" + target], stdout=log, stderr=sp.STDOUT)
    records = json.loads((ROOT / "cc0/ground_truth.json").read_bytes())["records"]
    cases = {"cc0/" + r["file"]: r["text"] for r in records
             if r["file"] in ("simple_form.png", "commons_example_receipt.png")}
    cases["fox.png"] = "The quick brown fox jumps over the lazy dog. 12345"
    result = dict(det=DET, rec=REC, cases={})
    for path, gold in cases.items():
        rows = result["cases"][path] = {}
        gold = " ".join(gold.split())
        for limit in ("1", "1.5", "2", "0"):
            env = dict(os.environ, CRISPEMBED_OCR_DET_MAX_UPSCALE=limit)
            image = ROOT / path
            run = sp.run(["build/test-ocr-detect", det, image], text=True, capture_output=True,
                         check=True, timeout=180, env=env)
            (OUT / f"{image.stem}-{limit}.log").write_text(run.stdout)
            prob = re.search(r"range \[.+?, (.+?)\], (\d+) pixels", run.stdout)
            n = int(re.search(r"Detected (\d+)", run.stdout)[1])
            p = sp.run(["build/crispembed", "--ocr-pipeline", image, "--ocr-engine", "dbnet_trocr",
                        "--ocr-det", det, "--ocr-rec", rec, "--json", "-t", "4"],
                       text=True, capture_output=True, check=True, timeout=420, env=env)
            data = json.loads(p.stdout)
            actual = " ".join(data["full_text"].split())
            rows[limit] = dict(boxes=n, peak=float(prob[1]), above=int(prob[2]), regions=data["n_regions"],
                               chars=len(actual), gold=len(gold),
                               edits=Levenshtein.distance(gold, actual) if actual else None,
                               folded=Levenshtein.distance(gold.casefold(), actual.casefold()) if actual else None)
            print(path, limit, rows[limit], flush=True)
            (OUT / "dbnet.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
