"""Run PP-OCRv6 Tiny on the original long-line activation fixture (CPU, CUDA or Vulkan)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from run_one import DEFAULT_MANIFEST, REPO_ROOT, find_model, load_manifest, parse_diff_stdout

MODEL = "68d4d3fca67b8b90d085baf4ba04a31332f8938360c8bd261355384bf3cdda04"
REFERENCE = "d18093b9dbafc8101f4c98d3a45ad6dfbc4d3e9c4c673b54693f1cbfa7021a25"
IMAGE = "ddeeae4067877a79a1c4eb3f860c6184c3619c89aaaa5f368a8f76c9433c4423"
TAPS = {"ppocrv6.input", "staged-input", "backbone raw-as-ppocrv6.stage4",
        "backbone as ppocrv6.stage4", "head_act1 as ppocrv6.head_conv1", "head_act2 as ppocrv6.head_input"}
TAPS.update(f"{s} as ppocrv6.{s}" for s in ("stem1_pre", "stem1", "stem2", "stage1", "stage2", "stage3", "stage4"))


def validate(log, text, expected, backend):
    name = {"cuda": "CUDA", "vulkan": "Vulkan", "cpu": "CPU"}[backend]
    if not re.search(r"persistent GGML graph ready \(" + name + r"\d*, logits, 6906x106x1\)", log):
        raise ValueError("Missing requested recognizer graph")
    stages = parse_diff_stdout(log)
    missing = TAPS.difference(stages)
    if missing:
        raise ValueError(f"Missing taps: {sorted(missing)}")
    if min(stages.values()) < 0.999 or re.search(r"\[ppocrv6-(?:graph-)?diff\].*\bFAIL\b", log):
        raise ValueError("Activation mismatch")
    if text.strip() != expected:
        raise ValueError("Decoded long line differs")
    return stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--backend", choices=("cpu", "cuda", "vulkan"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    entry = find_model(load_manifest(DEFAULT_MANIFEST), "ppocrv6-tiny-long-line")
    image = REPO_ROOT / entry["sample"]
    for path, digest in ((args.model, MODEL), (args.reference, REFERENCE), (image, IMAGE)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected input: {path.name}")
    env = {k: v for k, v in os.environ.items() if not k.startswith("CRISPEMBED_PPOCRV6_")}
    env.update(PPOCRV6_REF=str(args.reference.resolve()), CRISPEMBED_PPOCRV6_WIDTH_BUCKET="0",
               CRISPEMBED_PPOCRV6_GRAPH="1", CRISPEMBED_PPOCRV6_GRAPH_ACCEPT="1",
               CRISPEMBED_PPOCRV6_GRAPH_DEBUG="1", CRISPEMBED_PPOCRV6_BATCH_GRAPH="1",
               CRISPEMBED_PPOCRV6_ONESHOT_GPU="1" if args.backend != "cpu" else "0")
    args.out.mkdir(parents=True, exist_ok=False)
    cmd = [args.cli.resolve(), "--gpu-backend", args.backend, "-t", "2", "-m", args.model.resolve(), "--ocr", image]
    with (args.out / "stdout").open("wb") as out, (args.out / "stderr").open("wb") as err:
        subprocess.run(cmd, stdout=out, stderr=err, env=env, timeout=120, check=True)
    log = (args.out / "stderr").read_text(encoding="utf-8", errors="replace")
    text = (args.out / "stdout").read_text(encoding="utf-8-sig")
    stages = validate(log, text, entry["expected_text"], args.backend)
    report = {"backend": args.backend, "cli_sha256": hashlib.sha256(args.cli.read_bytes()).hexdigest(),
              "model_sha256": MODEL, "reference_sha256": REFERENCE, "image_sha256": IMAGE,
              "text": text.strip(), "stage_cosines": stages}
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{args.backend}: {len(stages)} stages, minimum {min(stages.values()):.6f}, exact decode")


if __name__ == "__main__":
    main()
