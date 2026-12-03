#!/usr/bin/env python3
"""Run the opt-in PP-OCRv6 full graph against regenerated gold archives.

The large GGUFs and gold archives live in the external model cache, so this
lane is intentionally opt-in for CI and local artifact-equipped machines.
"""

from __future__ import annotations

import argparse
import hashlib
import tempfile
import os
import re
import subprocess
import sys
from pathlib import Path


FIXTURES = {
    "tiny": {
        # New declared source reference with the official [2,1] strides.
        # The former 16-tensor Arabic archive stays historical; it cannot
        # qualify the corrected tiny graph or its long-line decoding.
        "long-line": ("tests/regression/images/ppocrv6_tiny_long_line.png", "PP-OCRv6_tiny_rec-long-line-ref-20261203.gguf"),
    },
    "small": {
        "arabic": ("tests/regression/images/cc0/arabic_printed_line.png", "PP-OCRv6_small_rec-arabic-ref-regenerated.gguf"),
        "receipt": ("tests/regression/images/cc0/receipt_example.png", "PP-OCRv6_small_rec-receipt-ref-regenerated.gguf"),
        "german": ("tests/regression/images/cc0/german_official_document.jpg", "PP-OCRv6_small_rec-german-ref-regenerated.gguf"),
    },
    "medium": {
        "fox": ("tests/regression/images/fox.png", "PP-OCRv6_medium_rec-fox-ref-regenerated.gguf"),
    },
}


TINY_MODEL_SHA256 = "68d4d3fca67b8b90d085baf4ba04a31332f8938360c8bd261355384bf3cdda04"
TINY_REFERENCE_SHA256 = "d18093b9dbafc8101f4c98d3a45ad6dfbc4d3e9c4c673b54693f1cbfa7021a25"
TINY_IMAGE_SHA256 = "ddeeae4067877a79a1c4eb3f860c6184c3619c89aaaa5f368a8f76c9433c4423"
TINY_EXPECTED = "Die nächste Sitzung beginnt am Donnerstag um neun Uhr."


def tiny_graph_gold(exe: Path, model: Path, image: str, reference: Path, backend: str) -> int:
    """Require the real accepted tiny graph, rather than a scalar fallback.

    This uses the excluded capture driver because production's accepted tiny
    logits path returns before legacy diff reporting. No product hook changes.
    """
    if backend != "cpu":
        print("tiny graph gold: this frozen reader is CPU-only; Metal needs its own declared proof", file=sys.stderr)
        return 2
    import numpy as np
    import gguf

    for path, digest in ((model, TINY_MODEL_SHA256), (reference, TINY_REFERENCE_SHA256),
                         (Path(image), TINY_IMAGE_SHA256)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            print("tiny graph gold: immutable input differs: " + str(path), file=sys.stderr)
            return 1
    archive = gguf.GGUFReader(str(reference))
    tensors = {t.name: t for t in archive.tensors}
    if "ppocrv6.logits" not in tensors:
        print("tiny graph gold: complete logits reference missing", file=sys.stderr)
        return 1
    expected = np.asarray(tensors["ppocrv6.logits"].data, dtype=np.float32).reshape(-1)
    env = dict(os.environ, PPOCRV6_REF=str(reference), CRISPEMBED_PPOCRV6_GRAPH="1",
               CRISPEMBED_PPOCRV6_BATCH_GRAPH="1", CRISPEMBED_PPOCRV6_GRAPH_ACCEPT="1",
               CRISPEMBED_PPOCRV6_GRAPH_DEBUG="1", CRISPEMBED_PPOCRV6_WIDTH_BUCKET="0")
    if backend == "cpu":
        env["CRISPEMBED_PPOCRV6_FORCE_CPU"] = "1"
    with tempfile.TemporaryDirectory(prefix="ppocrv6-tiny-gold-") as folder:
        env["CRISPEMBED_DIFF_DUMP_DIR"] = folder
        proc = subprocess.run([str(exe), "line", str(model), image], env=env, text=True, capture_output=True)
        output = proc.stdout + proc.stderr
        actual_path = Path(folder) / "ppocrv6.logits.f32"
        graph = re.search(r"\[ppocrv6-graph-decode\] tokens=(\d+) classes=(\d+)", output)
        encoded = re.findall(r"^TEXT ([0-9a-f]*)$", proc.stdout, re.MULTILINE)
        if proc.returncode or not graph or not actual_path.is_file() or len(encoded) != 1:
            print("tiny graph gold: accepted graph/logits/decoded proof missing\n" + output, file=sys.stderr)
            return 1
        text = bytes.fromhex(encoded[0]).decode("utf-8", errors="strict")
        actual = np.fromfile(actual_path, dtype="<f4")
        if actual.shape != expected.shape or actual.size != int(graph[1]) * int(graph[2]) or not np.isfinite(actual).all():
            print("tiny graph gold: incomplete or nonfinite logits", file=sys.stderr)
            return 1
        a, b = actual.astype(np.float64), expected.astype(np.float64)
        cosine = float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-30))
        maximum = float(np.max(np.abs(a-b)))
        print(f"{backend} tiny long-line: accepted_graph=1 logits_cos={cosine:.9f} max_abs={maximum:.9g} text={text}")
        if cosine < 0.9999 or text != TINY_EXPECTED:
            print("tiny graph gold: unchanged logits budget or exact decoded gate failed", file=sys.stderr)
            return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", type=Path, default=Path("build"))
    ap.add_argument("--model-dir", type=Path, default=Path("/Volumes/backups/ai/crispembed-gguf"))
    ap.add_argument("--ref-dir", type=Path, default=Path("/Volumes/backups/ai/crispembed-gguf"))
    ap.add_argument("--backend", choices=("cpu", "metal"), default="cpu")
    ap.add_argument("--variants", nargs="+", choices=tuple(FIXTURES), default=["small"],
                    help="recognizer tiers to validate (default: small)")
    ap.add_argument("--require", action="store_true", help="fail instead of skipping when artifacts are absent")
    args = ap.parse_args()

    exe = args.build_dir / ("test-ppocrv6-rec" if args.backend == "cpu" else "test-ppocrv6-rec")
    tiny_exe = args.build_dir / "ppocrv6-qualification-observed"
    missing = []
    if any(v != "tiny" for v in args.variants) and not exe.exists():
        missing.append(exe)
    if "tiny" in args.variants and not tiny_exe.exists():
        missing.append(tiny_exe)
    selected = {}
    for variant in args.variants:
        model = args.model_dir / f"PP-OCRv6_{variant}_rec-f32.gguf"
        if not model.exists():
            missing.append(model)
        selected[variant] = []
        for name, (image, reference) in FIXTURES[variant].items():
            ref = args.ref_dir / reference
            if not ref.exists():
                missing.append(ref)
            if not Path(image).exists():
                missing.append(Path(image))
            selected[variant].append((name, image, ref, model))
    if missing:
        message = "PP-OCRv6 graph gold lane skipped; missing: " + ", ".join(str(p) for p in missing)
        if args.require:
            print(message, file=sys.stderr)
            return 2
        print(message)
        return 0

    threshold = 0.9999
    for variant in args.variants:
        for name, image, ref, model in selected[variant]:
            if variant == "tiny":
                result = tiny_graph_gold(tiny_exe, model, image, ref, args.backend)
                if result:
                    return result
                continue
            env = os.environ.copy()
            env.update(
                PPOCRV6_REF=str(ref),
                CRISPEMBED_PPOCRV6_GRAPH="1",
                CRISPEMBED_PPOCRV6_SVTR_GRAPH="1",
                CRISPEMBED_PPOCRV6_SVTR_DECODER_GRAPH="1",
            )
            if args.backend == "cpu":
                env["CRISPEMBED_PPOCRV6_FORCE_CPU"] = "1"
            result = subprocess.run(
                [str(exe), str(model), image], env=env, text=True, capture_output=True, check=False
            )
            output = result.stdout + result.stderr
            match = re.findall(r"logits cos=([0-9.]+)", output)
            texts = re.findall(r"^text=(.*)$", output, re.MULTILINE)
            if result.returncode != 0 or not match or not texts:
                print(f"{args.backend} {variant} {name}: FAILED to run/decode\n{output}", file=sys.stderr)
                return 1
            cosine = float(match[-1])
            print(f"{args.backend} {variant} {name}: logits_cos={cosine:.6f} text={texts[-1]}")
            if cosine < threshold:
                print(f"{args.backend} {variant} {name}: cosine {cosine:.6f} < {threshold:.4f}", file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
