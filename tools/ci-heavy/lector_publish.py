"""Build both quants from the same F16 source. Publish only validated, fixed destinations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
EXPORT = ROOT / "models/convert-qwen35-ocr-to-gguf.py"
PROFILES = runpy.run_path(str(EXPORT))["LECTOR"]
SOURCES = {
    "lector-2b-v1": "7f03b82103f807dcc853bf2e463083620e4ba1679caecb50eea4aad9aebef209",
    "lector-4b-v2": "19193c3664e7b7b963da62625bf74dda224ef6cad2ddf579d9db2aec4f681914",
}
RECIPES = {"f16": [], "q8_0": [], "q4_k": ["v.*=q8_0", "l.embed_tokens.weight=q4_k"]}
TEXT = "In principio erat Verbum."


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def destination(name):
    if name not in SOURCES:
        raise ValueError("Unexpected checkpoint")
    return "cstr/" + name + "-GGUF"


def command(quantizer, directory, name, kind):
    if kind not in ("q8_0", "q4_k"):
        raise ValueError("Invalid quantization")
    args = [quantizer, directory / f"{name}-f16.gguf", directory / f"{name}-{kind}.gguf", kind]
    for rule in RECIPES[kind]:
        args.extend(["--tensor-type", rule])
    return args


def inventory(path):
    import gguf
    reader = gguf.GGUFReader(str(path))
    return {t.name: (t.shape.tolist(), t.tensor_type.name) for t in reader.tensors}


def check_types(base, candidate, kind):
    if set(candidate) != set(base):
        raise ValueError("Tensor inventory changed")
    for key, (shape, dtype) in candidate.items():
        if shape != base[key][0]:
            raise ValueError(f"Shape changed for {key}")
        if key in {"v.merger.linear_fc1.weight", "v.merger.linear_fc2.weight", "v.patch_embed.proj.weight"}:
            # The quantizer copies the host-side merger and patch projections verbatim.
            expected = "F16"
        elif len(shape) != 2:
            expected = base[key][1]
        elif key.startswith("v."):
            expected = "Q8_0"
        else:
            expected = kind.upper()
        if dtype != expected:
            raise ValueError(f"{key} is {dtype}, expected {expected}")


def fixture(path):
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new("RGB", (512, 512), "white")
    font = ImageFont.truetype("DejaVuSerif.ttf", 29)
    ImageDraw.Draw(image).text((55, 190), TEXT, fill="black", font=font)
    image.save(path)


def prepare(name, root, quantizer, library):
    from huggingface_hub import snapshot_download
    revision = PROFILES[name][0]
    upstream = "julioalonzom/" + name
    src = root / "source"
    out = root / "publish"
    out.mkdir(parents=True, exist_ok=False)
    snapshot_download(upstream, revision=revision, local_dir=src, token=False,
                      allow_patterns=["*.json", "*.jinja", "prompt.txt", "model.safetensors",
                                      "README.md", "LICENSE*", "NOTICE*"])
    if sha(src / "model.safetensors") != SOURCES[name]:
        raise ValueError("Upstream checkpoint hash mismatch")
    card = (src / "README.md").read_text()
    if not re.search(r"^license:\s*apache-2\.0\s*$", card, re.M | re.I):
        raise ValueError("Review upstream license")
    shutil.copyfile(src / "README.md", out / "UPSTREAM.md")
    shutil.copyfile("/usr/share/common-licenses/Apache-2.0", out / "LICENSE")
    for item in src.iterdir():
        if item.name.startswith(("LICENSE", "NOTICE")):
            shutil.copyfile(item, out / ("UPSTREAM-" + item.name))
    baseline = out / f"{name}-f16.gguf"
    subprocess.run([sys.executable, EXPORT, "--model", upstream, "--profile", name, "--revision", revision,
                    "--local-dir", src, "--output", baseline], check=True)
    base = inventory(baseline)
    fixture(root / "page.png")
    report = dict(profile=name, upstream=upstream, revision=revision, source_sha256=SOURCES[name],
                  destination=destination(name), quantizer_sha256=sha(quantizer),
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  fixture_sha256=sha(root / "page.png"), files={})
    # Generate both before testing so a failed decode retains both diagnostics.
    for kind in ("q8_0", "q4_k"):
        subprocess.run(command(quantizer, out, name, kind), check=True)
    for kind, overrides in RECIPES.items():
        path = out / f"{name}-{kind}.gguf"
        if kind != "f16":
            check_types(base, inventory(path), kind)
        result = subprocess.check_output([sys.executable, ROOT / "tools/historical_ocr.py", root / "page.png",
                                          "--model", f"{name}={path}", "--lib", library], text=True)
        record = json.loads(result.splitlines()[-1])["readings"][0]
        report["files"][kind] = dict(filename=path.name, bytes=path.stat().st_size, sha256=sha(path),
                                     overrides=overrides, reading=record)
        write(root / "audit.json", report)
    validate(name, report, out)
    write(out / "manifest.json", report)
    (out / "README.md").write_text(f"""---
license: apache-2.0
base_model: {upstream}
language: [la]
tags: [ocr, gguf, crispembed, historical-documents]
---
# {name} for CrispEmbed

Experimental conversion of [{upstream}](https://huggingface.co/{upstream}/tree/{revision}).
Original weights and prompt by julioalonzom. See UPSTREAM.md for provenance and limitations.
CrispEmbed converted BF16 to mixed F16/F32 and applied crispembed-quantize independently
for Q8_0 and Q4_K. Q4_K retains Q8_0 vision blocks. Both quants retain F16 patch and merger projections.

Use [CrispEmbed](https://github.com/CrispStrobe/CrispEmbed/tree/{report['commit']})
engine lector with the fixed built-in prompt. Set CRISPEMBED_QWEN35_OCR=1,
CRISPEMBED_LECTOR_OCR=1 and CRISPEMBED_QWEN35_QUANT=1. These files require the
CrispEmbed qwen35_ocr format. They are incompatible with llama.cpp.
Native limits are 4096 vision patches and 4096 total tokens. Only a synthetic
Latin smoke test is reported in manifest.json. No historical accuracy or
manuscript qualification is implied. Check notes and abbreviated forms against scans.
""")


def validate(name, report, out):
    if (report["destination"] != destination(name) or report["profile"] != name or
            report["revision"] != PROFILES[name][0] or report["source_sha256"] != SOURCES[name] or
            set(report["files"]) != set(RECIPES)):
        raise ValueError("Unexpected publication identity or variant set")
    for kind, row in report["files"].items():
        if row["filename"] != f"{name}-{kind}.gguf" or row["overrides"] != RECIPES[kind]:
            raise ValueError("Unexpected recipe")
        path = out / row["filename"]
        if path.is_symlink() or path.stat().st_size != row["bytes"] or sha(path) != row["sha256"]:
            raise ValueError("Artifact changed")
        reading = row["reading"]
        if reading["stop"] != "eos" or reading["raw"].strip() != TEXT:
            raise ValueError(f"{kind} failed Latin smoke test")


def publish(name, root):
    from huggingface_hub import HfApi, hf_hub_download
    out = root / "publish"
    repo = destination(name)
    report = json.loads((out / "manifest.json").read_text())
    validate(name, report, out)
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo, repo_type="model", exist_ok=True, private=False)
    info = api.model_info(repo)
    if info.private or not info.sha or any(f.rfilename != ".gitattributes" for f in info.siblings):
        raise ValueError("Expected an empty public destination, refusing to replace existing artifacts")
    files = [r["filename"] for r in report["files"].values()] + [
        "README.md", "manifest.json", "LICENSE", "UPSTREAM.md", f"{name}-f16.gguf.manifest.json"]
    files.extend(p.name for p in out.glob("UPSTREAM-*"))
    if any((out / f).is_symlink() or not (out / f).is_file() for f in files):
        raise ValueError("Missing or linked publication file")
    commit = api.upload_folder(repo_id=repo, folder_path=out, allow_patterns=files,
                               parent_commit=info.sha, commit_message="Publish experimental CrispEmbed F16, Q8_0 and Q4_K")
    if not re.fullmatch("[0-9a-f]{40}", commit.oid):
        raise ValueError("Expected immutable revision")
    write(root / "upload.json", dict(repo=repo, revision=commit.oid))
    for f in files:
        with tempfile.TemporaryDirectory(dir=root) as cache:
            path = hf_hub_download(repo, f, revision=commit.oid, token=False, cache_dir=cache, force_download=True)
            if sha(Path(path)) != sha(out / f):
                raise ValueError(f"Readback mismatch for {f}")
    report["hub_revision"] = commit.oid
    write(root / "verified.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prepare", "publish"])
    parser.add_argument("profile", choices=SOURCES)
    parser.add_argument("work", type=Path)
    parser.add_argument("--quantizer", type=Path)
    parser.add_argument("--library", type=Path)
    args = parser.parse_args()
    if args.step == "prepare":
        prepare(args.profile, args.work, args.quantizer.resolve(), args.library.resolve())
    else:
        publish(args.profile, args.work)
