"""Rebake Flova and SMT-GrandStaff, then compare public weight variants on CPU."""
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import traceback
import gguf
from huggingface_hub import hf_hub_download, snapshot_download

OUT = Path(os.environ["HEAVY_OUT"])
WORK = Path(os.environ["HEAVY_SCRATCH"])
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
SMT = "e49345abccc77d3b030b84fcdec7387204563736"
SPECS = {
    "flova": ("Flova/omr_transformer", "393ab4fd0583dd0e30f161de41c353a48cb5fd10",
              "cstr/flova-omr-GGUF", "ad76c85964cc38d376d328de66835dcf1e626469",
              "flova", ["f32", "q8_0", "q4_k"]),
    "smt": ("antoniorv6/smt-grandstaff", "2eb5a45c29d63bdf063cd0427175f57675e7da9e",
            "cstr/smt-grandstaff-GGUF", "8e1595591659aa03cf1e71aab5aa03e8f3fccd7e",
            "smt-grandstaff", ["f32", "q8_0"]),
}


def controls(name, full, quant):
    """Promote real source tensors only. Keep the remaining quantized bytes intact."""
    import re
    patterns = {
        "flova": {"late": r"enc\.stage[23]\.", "early": r"enc\.stage[01]\.",
                  "stage2": r"enc\.stage2\.", "stage3": r"enc\.stage3\.",
                  "encoder": r"enc\.", "attention": r"enc\..*\.attn\.",
                  "ffn": r"enc\..*\.ffn\."},
        "smt": {"encoder": r"encoder\.", "embedding": r"decoder\.embedding\.",
                "block0": r"decoder\.decoder\.layers\.0\.", "attention": r"decoder\..*attention\.",
                "decoder": r"decoder\.decoder\.", "image-embed": r"encoder\.|decoder\.embedding\.",
                "except-head": r"(?!decoder\.out_layer\.)"},
    }
    source = {t.name: t for t in gguf.GGUFReader(full).tensors}
    reader = gguf.GGUFReader(quant)
    for group, pattern in patterns[name].items():
        target = WORK / f"{name}-control.gguf"
        writer = gguf.GGUFWriter(target, arch=reader.fields["general.architecture"].contents())
        for field in reader.fields.values():
            if field.name.startswith("GGUF.") or field.name == "general.architecture":
                continue
            kind = field.types[0]
            sub = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
            writer.add_key_value(field.name, field.contents(), kind, sub_type=sub)
        replaced = []
        for t in reader.tensors:
            if re.match(pattern, t.name) and t.tensor_type != source[t.name].tensor_type:
                replaced.append(t.name)
                t = source[t.name]
            writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        if replaced:
            yield group, target, replaced


def replay(name):
    source, revision, repo, pin, prefix, variants = SPECS[name]
    spec = next(e for e in json.loads(Path("tests/regression/manifest.json").read_bytes())["models"]
                if e["name"] == name)
    dest = snapshot_download(source, revision=revision, ignore_patterns=["*.png", "*.md"])
    ref = OUT / f"{name}-ref.gguf"
    cmd = [sys.executable, f"tools/dump_{name}_reference.py", "--image", spec["sample"], "--output", ref]
    if name == "smt":
        tree = WORK / "smt"
        for path in ["smt_model/modeling_smt.py", "smt_model/configuration_smt.py",
                     "data_augmentation/data_augmentation.py", "data_augmentation/transforms_custom.py"]:
            import urllib.request
            (tree / path).parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(f"https://raw.githubusercontent.com/antoniorv6/SMT-plusplus/{SMT}/{path}",
                                        timeout=60) as response:
                (tree / path).write_bytes(response.read())
        cmd += ["--model-dir", dest, "--smt-repo", tree]
    else:
        cmd += ["--repo", dest]
    env = dict(USE_TF="0", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", HF_HUB_OFFLINE="1",
               PATH=os.environ["PATH"], HOME=str(WORK))
    proc = sp.run(cmd, stdout=sp.PIPE, stderr=sp.STDOUT, text=True, timeout=600, env=env)
    (OUT / f"{name}-bake.log").write_text(proc.stdout)
    if proc.returncode or "WARNING missing" in proc.stdout or "WARNING unexpected" in proc.stdout:
        raise RuntimeError(proc.stdout[-1500:])
    summary = dict(source=revision, weights=pin, sha256=hashlib.sha256(ref.read_bytes()).hexdigest(),
                   tensors=[t.name for t in gguf.GGUFReader(str(ref)).tensors], results={})
    def cases():
        paths = {}
        for quant in variants:
            paths[quant] = hf_hub_download(repo, f"{prefix}-{quant}.gguf", revision=pin)
            yield quant, paths[quant], []
        if "--controls" in sys.argv:
            yield from controls(name, paths["f32"], paths["q8_0"])

    for quant, weights, promoted in cases():
        case = f"{prefix}-{quant}"
        diff = sp.run([f"build/test-{name}-diff", weights, ref], capture_output=True, timeout=600)
        (OUT / f"{case}.log").write_bytes(diff.stdout + diff.stderr)
        cli = sp.run(["build/crispembed", "-m", weights, "--ocr", spec["sample"], "-t", "4"],
                     capture_output=True, text=True, timeout=600)
        summary["results"][case] = dict(promoted=promoted, size=Path(weights).stat().st_size,
                                        diff=diff.returncode, cli=cli.returncode, text=cli.stdout.strip(),
                                        exact_manifest=cli.stdout.strip() == spec["expected_text"].strip())
        (OUT / f"{name}.json").write_text(json.dumps(summary, indent=1))
    return all(not r["diff"] and not r["cli"] and r["exact_manifest"]
               for r in summary["results"].values())


if __name__ == "__main__":
    sp.check_call(["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release",
                   "-DGGML_NATIVE=OFF", "-DCRISPEMBED_NATIVE=OFF"])
    sp.check_call(["cmake", "--build", "build", "-j4", "--target",
                   "crispembed-cli", "test-flova-diff", "test-smt-diff"])
    ok = True
    for name in SPECS:
        try:
            ok &= replay(name)
        except Exception:
            traceback.print_exc()
            ok = False
    sys.exit(0 if ok else 1)
