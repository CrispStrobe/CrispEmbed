"""Hosted CPU CLI smoke. Render REV and ALIASES in a private script copy."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

REV = "5844a5e6de3f99cda93fdbbfdf2c30c8c274ec1e"
ALIASES = "internvl2-2b internvl2-2b-f16 paddleocr-vl unlimited-ocr2-q8_0-experimental"
ROOT = Path("/tmp/ocr-cli")
OUT = Path("/kaggle/working/registry.json")


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1")
    sp.check_call(["git", "init", "-q", ROOT])
    os.chdir(ROOT)
    sp.check_call(["git", "fetch", "--depth=1", "https://github.com/CrispStrobe/CrispEmbed.git", REV])
    sp.check_call(["git", "checkout", "-q", "FETCH_HEAD"])
    sys.path.insert(0, str(ROOT))
    import kaggle_harness as h
    h.init_progress()
    with h.build_heartbeat("build"):
        sp.check_call(["git", "submodule", "update", "--init", "--depth=1", "ggml"])
        h.install_build_toolchain()
        sp.check_call(["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release",
                       "-DGGML_CUDA=OFF", "-DGGML_VULKAN=OFF", *h.cache_and_link_flags()])
        sp.check_call(["cmake", "--build", "build", "-j4", "--target", "crispembed-cli"])
    os.environ.update(LD_LIBRARY_PATH=str(ROOT / "build"), CRISPEMBED_UNLIMITED_OCR2="1",
                      CRISPEMBED_GRANITE_OCR_BENCH="1")
    source = re.sub(r'"\s+"', '', Path("examples/cli/model_mgr.cpp").read_text())
    pins = dict(re.findall(r'\{ "(https://[^"]+)",\s*"([a-f0-9]{64})" \}', Path("examples/cli/model_hashes.h").read_text()))
    cli = "build/crispembed"
    listing = sp.run([cli, "--list-models"], capture_output=True, text=True, check=True)
    results = {}
    for alias in ALIASES.split():
        h.step(alias)
        match = re.findall(r'\{\s*"' + re.escape(alias) + r'",\s*"([^"]+)",\s*"([^"]+)"', source)
        assert len(match) == 1 and alias in listing.stdout + listing.stderr
        file, url = match[0]
        assert url.endswith("/" + file) and url in pins
        with tempfile.TemporaryDirectory(dir=ROOT) as folder, h.build_heartbeat(alias):
            env = dict(os.environ, CRISPEMBED_CACHE_DIR=folder)
            cmd = [cli, "-m", alias, "--ocr", "tests/regression/images/fox.png", "--ocr-max-tokens", "80", "-t", "4"]
            p = sp.run(cmd + ["--auto-download"], env=env, text=True, capture_output=True, timeout=1150)
            model = Path(folder) / file
            row = results[alias] = dict(file=file, url=url, rc=p.returncode, downloaded=model.exists(),
                                       output=p.stdout.strip(), grid="grid=" in p.stderr,
                                       chat="internvl2_5 prompt" in p.stderr)
            if model.exists():
                with model.open("rb") as stream:
                    row["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
                row["pin_match"] = row["sha256"] == pins[url]
                if not p.returncode and row["pin_match"] and row["output"]:
                    repeat = sp.run(cmd + ["--offline"], env=env, capture_output=True, text=True, timeout=1000)
                    row["offline_identical"] = repeat.returncode == 0 and repeat.stdout == p.stdout
            if not row.get("offline_identical"):
                print(re.sub(r"https?://\S+", "URL", p.stderr[-500:]), flush=True)
            print(alias, p.returncode, row.get("offline_identical"), flush=True)
            OUT.write_text(json.dumps(dict(commit=REV, results=results), indent=1) + "\n")
    assert all(r.get("offline_identical") for r in results.values())


if __name__ == "__main__":
    main()
