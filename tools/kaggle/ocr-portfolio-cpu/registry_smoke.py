"""Hosted CPU CLI smoke. Render REV and ALIASES in a private script copy."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

REV = "6ae273a11b15d2874d7d30bb9d88eeab36606816"
ALIASES = "granite-vision granite-vision-q4k internvl2-2b-q4k"
ROOT = Path("/tmp/ocr-cli")
OUT = Path("/kaggle/working/registry.json")


def check_results(results):
    """Check visible text separately from download and offline reproducibility."""
    assert results
    for alias, row in results.items():
        assert row.get("pin_match") and row.get("offline_identical"), alias
        text = row["output"]
        if alias.startswith("granite-vision"):
            assert row["grid"], alias
            doc = re.fullmatch(r"<doc>(.*)</doc>", text, re.DOTALL)
            if doc:
                text = doc[1]
            text = " ".join(text.split())
        elif alias.startswith("internvl2-2b"):
            assert row["chat"], alias
        elif alias == "unlimited-ocr2-q8_0-experimental":
            block = re.fullmatch(r"<PAGE><BLOCK>text\[\d+, \d+, \d+, \d+\]<FORK>(.*)", text)
            assert block, alias
            text = block[1]
        assert text == "The quick brown fox jumps over the lazy dog. 12345", (alias, text)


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
    check_results(results)


if __name__ == "__main__":
    main()
