"""Kaggle CPU only. Render the account in metadata outside the checkout."""
import collections
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import time

REV = "ec113deee749fb13a35f8542ab57fbb0e919edff"
CASES = """
parseq tesseract-lstm tesseract-lstm-deu ppocrv6-tiny-long-line ppocrv6-tiny
ppocrv6-small ppocrv6-medium got-ocr2 bttr hmer posformer ppformulanet mixtex
tromr flova transcoda smoldocling texo-distill bttr-live hmer-live posformer-live
ppformulanet-l-q4-live smt pix2tex texteller glm-ocr internvl2-1b granite-vision
lightonocr paddleocr-vl qwen3vl-2b qwen2vl-3b deepseek-ocr2 deepseek-ocr2-stacked
unlimited-ocr-stacked
""".split()
SCRIPT = Path(__file__).resolve()
OUT = Path("/kaggle/working")
ROOT = Path("/tmp/portfolio")
os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_DISABLE_XET="1",
                  HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DOWNLOAD_TIMEOUT="90",
                  OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")


SHARD = "portfolio"
PROBES = {}


def add(stem, revision, harness, reference, variants, repo=None, weights=None):
    repo = repo or stem + "-crispembed-GGUF"
    for variant in variants.split():
        name = stem + "-" + variant
        PROBES[name] = dict(repo="cstr/" + repo, revision=revision, file=name + ".gguf",
                            reference=reference + ".gguf", target="test-" + harness,
                            weights=weights)


for size, rec, det, ref, suffix in [
    ("tiny", "048985e2a4d59ba3cb3387c7b6580a6e8d11886d", "ea48411f2f3ee9fc72578ddfebec57515a587ed1",
     "ac264907c7a2e24463ba4d166c5ce51db5ac62d2", "fox-top-ref"),
    ("small", "7bcdd84946a8046c40fab8c383b274ca2cdf04d9", "a4d2cee6b6370e6219cbccc41ca8757fd9092145",
     "1d590de7f5809d748e410fdd05bc46f4f225239e", "fox-ref"),
    ("medium", "c67c83efd46f8efc4a0183fc26afbc06b6235ae7", "62f655124d0b0bc71c7379ae598efe7807de1b97",
     "2c2babde13542211e1e5312b8f48c1b38cf43927", "fox-ref-final"),
]:
    base = "PP-OCRv6_" + size
    add(base + "_rec", rec, "ppocrv6-rec", base + "_rec-fox-ref",
        "f32 f16 q8-head", base + "_rec-GGUF")
    add(base + "_det", ref, "ppocrv6-det-diff", "references/" + base + "_det-" + suffix,
        "f16", base + "_det-GGUF", ("cstr/PP-OCRv6-" + size + "-det-GGUF", det))

add("trocr-small-printed", "6336865663c9068c3dae952dd514f30fd76d99b1", "math-ocr-diff",
    "references/trocr-small-printed-encoder-ref", "f32 f16 q8_0 q4_k", "trocr-small-printed-GGUF")
add("got-ocr2", "fcd5c99c58186cf4e24e3345896e5eac12c83fdc", "got-ocr-diff",
    "got-ocr2-ref-full", "f16-r2 q8_0-r2 q4_k q8-q4k-mix")
add("glm-ocr", "0df19adef6735c2b3fb8daa9ef1744e357e35b65", "glm-ocr-diff",
    "glm-ocr-ref-full", "f16 q8_0 q4_k")
add("qari-ocr-2b", "9fde29df98b116289c0bd055d541f26c3799bb33", "qwen2vl-diff",
    "diff-harness-ref/qari-ocr-ref", "q8_0 f16 q4_k", "qari-ocr-crispembed-GGUF")
add("firered-ocr", "6b24bd0aeca967ba886df8ce9557e9ceabffc7fa", "qwen2vl-diff",
    "firered-ocr-ref", "q8_0 f16 q4_k")
add("qwen3-vl-2b", "acb20ce2bc93007925ef5369e69b36441ca551b2", "qwen2vl-diff",
    "qwen3-vl-2b-diff-ref", "q8_0 f16 q4_k", "qwen3-vl-2b-crispembed-gguf")
add("h2ovl-mississippi-2b", "1c620f2ae9bf23b121613b4a350a3a7303834951",
    "internvl2-diff", "h2ovl-mississippi-2b-ref", "q8_0 f16")
add("granite-vision-3.3-2b", "64c137eab189a949d5cb759daec363fc43807938",
    "granite-vision-diff", "granite-vision-ref", "q8_0 f16 q4_k", "granite-vision-crispembed-GGUF")
if SHARD == "precision":
    CASES = list(PROBES)


def precision(name, scratch):
    import gguf
    from huggingface_hub import hf_hub_download
    p = PROBES[name]
    repo, rev = p["repo"], p["revision"]
    ref = hf_hub_download(repo, p["reference"], revision=rev, cache_dir=scratch)
    repo, rev = p["weights"] or (repo, rev)
    weights = hf_hub_download(repo, p["file"], revision=rev, cache_dir=scratch)
    types = {x.name: x.tensor_type.name for x in gguf.GGUFReader(weights).tensors}
    (OUT / (name + ".types.json")).write_text(json.dumps(types))
    cmd = ["build/" + p["target"], weights, ref]
    image = "tests/regression/images/fox.png"
    if p["target"] == "test-ppocrv6-rec":
        os.environ["PPOCRV6_REF"] = ref
        cmd[-1] = image
    elif p["target"] == "test-ppocrv6-det-diff":
        cmd.append(image)
    elif p["target"] == "test-math-ocr-diff":
        os.environ["MATH_OCR_DIFF_REF"] = ref
        enc = next(x for x in gguf.GGUFReader(ref).tensors if x.name == "enc_output")
        cmd[-1] = str(Path(scratch) / "encoder.bin")
        enc.data.astype("float32").tofile(cmd[-1])
    return sp.call(cmd)


def worker(name, scratch):
    if SHARD == "precision":
        return precision(name, scratch)
    import gguf
    sys.path.insert(0, str(ROOT / "tests/regression"))
    import run_one as runner
    entry = runner.find_model(runner.load_manifest(runner.DEFAULT_MANIFEST), name)
    data = {"entry": entry, "revision": REV}
    path = OUT / (name + ".json")

    def save():
        path.write_text(json.dumps(data, indent=1))

    download, ocr, diff = runner.hf_download, runner.run_ocr, runner.run_diff

    def audit(repo, file, *args, **kw):
        model = download(repo, file, *args, **kw)
        if model and file == entry["gguf"]["file"]:
            reader = gguf.GGUFReader(str(model))
            types = {x.name: x.tensor_type.name for x in reader.tensors}
            data["types"] = dict(collections.Counter(types.values()))
            (OUT / (name + ".types.json")).write_text(json.dumps(types))
            save()
        return model

    def decode(*args, **kw):
        text = ocr(*args, **kw)
        data["text"] = text
        expected = entry.get("expected_text")
        if expected is not None:
            data["cer"] = runner.char_error_rate(expected, text)
        save()
        return text

    def compare(*args, **kw):
        run = sp.run

        def record(*a, **k):
            proc = run(*a, **k)
            data["raw_diff"] = proc.stdout + "\n" + proc.stderr[-12000:]
            data["exit"] = proc.returncode
            save()
            return proc

        sp.run = record
        try:
            data["stages"] = diff(*args, **kw)
            save()
            return data["stages"]
        finally:
            sp.run = run

    runner.hf_download, runner.run_ocr, runner.run_diff = audit, decode, compare
    save()
    return runner.regression_for(name, runner.load_manifest(runner.DEFAULT_MANIFEST),
                                 Path(scratch), False)


def main():
    run = sp.check_call
    run(["git", "init", "-q", str(ROOT)])
    os.chdir(ROOT)
    run(["git", "fetch", "--depth=1", "https://github.com/CrispStrobe/CrispEmbed.git", REV])
    run(["git", "checkout", "-q", "FETCH_HEAD"])
    sys.path.insert(0, str(ROOT))
    import kaggle_harness as h
    h.init_progress()
    with h.build_heartbeat("prepare"):
        run(["git", "submodule", "update", "--init", "--depth=1", "ggml"])
        run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub==0.36.0",
             "gguf==0.17.1"])
        h.install_build_toolchain()
    entries = json.loads(Path("tests/regression/manifest.json").read_bytes())["models"]
    targets = {x["diff"]["binary"] for x in entries if x["name"] in CASES and x.get("diff")}
    if SHARD == "precision":
        targets = {PROBES[x]["target"] for x in CASES}
    else:
        assert set(CASES) <= {x["name"] for x in entries}
    with h.build_heartbeat("build"):
        run(["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release",
             "-DGGML_CUDA=OFF", "-DGGML_VULKAN=OFF", *h.cache_and_link_flags()])
        run(["cmake", "--build", "build", "-j", str(min(4, len(os.sched_getaffinity(0)))),
             "--target", "crispembed-cli", *sorted(targets)])
    os.environ["LD_LIBRARY_PATH"] = str(ROOT / "build")
    for name in CASES:
        start = time.monotonic()
        h.step(name)
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, h.build_heartbeat(name):
            with (OUT / (name + ".log")).open("w") as log:
                proc = sp.Popen([sys.executable, str(SCRIPT), name, tmp],
                                stdout=log, stderr=sp.STDOUT, start_new_session=True)
                try:
                    code = proc.wait(timeout=1200)
                except sp.TimeoutExpired:
                    os.killpg(proc.pid, 9)
                    proc.wait()
                    code = 124
            row = dict(name=name, code=code, seconds=round(time.monotonic()-start, 2))
            print(row, flush=True)
            with (OUT / "index.jsonl").open("a") as summary:
                print(json.dumps(row), file=summary)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] in CASES:
        raise SystemExit(worker(*sys.argv[1:]))
    main()
