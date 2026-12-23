"""Run native_run.py on one private Kaggle CPU worker.

  python native.py prepare ACCOUNT FOLDER       write the upload folder from committed files
  kaggle kernels push -p FOLDER -t 5400

The worker fetches the public BASE revision, so the lane files travel inside this script, each
checked against its SHA-256. The kernel has no secrets and publishes nothing. Weights, the build
and the logit dumps stay in scratch.
"""
import base64
import contextlib
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time
import zlib

BASE = "cb5f1d3b7"
GGML = "78f79429f4ed1a4051ca880b0c01a543f1e7ebff"
LANE = "tests/results/ocr-portfolio/qwen3vl/20261222"
FILES = [f"{LANE}/{name}" for name in ("native_run.py", "pages.py", "recipes.py", "replay.py",
                                       "pages.json", "followup.json", "followup-cases.json")]
SLUG, TITLE = "crispembed-qwen3vl-native-cpu-1222", "CrispEmbed Qwen3VL Native CPU 1222"
PAGES = "crispembed-vlm-parity-pages"
BUDGET = 84 * 60
OVERLAY = {}
OUT = Path("/kaggle/working")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(account, folder):
    git = lambda *a: sp.check_output(["git", *a], cwd=Path(__file__).resolve().parent)
    head, base = (git("rev-parse", r).decode().strip() for r in ("HEAD", BASE))
    root = Path(git("rev-parse", "--show-toplevel").decode().strip())
    files = {}
    for name in FILES:
        data = git("show", f"{head}:{name}")
        if (root / name).read_bytes() != data:
            raise SystemExit(f"commit {name} first")
        files[name] = dict(sha256=digest(data), data=base64.b64encode(zlib.compress(data, 9)).decode())
    source = Path(__file__).read_text(encoding="utf-8")
    if source.count("\nOVERLAY = {}\n") != 1:
        raise SystemExit("overlay marker changed")
    overlay = dict(base=base, commit=head, files=files)
    folder = Path(folder)
    folder.mkdir(parents=True)
    (folder / "native.py").write_text(source.replace("\nOVERLAY = {}\n", f"\nOVERLAY = {json.dumps(overlay)}\n"), encoding="utf-8")
    template = root / "tools/kaggle/ocr-portfolio-cpu/kernel-metadata.template.json"
    meta = json.loads(template.read_text().replace("${KAGGLE_ACCOUNT}", account))
    meta.update(id=f"{account}/{SLUG}", title=TITLE, code_file="native.py")
    meta["dataset_sources"].append(f"{account}/{PAGES}")
    if (meta["is_private"], meta["enable_gpu"], meta["enable_internet"]) != ("true", "false", "true"):
        raise SystemExit("the template no longer describes a private CPU kernel with internet")
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))


def worker():
    begin = time.monotonic()
    scratch = Path("/kaggle/temp" if Path("/kaggle/temp").is_dir() else "/tmp")
    root, work, venv = scratch / "CrispEmbed", scratch / "qnt01", scratch / "qnt01-venv"
    root.mkdir()
    work.mkdir()
    receipt = dict(base=OVERLAY["base"], overlay_commit=OVERLAY["commit"], python=sys.version.split()[0], overlay={}, steps={})
    beat = contextlib.nullcontext

    def start(name, command, **env):
        with (OUT / f"{name}.log").open("w") as log:
            return sp.Popen([str(c) for c in command], cwd=root, stdout=log, stderr=sp.STDOUT, start_new_session=True,
                            env=dict(os.environ, **{k: str(v) for k, v in env.items()}))

    def finish(name, run, limit, required=True):
        """Wait for one step in its own process group, then record its exit code and time."""
        since = time.monotonic()
        with beat(name):
            try:
                code = run.wait(max(1, min(limit, BUDGET - (since - begin))))
            except sp.TimeoutExpired:
                os.killpg(run.pid, signal.SIGKILL)
                run.wait()
                code = 124
        receipt["steps"][name] = dict(rc=code, seconds=round(time.monotonic() - since, 1))
        (OUT / "receipt.json").write_text(json.dumps(receipt, indent=1))
        print(name, receipt["steps"][name], flush=True)
        if code:
            print((OUT / f"{name}.log").read_text(errors="replace")[-4000:], flush=True)
            if required:
                raise SystemExit(f"{name} failed")
        return code

    stage = lambda name, command, limit, required=True, **env: finish(name, start(name, command, **env), limit, required)

    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      HF_HOME=str(scratch / "hf"), OMP_NUM_THREADS="4", PYTHONUNBUFFERED="1", CE_CCACHE_EXPORT="never")
    stage("checkout", ["sh", "-ec", "git init -q; git fetch -q --depth=1 https://github.com/CrispStrobe/CrispEmbed.git "
                       f"{OVERLAY['base']}; git checkout -q FETCH_HEAD; git submodule update --init --depth=1 ggml"], 600)
    git = lambda *a: sp.check_output(["git", "-C", str(root), *a], text=True).strip()
    receipt["ggml"] = git("-C", "ggml", "rev-parse", "HEAD")
    if git("rev-parse", "HEAD") != OVERLAY["base"] or receipt["ggml"] != GGML or git("status", "--porcelain"):
        raise SystemExit("checkout differs from the pinned revisions")
    for name, item in OVERLAY["files"].items():
        data = zlib.decompress(base64.b64decode(item["data"]))
        if digest(data) != item["sha256"] or (root / name).exists():
            raise SystemExit(f"overlay checksum mismatch or existing file: {name}")
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
        receipt["overlay"][name] = item["sha256"]
    folder = next(Path("/kaggle/input").rglob("de_prose.png")).parent
    runner = root / LANE / "native_run.py"
    fetch = start("fetch", [sys.executable, runner, "--fetch"])

    sys.path.insert(0, str(root))
    import kaggle_harness as h
    h.init_progress()
    beat = h.build_heartbeat
    with beat("toolchain"):
        receipt["toolchain"] = h.install_build_toolchain()
    stage("configure", ["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=OFF", "-DGGML_VULKAN=OFF",
                        *h.cache_and_link_flags()], 600)
    stage("build", ["cmake", "--build", "build", "-j", "4", "--target", "crispembed-cli"], 2400)
    receipt["ccache"] = h.ccache_counters()
    # A separate environment on top of the image keeps its torch and numpy.
    python = venv / "bin/python"
    stage("venv", ["sh", "-ec", f"{sys.executable} -m venv --system-site-packages --without-pip {venv}; "
                   f"{sys.executable} -m pip --python {python} install -q transformers==4.57.6; "
                   f"{python} -c 'import torch, transformers; print(torch.__version__, transformers.__version__)'"], 600, required=False)
    finish("fetch", fetch, 1500)
    stage("run", [sys.executable, runner, "--run", root / "build/crispembed", folder, work, OUT,
                  int(BUDGET - (time.monotonic() - begin) - 60), python], BUDGET, required=False, LD_LIBRARY_PATH=root / "build")
    receipt.update(finished=True, seconds=round(time.monotonic() - begin, 1),
                   outputs={str(p.relative_to(OUT)): digest(p.read_bytes()) for p in sorted(OUT.rglob("*"))
                            if p.is_file() and p.name not in ("receipt.json", "progress.jsonl")})
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=1))


if __name__ == "__main__":
    if sys.argv[1:2] == ["prepare"]:
        prepare(*sys.argv[2:])
    elif OVERLAY:
        worker()
    else:
        raise SystemExit(__doc__)
