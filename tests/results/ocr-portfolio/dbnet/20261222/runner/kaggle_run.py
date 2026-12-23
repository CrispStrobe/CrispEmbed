"""Run gate_run.py on one private Kaggle CPU worker.

  python kaggle_run.py prepare ACCOUNT FOLDER   write the upload folder from committed files
  kaggle kernels push -p FOLDER

The worker fetches the public BASE revision, so the lane files travel inside this
script. Every file is checked against its SHA-256 before anything runs. The kernel
has no secrets, publishes nothing and keeps weights and the build in scratch.
The 20 synthetic pages come from an attached dataset and are checked against
gate_pages.json. The first DET-01 kernel used this script as of 54740dc8c.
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
LANE = "tests/results/ocr-portfolio/dbnet/20261222"
RUNTIME = "src/ocr_pipeline.cpp"
FILES = [RUNTIME] + [f"{LANE}/{name}" for name in
                     ("labels.json", "gate_pages.json", "evaluate.py", "gate_score.py", "runner/capture_run.py",
                      "runner/gate_run.py", "runner/capture.cpp", "runner/hook.cmake")]
SLUG, TITLE = "crispembed-dbnet-undilated-cpu-1222", "CrispEmbed DBNet undilated CPU 1222"
BUDGET = 85 * 60
OVERLAY = {}
OUT = Path("/kaggle/working")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(account, folder):
    top = sp.check_output(["git", "rev-parse", "--show-toplevel"], cwd=Path(__file__).resolve().parent, text=True).strip()
    git = lambda *a: sp.check_output(["git", *a], cwd=top)
    head, base = (git("rev-parse", r).decode().strip() for r in ("HEAD", BASE))
    root = Path(top)
    changed = git("diff", "--name-only", base, head, "--", ".", f":!{LANE}").decode().split()
    if changed != [RUNTIME]:
        raise SystemExit(f"the lane may only change {RUNTIME}: {changed}")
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
    (folder / "dbnet_undilated.py").write_text(source.replace("\nOVERLAY = {}\n", f"\nOVERLAY = {json.dumps(overlay)}\n"),
                                           encoding="utf-8")
    template = root / "tools/kaggle/ocr-portfolio-cpu/kernel-metadata.template.json"
    meta = json.loads(template.read_text().replace("${KAGGLE_ACCOUNT}", account))
    meta.update(id=f"{account}/{SLUG}", title=TITLE, code_file="dbnet_undilated.py")
    meta["dataset_sources"].append(f"{account}/crispembed-ocr-synth")
    if (meta["is_private"], meta["enable_gpu"], meta["enable_internet"]) != ("true", "false", "true"):
        raise SystemExit("the template no longer describes a private CPU kernel with internet")
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))


def worker():
    begin = time.monotonic()
    scratch = Path("/kaggle/temp" if Path("/kaggle/temp").is_dir() else "/tmp")
    root, work = scratch / "CrispEmbed", scratch / "det01"
    root.mkdir()
    work.mkdir()
    receipt = dict(base=OVERLAY["base"], overlay_commit=OVERLAY["commit"], python=sys.version.split()[0], overlay={},
                   steps={})
    beat = contextlib.nullcontext

    def stage(name, command, limit, cwd=root, **env):
        """One bounded step in its own process group, with its log, exit code and time."""
        start = time.monotonic()
        limit = max(1, min(limit, BUDGET - (start - begin)))
        with beat(name), (OUT / f"{name}.log").open("w") as log:
            run = sp.Popen([str(c) for c in command], cwd=cwd, stdout=log, stderr=sp.STDOUT, start_new_session=True,
                           env=dict(os.environ, **{k: str(v) for k, v in env.items()}))
            try:
                code = run.wait(limit)
            except sp.TimeoutExpired:
                os.killpg(run.pid, signal.SIGKILL)
                run.wait()
                code = 124
        receipt["steps"][name] = dict(rc=code, seconds=round(time.monotonic() - start, 1))
        (OUT / "receipt.json").write_text(json.dumps(receipt, indent=1))
        print(name, receipt["steps"][name], flush=True)
        if code:
            print((OUT / f"{name}.log").read_text(errors="replace")[-4000:], flush=True)
            raise SystemExit(f"{name} failed")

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
        if digest(data) != item["sha256"]:
            raise SystemExit(f"overlay checksum mismatch: {name}")
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
        receipt["overlay"][name] = item["sha256"]
    changed = sp.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=root, text=True).splitlines()
    if sorted(changed) != sorted((" M " if name == RUNTIME else "?? ") + name for name in FILES):
        raise SystemExit(f"unexpected change to the checkout: {changed}")
    synth = {p.parent for p in Path("/kaggle/input").rglob("synth_00_clean.png")}
    if len(synth) != 1:
        raise SystemExit("the synthetic pages are not attached exactly once")

    sys.path.insert(0, str(root))
    import kaggle_harness as h
    h.init_progress()
    beat = h.build_heartbeat
    with beat("toolchain"):
        receipt["toolchain"] = h.install_build_toolchain()
    runner = root / LANE / "runner/gate_run.py"
    stage("imports", [sys.executable, "-c", "import huggingface_hub, numpy, PIL"], 300)
    stage("capture", [sys.executable, runner], BUDGET, HEAVY_OUT=OUT, HEAVY_SCRATCH=work, SYNTH_PAGES=synth.pop(),
          GATE_COMMIT=OVERLAY["commit"], GATE_BASE=OVERLAY["base"],
          GATE_SECONDS=int(BUDGET - 120 - (time.monotonic() - begin)))
    receipt["ccache"] = h.ccache_counters()
    receipt.update(finished=True, seconds=round(time.monotonic() - begin, 1),
                   outputs={p.name: digest(p.read_bytes()) for p in sorted(OUT.iterdir())
                            if p.is_file() and p.name not in ("receipt.json", "progress.jsonl")})
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=1))


if __name__ == "__main__":
    if sys.argv[1:2] == ["prepare"]:
        prepare(*sys.argv[2:])
    elif OVERLAY:
        worker()
    else:
        raise SystemExit(__doc__)
