"""Capture the score_undilated gate comparison for the frozen pages in gate_pages.json.

  python gate_run.py          build, download, capture and score. Writes to $HEAVY_OUT

Hosted CPU only. $SYNTH_PAGES is the folder with the 20 synthetic pages and $GATE_SECONDS
the time left for this step. Each page is one process, so its peak memory is its own.
Arms that do not fit in the time are left out and reported as missing.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

HERE = Path(__file__).resolve().parent
LANE = HERE.parent
ROOT = LANE.parents[4]
sys.path[:0] = [str(LANE), str(HERE)]
import gate_score  # noqa: E402
from capture_run import DET, REC  # noqa: E402

CLI_PAGES = ("form", "receipt", "synthetic", "invoice")
UNIT = ("test-ocr-detect-score", "test-ocr-pipeline-pool")  # hermetic, no model
GATE = "CRISPEMBED_OCR_DET_SCORE_UNDILATED"


def parse(lines):
    arms, arm = {}, None
    for line in lines:
        r = json.loads(line)
        if "arm" in r:
            arm = arms[r.pop("arm")] = dict(ms=r["ms"], peak_kb=r["peak_kb"], count=r["regions"], regions=[], detector=[])
        elif "detector" in r:
            arm["detector"].append(dict(ms=r["ms"], boxes=r["boxes"]))
        else:
            arm["regions"].append(dict(box=[r[k] for k in ("x", "y", "w", "h", "score")], rec=r["rec"],
                                       text=bytes.fromhex(r["text_hex"]).decode("utf-8", "replace")))
    # A killed process leaves its last arm incomplete.
    return {k: a for k, a in arms.items() if len(a["detector"]) == 2 and len(a["regions"]) == a.pop("count")}


def main():
    begin, budget = time.monotonic(), float(os.environ["GATE_SECONDS"])
    left = lambda: budget - (time.monotonic() - begin)
    out, scratch, synth = (Path(os.environ[k]) for k in ("HEAVY_OUT", "HEAVY_SCRATCH", "SYNTH_PAGES"))
    frozen = json.loads((LANE / "gate_pages.json").read_text())["pages"]
    paths = {p["name"]: synth / p["synth"] if "synth" in p else ROOT / p["image"] for p in frozen}
    for p in frozen:
        if hashlib.sha256(paths[p["name"]].read_bytes()).hexdigest() != p["sha256"]:
            raise SystemExit(f"{p['name']} differs from the frozen page")

    from huggingface_hub import hf_hub_download
    det, rec = (hf_hub_download(repo, name, revision=rev) for repo, name, rev in (DET, REC))
    build = scratch / "build"
    sp.check_call(["cmake", "-S", ROOT, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                   f"-DCMAKE_PROJECT_crispembed_INCLUDE={HERE / 'hook.cmake'}"])
    sp.check_call(["cmake", "--build", build, "-j4", "--target", "det01-capture", "crispembed-cli",
                   *UNIT])
    for name in UNIT:
        sp.check_call([next(p for p in build.rglob(name) if p.is_file())])
    tool = next(p for p in build.rglob("det01-capture") if p.is_file())
    cli = next(p for p in build.rglob("crispembed") if p.is_file())
    clean = {k: v for k, v in os.environ.items() if not k.startswith("CRISPEMBED_")}
    source = dict(commit=os.environ["GATE_COMMIT"], base=os.environ["GATE_BASE"], detector=DET[2], recognizer=REC[2],
                  model_sha256={Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (det, rec)},
                  runtime_sha256=hashlib.sha256((ROOT / "src/ocr_pipeline.cpp").read_bytes()).hexdigest())
    result = dict(schema="det01-gate-capture-v1", source=source, pages={})

    def save():
        (out / "gate-capture.json").write_text(gate_score.dump(result))

    def capture(page):
        name = page["name"]
        if left() < 60:
            return
        with (out / f"{name}.jsonl").open("w") as rows, (out / f"{name}.err").open("w") as err:
            try:
                code = sp.run([tool, "pipeline", det, rec, paths[name], *page["arms"]], env=clean, stdout=rows, stderr=err,
                              timeout=left() - 30).returncode
            except sp.TimeoutExpired:
                code = 124
        text = (out / f"{name}.jsonl").read_text()
        lines = [x for x in text[:text.rfind("\n") + 1].splitlines() if x.startswith("{")]
        result["pages"][name] = dict(rc=code, arms=parse(lines))
        save()
        print(name, code, {k: (len(a["regions"]), a["ms"]) for k, a in result["pages"][name]["arms"].items()}, flush=True)

    def command_line(page):
        """The user-visible route: a new process per arm, with scan cleanup."""
        name, runs = page["name"], {}
        for arm, value in (("unset", None), ("on", "1"), ("zero", "0")):
            if left() < 60 or arm == "zero" and page["kind"] == "synthetic":
                break
            start = time.monotonic()
            try:
                run = sp.run([cli, "--ocr-pipeline", paths[name], "--ocr-engine", "dbnet_trocr", "--ocr-det", det,
                              "--ocr-rec", rec, "--output-format", "review-json", "-t", "4"], text=True, errors="replace",
                             capture_output=True, timeout=left() - 30, env=dict(clean, **({GATE: value} if value else {})))
            except sp.TimeoutExpired:
                break
            seconds = round(time.monotonic() - start, 1)
            (out / f"{name}-{arm}-cli.json").write_text(run.stdout)
            (out / f"{name}-{arm}-cli.err").write_text(run.stderr)
            try:
                review = json.loads(run.stdout)
            except ValueError:
                # The CLI prints no review when the page has no text.
                review = dict(text="", regions=[])
            runs[arm] = dict(rc=run.returncode, seconds=seconds, regions=len(review["regions"]), text=review["text"],
                             review=bool(run.stdout.strip()))
        result["pages"].setdefault(name, dict(rc=None, arms={}))["cli"] = runs
        save()
        print(name, "cli", {k: (r["rc"], r["regions"], r["seconds"]) for k, r in runs.items()}, flush=True)

    for page in frozen[:-1]:
        capture(page)
    for page in frozen[:-1]:
        if page["kind"] in CLI_PAGES:
            command_line(page)
    capture(frozen[-1])  # the largest page last, so a timeout costs nothing else
    report = gate_score.main(out / "gate-capture.json", out / "gate-report.json", out / "gate-summary.md")
    print((out / "gate-summary.md").read_text(), flush=True)
    if report["missing"]:
        print("missing arms:", report["missing"], flush=True)


if __name__ == "__main__":
    main()
