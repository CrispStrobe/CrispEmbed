"""Capture boxes, text and layout regions for pages.json. Hosted CPU only. Writes to $HEAVY_OUT.

  python layout_run.py

The pages are fetched and checked first. A counterexample that differs from its hash stops
the run before the build. PREREGISTRATION.md has the order of the runs. Pages that do not
fit in $GATE_SECONDS are missing from the output.
"""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time
import urllib.request

HERE = Path(__file__).resolve().parent
LANE = HERE.parent
ROOT = LANE.parents[4]
sys.path[:0] = [str(LANE / "runner")]
from capture_run import DET, REC  # noqa: E402
from followup_run import EXPECTED, measure, rows, sha  # noqa: E402
from gate_run import GATE  # noqa: E402

AGENT = {"User-Agent": "CrispEmbed-OCR-research/1.0 (https://github.com/CrispStrobe/CrispEmbed)"}
NO_LAYOUT = ("simple_form", "columns", "structure")
SECONDS_PER_REGION = 1.2  # 1.17 on the earlier workers


def fetch(page, folder):
    """The page with its exact hash, or the reasons why it is blocked."""
    path, reasons = folder / f"{page['name']}.jpg", []
    for wait in (0, 10, 30):
        time.sleep(wait)
        for url in page["urls"]:
            time.sleep(1)
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as r:
                    path.write_bytes(r.read(20_000_000))
            except OSError as e:
                reasons.append(str(e))
                continue
            if sha(path) == page["sha256"]:
                return path, None
            reasons.append("different bytes: " + sha(path))
    return None, reasons


def main():
    begin, budget = time.monotonic(), float(os.environ["GATE_SECONDS"])
    left = lambda: budget - (time.monotonic() - begin)
    out, scratch, synth = (Path(os.environ[k]) for k in ("HEAVY_OUT", "HEAVY_SCRATCH", "SYNTH_PAGES"))
    frozen = json.loads((HERE / "pages.json").read_text())
    for name, want in frozen["sources"].items():
        if sha(ROOT / name) != want:
            raise SystemExit(f"{name} differs from the protocol")
    gate = {p["name"]: p for p in json.loads((LANE / "gate_pages.json").read_text())["pages"]}
    images = scratch / "pages"
    images.mkdir()
    paths, blocked = {}, {}
    for page in frozen["pages"]:
        name = page["name"]
        if page["set"] == "frozen":
            p = gate[name]
            paths[name] = synth / p["synth"] if "synth" in p else ROOT / p["image"]
            if sha(paths[name]) != page["sha256"]:
                raise SystemExit(f"{name} differs from the frozen page")
            continue
        path, reasons = fetch(page, images)
        print("page", name, "ok" if path else reasons, flush=True)
        if path:
            paths[name] = path
        elif name in frozen["keys"]:
            raise SystemExit(f"counterexample {name} is blocked: {reasons}")
        else:
            blocked[name] = reasons

    from huggingface_hub import hf_hub_download
    m = frozen["layout_model"]
    det, rec, lay = (hf_hub_download(repo, name, revision=rev)
                     for repo, name, rev in (DET, REC, (m["repo"], m["file"], m["revision"])))
    models = {Path(p).name: sha(p) for p in (det, rec, lay)}
    if dict(runtime=sha(ROOT / "src/ocr_pipeline.cpp"), models=models) != dict(
            runtime=EXPECTED["runtime"], models=dict(EXPECTED["models"], **{m["file"]: m["sha256"]})):
        raise SystemExit("runtime or models differ from the pinned ones")
    build = scratch / "build"
    sp.check_call(["cmake", "-S", ROOT, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                   f"-DCMAKE_PROJECT_crispembed_INCLUDE={HERE / 'hook.cmake'}"])
    sp.check_call(["cmake", "--build", build, "-j4", "--target", "det01-layout"])
    tool = next(p for p in build.rglob("det01-layout") if p.is_file())
    cpu = sorted({x.split(":")[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if "model name" in x})
    env = {k: v for k, v in os.environ.items() if not k.startswith("CRISPEMBED_")}
    env[GATE] = "1"
    result = dict(schema="det01-layout-raw-v1", source=dict(
        commit=os.environ["GATE_COMMIT"], base=os.environ["GATE_BASE"], models=models, runtime_sha256=EXPECTED["runtime"],
        cpu=cpu, cores=os.cpu_count(), threads=4), blocked=blocked, skipped=[], layout={}, boxes={}, pipeline={}, no_layout={})

    def save():
        (out / "layout-raw.json").write_text(json.dumps(result))

    names = [p["name"] for p in frozen["pages"] if p["name"] in paths]
    log = scratch / "log.jsonl"
    run = measure([tool, "regions", lay, "0.05", *(paths[n] for n in names)], env, log, out / "regions.err", 1200)
    first, *lines = map(json.loads, rows(log))
    result["layout_process"] = dict(run, **first)
    for r in lines:
        result["layout"].setdefault(names[r.pop("page")], []).append(r)
    save()
    print("layout", run, len(result["layout"]), flush=True)

    only = [p["name"] for p in frozen["pages"] if p["route"] == "boxes" and p["name"] in paths]
    if only:
        run = measure([tool, "boxes", det, *(paths[n] for n in only)], env, log, out / "boxes.err", 600)
        result["boxes_process"] = run
        for r in map(json.loads, rows(log)):
            result["boxes"][only[r.pop("page")]] = r
        save()
        print("boxes", run, {k: len(v["boxes"]) for k, v in result["boxes"].items()}, flush=True)

    def pipeline(page, layout, kind):
        name = page["name"]
        need = 40 + SECONDS_PER_REGION * page["expected_regions"]
        if left() < need:
            result["skipped"].append(dict(page=name, run=kind, seconds_left=round(left()), needed=round(need)))
            return
        review = out / f"{name}.{kind}.review.json"
        run = measure([tool, "pipeline", det, rec, layout, paths[name], review], env, log,
                      out / f"{name}.{kind}.err", left() - 20)
        result[kind][name] = dict(run, **(json.loads(rows(log)[0]) if run["rc"] == 0 else {}))
        save()
        print(kind, result[kind][name], name, flush=True)

    for page in frozen["pages"]:
        if page["route"] == "pipeline" and page["name"] in paths:
            pipeline(page, lay, "pipeline")
            if page["name"] in NO_LAYOUT:
                pipeline(page, "-", "no_layout")
    result["complete"] = True
    save()


if __name__ == "__main__":
    main()
