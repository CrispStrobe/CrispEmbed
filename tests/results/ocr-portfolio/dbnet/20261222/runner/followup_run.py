"""Close the arms that the gate run in hosted/gate-* left out.

  python followup_run.py      build, download and capture. Writes to $HEAVY_OUT

Same source, models, pages and settings as gate_run.py, in this order:
  1. commons_test_ocr_document: `unset` in one process, `on` and `rollback` in the next
  2. probability maps and every candidate component of all pages, scored with and
     without the dilation ring
  3. the command line in PLAN order, one process per arm. simple_form and the receipt's
     `unset` arm repeat known runs as controls.
Every process reports its own time and peak memory. Arms that do not fit are missing.
"""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import threading
import time

import numpy as np

HERE = Path(__file__).resolve().parent
LANE = HERE.parent
ROOT = LANE.parents[4]
sys.path[:0] = [str(LANE), str(HERE)]
import evaluate  # noqa: E402
import gate_score  # noqa: E402
from capture_run import DET, NATIVE, REC  # noqa: E402
from gate_run import GATE, parse  # noqa: E402

LARGE = "commons_test_ocr_document"
OFF_ON, WITH_ZERO = ("unset", "on"), ("unset", "on", "zero")
SYNTH = [f"synth_0{i}_{kind}" for kind in ("noise", "clean", "lowdpi", "blur", "skew") for i in range(4)]
PLAN = ([("simple_form", OFF_ON), ("commons_example_receipt", WITH_ZERO), ("receipt_historical", OFF_ON),
         ("invoice_grid", WITH_ZERO)] + [(n, OFF_ON) for n in SYNTH[:8]]
        + [(n, OFF_ON) for n in ("field_report", "accented_dispatch", "columns", "structure", LARGE)]
        + [(n, OFF_ON) for n in SYNTH[8:]])
VALUE = dict(unset=None, on="1", zero="0")
EXPECTED = dict(runtime="9670cb084450253a23c0121cb376a6034da1d85f19609c80bfa7c87038ce760f",
                models={"dbnet-ic15-f16.gguf": "079a493afb9d21df6fd1a260d3e1fe58d1d4766f38b2168fe7f550d1c384ec73",
                        "trocr-small-printed-f16.gguf": "d98dbeb390c26ee9bbcc90129a99847497dd7ea82579d8eee02118f60ced738e"})


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def measure(command, env, out, err, limit):
    """Exit code, seconds and peak memory of one process. A timeout gives -9."""
    start = time.monotonic()
    with open(out, "w") as o, open(err, "w") as e:
        run = sp.Popen([str(c) for c in command], env=env, stdout=o, stderr=e, start_new_session=True)
        timer = threading.Timer(max(1, limit), os.killpg, (run.pid, signal.SIGKILL))
        timer.start()
        _, status, use = os.wait4(run.pid, 0)
        timer.cancel()
        run.returncode = os.waitstatus_to_exitcode(status)
    return dict(rc=run.returncode, seconds=round(time.monotonic() - start, 1), peak_kb=use.ru_maxrss)


def rows(path):
    text = Path(path).read_text(errors="replace")
    return [x for x in text[:text.rfind("\n") + 1].splitlines() if x.startswith("{")]


def capture(tool, cli, det, rec, paths, frozen, out, scratch, left, result):
    clean = {k: v for k, v in os.environ.items() if not k.startswith("CRISPEMBED_")}
    pages, maps = {p["name"]: p for p in frozen}, {}
    result.update(candidates={}, large=dict(arms={}, processes=[]), cli={})

    def save():
        (out / "followup-capture.json").write_text(gate_score.dump(result))

    for arms in (["unset:-:-"], ["on:1:-", "rollback:-:-"]):
        if left() < 120:
            break
        log = out / f"{LARGE}-{arms[0].split(':')[0]}.jsonl"
        run = measure([tool, "pipeline", det, rec, paths[LARGE], *arms], clean, log, log.with_suffix(".err"), left() - 60)
        got = parse(rows(log))
        result["large"]["arms"].update(got)
        result["large"]["processes"].append(dict(run, arms=arms))
        save()
        print(LARGE, run, {k: len(a["regions"]) for k, a in got.items()}, flush=True)

    for name, page in pages.items():
        raw, log, err = scratch / "map.f32", scratch / "map.jsonl", out / "maps.err"
        run = measure([tool, "detect", det, paths[name], raw], clean, log, err, min(300, left() - 30))
        if run["rc"]:
            raise SystemExit(f"detector failed on {name}")
        first, *found = map(json.loads, rows(log))
        w, h = first["map"]
        maps[name] = np.fromfile(raw, np.float32).reshape(h, w)
        both = []
        for undilated in (0, 1):
            p = dict(NATIVE, box=0, min_area=1, cap=0, undilated=undilated)
            run = measure([tool, "post", raw, h, w, 1, p["prob"], p["box"], p["unclip"], p["min_area"], p["dilation"],
                           p["cap"], p["undilated"]], clean, log, err, 120)
            if run["rc"]:
                raise SystemExit(f"postprocess failed on {name}")
            both.append([json.loads(x) for x in rows(log)])
        # Map pixels: x, y, w, h, score with the ring (box mean), score without it.
        result["candidates"][name] = dict(
            map=[w, h], scale=round(evaluate.scale_of(page["size"], 1), 6),
            same_geometry=[[b[k] for k in "xywh"] for b in both[0]] == [[b[k] for k in "xywh"] for b in both[1]],
            boxes=[[a[k] for k in "xywh"] + [a["score"], b["score"]] for a, b in zip(*both)],
            detector=[[b[k] for k in ("x", "y", "w", "h", "score")] for b in found])
    np.savez_compressed(out / "maps.npz", **maps)
    save()
    print("maps", len(maps), flush=True)

    for name, arms in PLAN:
        for arm in arms:
            if left() < 60:
                return
            base = out / f"{name}-{arm}-cli"
            env = dict(clean, **({GATE: VALUE[arm]} if VALUE[arm] else {}))
            run = measure([cli, "--ocr-pipeline", paths[name], "--ocr-engine", "dbnet_trocr", "--ocr-det", det,
                           "--ocr-rec", rec, "--output-format", "review-json", "-t", "4"], env,
                          base.with_suffix(".json"), base.with_suffix(".err"), left() - 30)
            text = base.with_suffix(".json").read_text(errors="replace")
            try:
                review = json.loads(text)
            except ValueError:
                # The CLI prints no review when the page has no text.
                review = dict(text="", regions=[])
            result["cli"].setdefault(name, {})[arm] = dict(
                run, review=bool(text.strip()), text=review["text"], geometry=review.get("geometry"),
                regions=[dict(box=r["bbox"], rec=r.get("confidence"), det=r.get("engine_score"), text=r["text"])
                         for r in review["regions"]])
            save()
            print(name, arm, run, len(review["regions"]), flush=True)


def main():
    begin, budget = time.monotonic(), float(os.environ["GATE_SECONDS"])
    out, scratch, synth = (Path(os.environ[k]) for k in ("HEAVY_OUT", "HEAVY_SCRATCH", "SYNTH_PAGES"))
    frozen = json.loads((LANE / "gate_pages.json").read_text())["pages"]
    paths = {p["name"]: synth / p["synth"] if "synth" in p else ROOT / p["image"] for p in frozen}
    for p in frozen:
        if sha(paths[p["name"]]) != p["sha256"]:
            raise SystemExit(f"{p['name']} differs from the frozen page")
    from huggingface_hub import hf_hub_download
    det, rec = (hf_hub_download(repo, name, revision=rev) for repo, name, rev in (DET, REC))
    models = {Path(p).name: sha(p) for p in (det, rec)}
    if dict(runtime=sha(ROOT / "src/ocr_pipeline.cpp"), models=models) != EXPECTED:
        raise SystemExit("runtime or models differ from the gate run")
    build = scratch / "build"
    sp.check_call(["cmake", "-S", ROOT, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                   f"-DCMAKE_PROJECT_crispembed_INCLUDE={HERE / 'hook.cmake'}"])
    sp.check_call(["cmake", "--build", build, "-j4", "--target", "det01-capture", "crispembed-cli"])
    tool, cli = (next(p for p in build.rglob(n) if p.is_file()) for n in ("det01-capture", "crispembed"))
    cpu = sorted({x.split(":")[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if "model name" in x})
    result = dict(schema="det01-followup-capture-v1", source=dict(
        commit=os.environ["GATE_COMMIT"], base=os.environ["GATE_BASE"], detector=DET[2], recognizer=REC[2],
        model_sha256=models, runtime_sha256=EXPECTED["runtime"], cpu=cpu, cores=os.cpu_count(), threads=4))
    capture(tool, cli, det, rec, paths, frozen, out, scratch, lambda: budget - (time.monotonic() - begin), result)


if __name__ == "__main__":
    main()
