"""DET-01 hosted capture: name every lost word's first failing stage.

For each page and upscale limit this saves the native probability map, the
original MMOCR checkpoint's map, their parity on the same input and on MMOCR's
own resize, all rejected components, and the recognizer's
text for gold and detected crops. evaluate.py then scores these arms:

  native map   x native postprocess, single-factor variants, MMOCR postprocess
  original map x native postprocess, MMOCR postprocess

Hosted CPU only. Needs numpy pillow torch gguf huggingface_hub rapidfuzz
opencv-python-headless shapely pyclipper. Writes to $HEAVY_OUT.

  python capture_run.py               build, download, capture and score
  python capture_run.py --self-test CAPTURE   synthetic checks, no model
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import urllib.request

import numpy as np

HERE = Path(__file__).resolve().parent
LANE = HERE.parent
ROOT = LANE.parents[4]
sys.path.insert(0, str(LANE))
import evaluate  # noqa: E402

DET = ("cstr/dbnet-ic15-GGUF", "dbnet-ic15-f16.gguf", "980de5fa2523c5b8257fca82f51a5b5de13c9716")
REC = ("cstr/trocr-small-printed-GGUF", "trocr-small-printed-f16.gguf", "6336865663c9068c3dae952dd514f30fd76d99b1")
CHECKPOINT = ("https://download.openmmlab.com/mmocr/textdet/dbnet/dbnet_resnet18_fpnc_1200e_icdar2015/"
              "dbnet_resnet18_fpnc_1200e_icdar2015_20220825_221614-7c0e94f2.pth")
LIMITS = ("1", "2", "0")
# Shipped DBNet call: threshold, box score, unclip, min area, dilation, cap, score without the dilated ring.
NATIVE = dict(prob=0.3, box=0.5, unclip=1.5, min_area=10, dilation=1, cap=1000, undilated=0)
VARIANTS = {
    "native": {},
    "score_0.3": dict(box=0.3),
    "no_dilation": dict(dilation=0),
    "score_undilated": dict(undilated=1),
    "no_dilation_score_0.3": dict(dilation=0, box=0.3),
}


def jsonl(command, **kw):
    out = sp.run([str(c) for c in command], text=True, capture_output=True, timeout=600, **kw)
    if out.returncode:
        raise RuntimeError(f"{command[1]} failed: {out.stderr[-2000:]}")
    return [json.loads(line) for line in out.stdout.splitlines() if line.startswith("{")]


def to_box(b, size, scale=1.0):
    """Corners in page pixels, clipped as detect_rgb_impl does, plus the score."""
    x, y, w, h = (b[k] / scale for k in "xywh")
    x, y = min(max(x, 0), size[0]), min(max(y, 0), size[1])
    return [x, y, min(size[0], x + w), min(size[1], y + h), b["score"]]


def native_post(tool, path, shape, scale, size, **change):
    p = dict(NATIVE, **change)
    raw = jsonl([tool, "post", path, *shape, 1, p["prob"], p["box"], p["unclip"], p["min_area"],
                 p["dilation"], p["cap"], p["undilated"]])
    return [to_box(b, size, scale) for b in raw]


def rejected(tool, path, shape, scale, size, kept, **change):
    """Components the native postprocess drops, with their own native geometry.
    A zero score floor keeps every component; the difference is the reason."""
    p = dict(NATIVE, **change)
    free = dict(change, box=0, cap=0)
    every = native_post(tool, path, shape, scale, size, **dict(free, min_area=1))
    large = {tuple(b) for b in native_post(tool, path, shape, scale, size, **free)}
    kept = {tuple(b) for b in kept}
    if not kept <= large <= {tuple(b) for b in every}:
        raise RuntimeError("postprocess geometry changed with the score floor")
    out = []
    for b in map(tuple, every):
        if b not in kept:
            reason = "min_area" if b not in large else "box_score" if b[4] < p["box"] else "component_mean_or_cap"
            out.append(dict(box=list(b), reason=reason))
    return out


def mmocr_post(prob, scale, size):
    """DBPostprocessor of open-mmlab/mmocr 1dcd6fa6958de22bcb997319833f0ac19c180ec7 with this
    checkpoint's config (text_repr_type='quad', other values default)."""
    import cv2
    import pyclipper
    from shapely.geometry import Polygon
    h, w = prob.shape
    contours, _ = cv2.findContours((prob > 0.3).astype(np.uint8) * 255, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes, dropped = [], []
    for i, contour in enumerate(contours):
        if i > 3000:
            break
        x, y, cw, ch = cv2.boundingRect(contour)
        where = [x / scale[0], y / scale[1], (x + cw) / scale[0], (y + ch) / scale[1]]
        points = cv2.approxPolyDP(contour, 0.01 * cv2.arcLength(contour, True), True).reshape(-1, 2)
        if len(points) < 4:
            dropped.append(dict(box=where, reason="fewer_than_4_points"))
            continue
        x0, y0 = points.min(0)
        x1, y1 = points.max(0)
        mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
        cv2.fillPoly(mask, [(points - [x0, y0]).astype(np.int32)], 1)
        value = cv2.mean(prob[y0:y1 + 1, x0:x1 + 1], mask)[0]
        if value < 0.3:
            dropped.append(dict(box=[*where, value], reason="box_score"))
            continue
        poly = Polygon(points)
        offset = pyclipper.PyclipperOffset()
        offset.AddPath(points.tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        grown = offset.Execute(poly.area * 1.5 / poly.length)
        if len(grown) != 1:
            dropped.append(dict(box=[*where, value], reason="unclip"))
            continue
        rect = cv2.minAreaRect(np.array(grown[0], np.float32))
        if min(rect[1]) < 5:
            dropped.append(dict(box=[*where, value], reason="min_width"))
            continue
        quad = cv2.boxPoints(rect) / scale
        lo, hi = quad.min(0), quad.max(0)
        boxes.append([max(0, float(lo[0])), max(0, float(lo[1])), min(size[0], float(hi[0])),
                      min(size[1], float(hi[1])), value])
    # MMOCR defines no reading order; use the pipeline's order for both sides.
    return [boxes[i] for i in evaluate.rows_order(boxes)], dropped


def load_checkpoint(path):
    """Read the MMEngine checkpoint without mmengine. Its message hub pickles training
    logs, so classes outside the tensor allowlist become inert placeholders."""
    import pickle
    import types
    import torch
    allowed = {("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2")}

    class Inert:
        def __init__(self, *args, **kw):
            pass

        def __setstate__(self, value):
            pass

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) in allowed or module == "torch" and name.endswith("Storage"):
                return super().find_class(module, name)
            return Inert

    module = types.SimpleNamespace(__name__="restricted_pickle", Unpickler=Unpickler,
                                   load=lambda f, **kw: Unpickler(f, **kw).load())
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=module)["state_dict"]


def pad32(x):
    x = (x - np.float32([123.675, 116.28, 103.53])) / np.float32([58.395, 57.12, 57.375])
    return np.pad(x, ((0, -x.shape[0] % 32), (0, -x.shape[1] % 32), (0, 0))).transpose(2, 0, 1)


def forward(state, x):
    sys.path.insert(0, str(ROOT / "tools"))
    from dump_dbnet_reference import dump_with_hooks
    return np.squeeze(dump_with_hooks("pinned", x, state_dict=state)["prob_map_sigmoid"]).astype(np.float32)


def native_input(rgb, scale):
    """detect_rgb_impl's resize: truncated size, samples at y / scale with no half-pixel offset."""
    h, w = rgb.shape[:2]
    f = np.float32(scale)

    def axis(n):
        at = np.arange(int(np.float32(n) * f), dtype=np.float32) / f
        low = at.astype(int)
        return low, np.minimum(low + 1, n - 1), at - low.astype(np.float32)

    (y0, y1, fy), (x0, x1, fx) = axis(h), axis(w)
    v, fy, fx = rgb.astype(np.float32), fy[:, None, None], fx[None, :, None]
    return pad32(v[y0][:, x0] * (1 - fx) * (1 - fy) + v[y0][:, x1] * fx * (1 - fy)
                 + v[y1][:, x0] * (1 - fx) * fy + v[y1][:, x1] * fx * fy)


def parity(a, b):
    """Native map a against reference b on their shared area."""
    h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    shapes = [list(a.shape), list(b.shape)]
    a, b = a[:h, :w].astype(np.float64), b[:h, :w].astype(np.float64)
    d = np.abs(a - b)
    return dict(shapes=shapes, max_abs=float(d.max()), mean_abs=float(d.mean()),
                rmse=float(np.sqrt((d * d).mean())),
                cosine=float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())),
                above_0_3=[int((a > 0.3).sum()), int((b > 0.3).sum())],
                threshold_disagreements=int(((a > 0.3) != (b > 0.3)).sum()))


def original_map(state, rgb, scale):
    """Checkpoint forward with MMOCR's resize (cv2 bilinear, rounded size) and padding."""
    import cv2
    h, w = rgb.shape[:2]
    nw, nh = int(w * scale + 0.5), int(h * scale + 0.5)
    x = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return forward(state, pad32(x)), np.array([nw / w, nh / h])


def arm(boxes, dropped, prob, limit):
    return dict(limit=limit, map=[prob.shape[1], prob.shape[0]], pixels_above_0_3=int((prob > 0.3).sum()),
                peak=float(prob.max()), boxes=boxes, rejected=dropped)


def native_arms(tool, prob, scale, size, limit, work, variants=VARIANTS):
    path = work / "map.f32"
    np.ascontiguousarray(prob, np.float32).tofile(path)
    out = {}
    for name, change in variants.items():
        boxes = native_post(tool, path, prob.shape, scale, size, **change)
        out[name] = arm(boxes, rejected(tool, path, prob.shape, scale, size, boxes, **change), prob, limit)
    return out


def read_crops(tool, rec, image, rects):
    rows = jsonl([tool, "read", rec, image], input="".join("%d %d %d %d\n" % tuple(r) for r in rects))
    if len(rows) != len(rects):
        raise RuntimeError(f"recognizer returned {len(rows)} of {len(rects)} crops")
    return [dict(ok=r["ok"], turned=r["turned"], text=bytes.fromhex(r["text_hex"]).decode("utf-8", "replace"))
            for r in rows]


def edits(items):
    from rapidfuzz.distance import Levenshtein
    exact = sum(Levenshtein.distance(i["text"], i["read"]["text"].strip()) for i in items)
    folded = sum(Levenshtein.distance(i["text"].casefold(), i["read"]["text"].strip().casefold()) for i in items)
    return dict(crops=len(items), characters=sum(len(i["text"]) for i in items), edits=exact, folded=folded,
                empty=sum(not i["read"]["text"].strip() for i in items))


def capture(out, scratch):
    from huggingface_hub import hf_hub_download
    head = sp.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    det, rec = (hf_hub_download(repo, name, revision=rev) for repo, name, rev in (DET, REC))
    blob = urllib.request.urlopen(CHECKPOINT, timeout=300).read()
    digest = hashlib.sha256(blob).hexdigest()
    if not digest.startswith("7c0e94f2"):
        raise RuntimeError("checkpoint digest differs from its published name")
    (scratch / "dbnet.pth").write_bytes(blob)
    state = load_checkpoint(scratch / "dbnet.pth")
    build = scratch / "build"
    sp.check_call(["cmake", "-S", ROOT, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                   f"-DCMAKE_PROJECT_crispembed_INCLUDE={HERE / 'hook.cmake'}"])
    sp.check_call(["cmake", "--build", build, "-j4", "--target", "det01-capture", "crispembed-cli"])
    tool = next(p for p in build.rglob("det01-capture") if p.is_file())
    cli = next(p for p in build.rglob("crispembed") if p.is_file())

    labels = json.loads((LANE / "labels.json").read_text())
    pages, maps, text, compare = {}, {}, {}, {}
    for name, page in labels["pages"].items():
        image, size, rgb = ROOT / page["image"], page["size"], evaluate.load_rgb(page)
        arms = pages[name] = {}
        text[name] = {}
        for limit in LIMITS:
            env = dict(os.environ, CRISPEMBED_OCR_DET_MAX_UPSCALE=limit)
            scale = evaluate.scale_of(size, limit)
            raw = scratch / "native.f32"
            first, *found = jsonl([tool, "detect", det, image, raw], env=env)
            native = np.fromfile(raw, np.float32).reshape(first["map"][::-1])
            maps[f"{name}-{limit}-native"] = native
            rows = native_arms(tool, native, scale, size, limit, scratch)
            shipped = [to_box(b, size) for b in found]
            replayed = rows["native"]["boxes"]
            same = len(shipped) == len(replayed) and (not shipped or np.allclose(shipped, replayed, atol=0.01))
            boxes, dropped = mmocr_post(native, np.array([scale, scale]), size)
            rows["mmocr_post"] = arm(boxes, dropped, native, limit)
            original, factor = original_map(state, rgb, scale)
            maps[f"{name}-{limit}-original"] = original
            compare[f"{name}-{limit}"] = dict(
                replay_matches_detect_file=same, detect_file_boxes=len(shipped),
                same_input=parity(native, forward(state, native_input(rgb, scale))),
                mmocr_input=parity(native, original))
            (out / "map-parity.json").write_text(json.dumps(compare, indent=1))
            np.savez_compressed(out / "maps.npz", **maps)
            for key, row in native_arms(tool, original, scale, size, limit, scratch, {"native": {}}).items():
                rows["original_map+" + key] = row
            boxes, dropped = mmocr_post(original, factor, size)
            rows["original_map+mmocr_post"] = arm(boxes, dropped, original, limit)
            arms.update({f"{limit}|{key}": row for key, row in rows.items()})
            # The user-visible pipeline: scan cleanup runs first, so coordinates are not page pixels.
            try:
                run = sp.run([cli, "--ocr-pipeline", image, "--ocr-engine", "dbnet_trocr", "--ocr-det", det,
                              "--ocr-rec", rec, "--output-format", "review-json", "-t", "4"], text=True,
                             capture_output=True, timeout=600, env=env)
            except sp.TimeoutExpired:
                run = sp.CompletedProcess([], 124, "", "timed out after 600 s")
            (out / f"{name}-{limit}-review.json").write_text(run.stdout)
            (out / f"{name}-{limit}-pipeline.log").write_text(f"exit={run.returncode}\n{run.stderr}")
        gold = [evaluate.crop_rect(w["box"], size) for w in page["words"]]
        text[name]["gold"] = [dict(id=w["id"], text=w["text"], read=r)
                              for w, r in zip(page["words"], read_crops(tool, rec, image, gold))]
        (out / "detections.json").write_text(evaluate.dump(dict(schema="det01-detections-v1", pages=pages)))

    source = dict(commit=head, run=os.environ.get("GITHUB_RUN_ID"), detector=DET[2], recognizer=REC[2],
                  checkpoint_sha256=digest)
    detections = dict(schema="det01-detections-v1", source=source, pages=pages)
    report, crops = evaluate.run(labels, detections)
    for name, page in labels["pages"].items():
        for key in ("1|native", "2|native", "0|native", "0|original_map+mmocr_post"):
            items = crops["pages"][name]["detected"][key]
            reads = read_crops(tool, rec, ROOT / page["image"], [i["rect"] for i in items]) if items else []
            text[name][key] = [dict(words=i["words"], text=i["text"], read=r) for i, r in zip(items, reads)]
    summary = {n: {k: edits(v) for k, v in rows.items()} for n, rows in text.items()}
    for file, value in (("detections", detections), ("report", report), ("crops", crops),
                        ("recognition", dict(summary=summary, items=text))):
        (out / f"{file}.json").write_text(evaluate.dump(value))
    lines = ["| Page | Arm | Boxes | Found / words | Strict | Rejected |", "|---|---|---:|---:|---:|---:|"]
    lines += [f"| {n} | {k.replace('|', ' ')} | {r['boxes']} | {r['coverage']['found']} / {r['words']} "
              f"| {r['strict']['matches']} | {r['rejected']} |" for n, rows in report["pages"].items()
              for k, r in rows.items()]
    (out / "summary.md").write_text("\n".join(lines) + "\n\n```\n" + json.dumps(summary, indent=1) + "\n```\n")
    if not all(row["replay_matches_detect_file"] for row in compare.values()):
        raise RuntimeError("replayed postprocess differs from detect_file, see map-parity.json")


def synthetic():
    """Two solid words, one weak word, one speck, one thin line at 0.62."""
    m = np.full((96, 320), 0.02, np.float32)
    m[20:32, 20:80] = m[20:32, 120:200] = 0.95
    m[60:72, 20:80] = 0.40
    m[60:62, 120:122] = 0.95
    m[60:64, 200:300] = 0.62
    return m


def self_test(tool):
    size, prob = [320, 96], synthetic()
    with tempfile.TemporaryDirectory() as tmp:
        rows = native_arms(tool, prob, 1.0, size, "0", Path(tmp))
    boxes, dropped = mmocr_post(prob, np.array([1.0, 1.0]), size)
    counts = {k: (len(v["boxes"]), [r["reason"] for r in v["rejected"]]) for k, v in rows.items()}
    counts["mmocr_post"] = (len(boxes), [r["reason"] for r in dropped])
    assert counts == {
        "native": (2, ["box_score"] * 3),
        "score_0.3": (4, ["box_score"]),
        "no_dilation": (3, ["box_score", "min_area"]),
        "score_undilated": (4, ["box_score"]),
        "no_dilation_score_0.3": (4, ["min_area"]),
        "mmocr_post": (4, ["min_width"]),
    }, counts
    print("self-test passed")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--self-test"]:
        self_test(sys.argv[2])
    else:
        for key in [k for k in os.environ if "TOKEN" in k or "KAGGLE" in k]:
            del os.environ[key]  # public inputs only
        out = Path(os.environ["HEAVY_OUT"])
        capture(out, Path(os.environ.get("HEAVY_SCRATCH") or tempfile.mkdtemp()))
