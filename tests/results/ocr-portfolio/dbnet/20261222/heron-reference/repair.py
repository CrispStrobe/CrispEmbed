"""Bundle the repaired CPU probe or score it against retained T4 best-class boxes."""
import base64
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
import zlib

import compare
import reference
import stage_report

HERE = Path(__file__).resolve().parent
DIGEST = "7a83cae8cfaec7d38ea9d605c341472be8ee4abebc2cedac23077438e00e242e"


def bundle():
    path = HERE.parents[5] / "src/layout_detect.cpp"
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("use the source at the repair commit")
    encoded = base64.b64encode(zlib.compress(raw)).decode()
    source = stage_report.bundle().replace('"--filter=blob:none", ', '')
    source = source.replace('src = Path("src/layout_detect.cpp").read_text()',
                            f'src = zlib.decompress(base64.b64decode("{encoded}")).decode()')
    source = source.replace('// Apply valid_mask to memory', '// RT-DETRv2 masks only the proposal input.')
    source = source.replace('for mode in ("native", "unmasked", "projection", "both"):',
                            'for mode in ("repaired",):')
    source = source.replace('if page["name"] not in ("en-2col-eb1911-v25-5", "en-2col-eb1911-v04-246", "en-table-climatic-26"):',
                            'if page["set"] != "wikisource":')
    source = source.replace('gguf=spec["sha256"]', f'gguf=spec["sha256"], repaired="{DIGEST}"')
    source = source.replace('        emit(dict(name=name, mode=mode, shared=len(common), metrics=metrics))', '''
        from PIL import Image
        w, h = Image.open("page.jpg").size
        scores = torch.from_numpy(np.fromfile("logits.bin", "<f4").reshape(-1, 300)).sigmoid()
        conf, labels = scores.max(0)
        coords = np.fromfile("boxes.bin", "<f4").reshape(300,4)
        boxes = []
        for idx in range(300):
            if conf[idx] >= .3:
                x, y, dx, dy = map(float, coords[idx])
                boxes.append([model.config.id2label[int(labels[idx])],round(float(conf[idx]),7),
                              round((x-dx/2)*w,4),round((y-dy/2)*h,4),round((x+dx/2)*w,4),round((y+dy/2)*h,4)])
        emit(dict(name=name, mode=mode, shared=len(common), metrics=metrics, boxes=boxes))''')
    compile(source, "repaired.py", "exec")
    Path("repaired.py").write_text(source, encoding="utf-8")


def check(rows):
    env, *pages = rows
    bridge = json.loads((HERE / "bridge.json").read_text(encoding="utf-8"))
    spec = json.loads((HERE.parent / "layout/pages.json").read_text(encoding="utf-8"))["layout_model"]
    if (env["base"], env["ggml"], env["revision"], env["gguf"]) != (
            reference.BASE, reference.GGML, reference.MODEL, spec["sha256"]):
        raise ValueError("unexpected source or weights")
    by_page = {p["name"]: p["torch_best"] for p in bridge["pages"]}
    if env["repaired"] != DIGEST or len(pages) != len(by_page) or set(by_page) != {p["name"] for p in pages}:
        raise ValueError("wrong source or panel")
    hits = []
    for p in pages:
        if p["mode"] != "repaired" or set(p["metrics"]) != set(stage_report.STAGES):
            raise ValueError("wrong arm or stages")
        if not 1 <= p["shared"] <= 300:
            raise ValueError("invalid proposal count")
        for val in p["metrics"].values():
            if not (-1.000001 <= val["cos"] <= 1.000001 and 0 <= val["mae"] <= val["peak"] < math.inf):
                raise ValueError("invalid metric")
        for box in p["boxes"]:
            if len(box) != 6 or not .3 <= box[1] <= 1 or not all(map(math.isfinite, box[2:])):
                raise ValueError("invalid box")
        hits += compare.match(p["boxes"], by_page[p["name"]])
    return dict(raw=sum(len(p["boxes"]) for p in pages), upstream=sum(map(len, by_page.values())),
                matches=len(hits), median=statistics.median(hits), shared=sum(p["shared"] for p in pages))


if __name__ == "__main__":
    path = HERE / "repaired.json"
    if sys.argv[1:] == ["--bundle"]:
        bundle()
    elif sys.argv[1:]:
        data = [json.loads(zlib.decompress(base64.b64decode(x))) for x in
                re.findall(rb"HERON1 ([a-zA-Z0-9+/=]+)", Path(sys.argv[1]).read_bytes())]
        print(check(data))
        path.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    else:
        print(check(json.loads(path.read_text(encoding="utf-8"))))
