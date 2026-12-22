"""Convert the DBNet logs of hosted run 50840120932 into detections.json.

Usage: python3 -I import_archive.py heavy-50840120932.zip [--check]
The archive is data only: members are parsed, never executed or extracted.
"""
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ZIP_SHA256 = "927197e957b6f79c63bca63a52c844e493c7b870a0877f2d4cfd3ed63f8cbb78"
SOURCE = {
    "run": 50840120932,
    "artifact": 17455562108,
    "artifact_sha256": ZIP_SHA256,
    "artifact_expires": "2027-01-04T16:10:00Z",
    "commit": "71754dffa2ae9e872abcf5c5de12311698574b4e",
    "script": "tools/ci-heavy/dbnet_resolution.py",
}
PAGES = {"simple_form": "cc0/simple_form.png", "commons_example_receipt": "cc0/commons_example_receipt.png"}
LIMITS = ("1", "1.5", "2", "0")
BOX = re.compile(r"^  \[(\d+)\] \((-?\d+), (-?\d+)\)-\((-?\d+), (-?\d+)\) score=(\d\.\d{3})$", re.M)
MAP = re.compile(r"^Prob map: (\d+)x(\d+), range \[([\d.]+), ([\d.]+)\], (\d+) pixels > 0\.3$", re.M)


def parse(text):
    count = int(re.search(r"^Detected (\d+) text regions \(prob=0\.30 box=0\.50\):$", text, re.M)[1])
    rows = BOX.findall(text)
    if [int(r[0]) for r in rows] != list(range(count)):
        raise ValueError(f"expected {count} numbered boxes, parsed {len(rows)}")
    w, h, _, peak, above = MAP.search(text).groups()
    return dict(map=[int(w), int(h)], peak=float(peak), pixels_above_0_3=int(above),
                boxes=[[*map(int, r[1:5]), float(r[5])] for r in rows])


def convert(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ZIP_SHA256:
        raise ValueError("archive digest differs from the recorded artifact")
    with zipfile.ZipFile(path) as z:
        summary = json.loads(z.read("dbnet.json"))
        build = dict(line.split("=", 1) for line in z.read("build-mode.txt").decode().splitlines())
        if build["commit"] != SOURCE["commit"]:
            raise ValueError("archive built from another commit")
        pages = {}
        for page, key in PAGES.items():
            pages[page] = {}
            for limit in LIMITS:
                run = parse(z.read(f"{page}-{limit}.log").decode())
                row = summary["cases"][key][limit]
                if (len(run["boxes"]), run["pixels_above_0_3"]) != (row["boxes"], row["above"]):
                    raise ValueError(f"{page} {limit}: log and summary disagree")
                run["pipeline"] = {k: row[k] for k in ("regions", "chars", "gold", "edits", "folded")}
                pages[page][limit] = run
    return {
        "schema": "det01-detections-v1",
        "source": dict(SOURCE, build_mode=build["build_mode"], detector=summary["det"], recognizer=summary["rec"]),
        "box": "x0,y0,x1,y1,score in emitted order, source pixels rounded by the test executable",
        "not_captured": ["rejected components", "probability maps", "region boxes and texts", "quads and angles"],
        "pages": pages,
    }


if __name__ == "__main__":
    archive = Path(sys.argv[1])
    text = json.dumps(convert(archive), indent=1)
    text = re.sub(r"\[\s+([^\[\]{}\"]+?)\s+\]", lambda m: "[" + re.sub(r"\s+", " ", m[1]) + "]", text) + "\n"
    out = HERE / "detections.json"
    if "--check" in sys.argv:
        sys.exit(0 if out.read_text() == text else "detections.json differs from the archive")
    out.write_text(text)
