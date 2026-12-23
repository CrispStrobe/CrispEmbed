"""Join the CLI inventory to measurements by GGUF filename, keeping protocols separate."""
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[3] / "tests/results/ocr-portfolio"


def read(stem):
    return json.loads((ROOT / (stem + ".json")).read_bytes())


def profiles(*, controls=False):
    """Keep distinct pins, files, opt-in settings and partial panels separate."""
    plan = [
        ("anyres", "grid16 gridprint gridlayout", 6),
        ("anyres", "grid8", 2),
        ("anyres", "grid4", 2),
        ("chat-pil-greedy", "internchat internpages", 6),
        ("chat-pil-greedy", "intern4", 6),
        ("clean", "dash dashprint dashlayout", 6),
    ]
    if controls:
        # These labels are diagnostic runs, never published artifact filenames.
        plan = [
            ("anyres", "gridmixprose gridmixprint gridmixlayout", 6),
            ("chat-pil-block", "internblock", 6),
            ("vision", "internvision internform interntable", 6),
            ("f16", "internfull internform interntable", 6),
        ]
    result = {}
    panel = set(read("../vlm-runtime-panel-20261220")["pages"])
    for mode, sources, count in plan:
        pages = {}
        pins = set()
        for source in sources.split():
            matches = [(k, v) for k, v in read(source).items() if k.endswith("-" + mode)]
            if len(matches) != 1:
                raise ValueError(f"Expected one {mode} run in {source}")
            name, runs = matches[0]
            for page, data in runs.items():
                if page in pages or page not in panel:
                    raise ValueError(f"Duplicate or unknown page {source}/{page}")
                if name.startswith("internvl") and data["code"] == 0 and not data.get("matched_chat"):
                    raise ValueError(f"Source prompt was not active for {source}/{page}")
                if mode == "vision" and data["replaced"] != {"Q8_0": 98}:
                    raise ValueError(f"Unexpected vision tensors for {source}/{page}")
                if controls:
                    key = "internvl2.5-2b-f16" if mode == "f16" else name
                else:
                    key = name.removesuffix("-" + mode) + ".gguf"
                pins.add((key, data["revision"], data.get("bytes")))
                pages[page] = data["cer"] if data["code"] == 0 and data["length"] else None
        if len(pins) != 1 or len(pages) != count:
            raise ValueError(f"Mixed pins or incomplete set in {sources}")
        file, revision, size = pins.pop()
        valid = [v for v in pages.values() if v is not None]
        result[file] = dict(profile=mode, revision=revision, sources=sources.split(), cer=pages,
                            scored_pages=len(valid), mean_cer=mean(valid) if len(valid) == 6 else None)
        if size is not None:
            result[file]["bytes"] = size
    return result


def index():
    registry = read("registry")["registry"]
    files = {r["file"]: {} for r in registry.values()}
    for series in ("portfolio", "consent", "aliases", "extended", "corrected",
                   "repaired", "retry", "ovis", "remaining"):
        for case, record in read(series).items():
            file = record.get("model", registry.get(case, {}).get("file"))
            if file not in files:
                continue
            row = files[file]
            if record.get("blocked"):
                row["last_blocker"] = record["blocked"]
            if "output_length" not in record:
                continue
            row["transcript"] = series + "/" + case
            row["output_chars"] = record["output_length"]
            row["fox_exact"] = record.get("fox_exact", "")
            row["manifest_cer"] = round(record["cer"], 5) if "cer" in record else ""
            if record["output_length"] and not record.get("blocked"):
                row.pop("last_blocker", None)
    for alias in ("pplcnet-textline-ori", "surya-det", "oxr-1.0-dfine-layout"):
        files[registry[alias]["file"]]["component"] = "extended/" + alias
    for alias in ("parseq", "parseq-tiny", "trocr-printed"):
        name = "dbnet_trocr" if alias == "trocr-printed" else alias
        files[registry[alias]["file"]]["component"] = "lines/" + name
    for alias in ("easyocr-english-g2", "easyocr-latin-g2", "dbnet-det"):
        files[registry[alias]["file"]]["component"] = "latin" if "latin" in alias else "easyocr"
    files[registry["qwen2vl-3b"]["file"]]["component"] = "prior run 50669436634"
    for lang, runs in read("lines").items():
        if "source" in runs:
            row = files["tesseract-" + lang + "-q8_0.gguf"]
            row["component"] = "lines/" + lang
            row["line_edits"] = runs["q8_0"]["edits"]
    for series, prefix in [("precision", ""), ("consent", ""), ("ppocrv6", ""),
                           ("omr", ""), ("qwen3vl", "qwen3-vl-2b-"),
                           ("glm", "glm-ocr-"), ("firered-fixed", "firered-ocr-")]:
        for case, run in read(series).items():
            file = prefix + case + ".gguf"
            if file not in files or not run["counts"]:
                continue
            row = files[file]
            row["stages"] = series + "/" + case
            for status in ("PASS", "FAIL", "unavailable"):
                row[status] = run["counts"].get(status, 0)
            row["first_failure"] = run["first_failure"]
            row["sequence_exact"] = run.get("exact", "")
    prior = read("../vlm-runtime-panel-20261220")
    for name, run in prior["summary"].items():
        file = prior["model_pins"][name]["filename"]
        if file in files:
            files[file].update(panel="Dec20", scored_pages=run["pages"], mean_cer=run["mean_cer"])
    for series in ("pages", "legacy", "upstream"):
        for name, runs in read(series).items():
            file = name + ".gguf"
            if file not in files:
                continue
            if set(runs) != set(prior["pages"]):
                raise ValueError(f"Incomplete panel for {series}/{name}")
            values = [r["cer"] for r in runs.values() if r["cer"] is not None]
            score = round(mean(values), 5) if len(values) == 6 else ""
            if series == "upstream":
                files[file].update(interp_pages=len(values), interp_mean_cer=score)
            else:
                files[file].update(panel=series, scored_pages=len(values), mean_cer=score)
    results = profiles()
    for name, entry in registry.items():
        file = entry["file"]
        row = dict(alias=name, file=file, **files[file])
        run = results.get(file)
        if run and run["revision"] == entry.get("revision"):
            row.update(profile=run["profile"], profile_pages=run["scored_pages"],
                       profile_mean_cer=round(run["mean_cer"], 5) if run["mean_cer"] is not None else "")
        yield row


if __name__ == "__main__":
    (ROOT / "control-pages.json").write_bytes((json.dumps(profiles(controls=True), indent=1) + "\n").encode())
    (ROOT / "profiles.json").write_bytes((json.dumps(profiles(), indent=1) + "\n").encode())
    with (ROOT / "coverage.csv").open("w", newline="", encoding="utf-8") as f:
        keys = ("alias file component transcript output_chars manifest_cer fox_exact line_edits "
                "stages PASS FAIL unavailable first_failure sequence_exact panel scored_pages mean_cer "
                "interp_pages interp_mean_cer profile profile_pages profile_mean_cer last_blocker")
        writer = csv.DictWriter(f, fieldnames=keys.split(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(index())
