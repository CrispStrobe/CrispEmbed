"""Add three audited variants without replacing existing GGUFs. Run only on a hosted CPU worker."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import urllib.request

import gguf
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
WORK = Path("/mnt/ocr-precision")
REPORTS = ROOT / "tests/results/ocr-portfolio"
SOURCES = {
    "granite": ("cstr/granite-vision-crispembed-GGUF", "64c137eab189a949d5cb759daec363fc43807938",
                "granite-vision-3.3-2b", "bd247b2f49afedfc4d4f3265f2c5506760c1b28e98814bf86e112c10e8f209d1"),
    "internvl": ("cstr/internvl2.5-2b-crispembed-GGUF", "f57a449655f31262a83db61ca62be7f69d118502",
                 "internvl2.5-2b", "818c22b2e8a9462d5e79e43ad828fab3e1c62be6c9ea0770a8fcd24c2bbb1a4b"),
}
NAMES = {"granite": ["q8_0-vis-f16", "q4_k-mixed"], "internvl": ["q4_k-vis-f16"]}


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def prepare(key):
    repo, rev, stem, sha = SOURCES[key]
    folder = WORK / "files"
    folder.mkdir()
    report = dict(repository=repo, revision=rev, source_sha256=sha, commit=os.environ["GITHUB_SHA"], files={})

    def source(suffix, expected):
        path = hf_hub_download(repo, stem + "-" + suffix + ".gguf", revision=rev, cache_dir=WORK, token=False)
        require(digest(path) == expected, "Source mismatch")
        return path

    full = source("f16", sha)
    for recipe in NAMES[key]:
        dest = folder / f"{stem}-{recipe}.gguf"
        if key == "granite":
            mixed = recipe == "q4_k-mixed"
            rules = ["vis.*=f16", "proj.*=f16"]
            if mixed:
                rules += ["llm.layer.*.attn.*=q8_0", "llm.layer.*.ffn.down.weight=q6_k", "llm.layer.39.*=q8_0"]
            evidence = "granite-decoder" if mixed else "granite-requant"
            row = json.loads((REPORTS / (evidence + ".json")).read_bytes())["protected-down" if mixed else "protected-q8"]
            require(row["exact"] and row["prompt_match"] and row["counts"]["PASS"] == (71 if mixed else 72),
                    "Missing decoded parity")
            expected = row["bytes"]
            subprocess.run(["build/crispembed-quantize", full, dest, "q4_k" if mixed else "q8_0",
                            *[x for rule in rules for x in ("--tensor-type", rule)]], check=True)
            note = "F16 vision and projector. " + (
                "Experimental Q4_K with Q8 attention and final block plus Q6_K down projections. "
                "71/72 stage checks and exact short output. Six-page CER 5.15%, including 7.81% on the form."
                if mixed else "Q8_0 decoder. 72/72 stage checks with exact short output.")
        else:
            report["decoder_source_sha256"] = "099323e799cfd9ba0167adc8478622d06c2c89d054268fd934cdd5dd5d68dbd7"
            base = source("q4_k", report["decoder_source_sha256"])
            restore = runpy.run_path(str(ROOT / "tools/kaggle/ocr-portfolio-cpu/portfolio.py"))["intern_control"]
            tmp, changed = restore(base, full, "vision", WORK)
            require(changed == {"Q8_0": 98}, "Unexpected tensor inventory")
            Path(tmp).rename(dest)
            row = json.loads((REPORTS / "control-pages.json").read_bytes())[stem + "-q4_k-vision"]
            require(row["scored_pages"] == 6 and row["mean_cer"] < 0.12, "Missing page evidence")
            expected = row["bytes"]
            note = ("Restored 98 Q8 vision matrices from F16, keeping the published Q4_K decoder. "
                    "Experimental. Six-page CER 11.36% versus 23.26% before restoration. "
                    "The long form improved most. Historical German pages worsened slightly.")
        require(dest.stat().st_size == expected, "Unexpected file size")
        tensors = gguf.GGUFReader(dest).tensors
        census = Counter(t.tensor_type.name for t in tensors)
        prefix = ("vis.", "proj.") if key == "granite" else ("v.",)
        vision = [t for t in tensors if t.name.startswith(prefix)]
        require(vision and all(t.tensor_type.name in ("F16", "F32") for t in vision), "Vision precision mismatch")
        if recipe == "q4_k-mixed":
            require(census == row["recipe"]["storage"], "Unexpected Granite types")
        report["files"][dest.name] = dict(sha256=digest(dest), size=expected, storage=census, note=note)
    licenses = {"LICENSE-APACHE-2.0.txt": ("https://www.apache.org/licenses/LICENSE-2.0.txt",
                                         "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30")}
    if key == "internvl":
        licenses["LICENSE-OpenGVLab.txt"] = ("https://raw.githubusercontent.com/OpenGVLab/InternVL/main/LICENSE",
                                             "8f03d25fbcffafa2254d4d1414bf2a38423a966006b4a6964ee21f728d610bff")
    for name, (url, checksum) in licenses.items():
        path = folder / name
        path.write_bytes(urllib.request.urlopen(url, timeout=60).read())
        require(digest(path) == checksum, "License drift")
    card = (folder / "README.md")
    card.write_bytes(Path(hf_hub_download(repo, "README.md", revision=rev, cache_dir=WORK, token=False)).read_bytes())
    text = card.read_text().replace("Smallest (vision stays F16)", "Legacy, includes Q4_0 vision matrices")
    text = text.replace("880 MB | 5.6x", "1.50 GB | 3.4x")
    at = text.index("\n## ")
    section = "\n## Precision variants, December 2026\n\n"
    for filename, row in report["files"].items():
        section += f"- [{filename}]({filename}) ({row['size'] / 1e9:.2f} GB). {row['note']}\n"
    section += ("\n[CPU evaluation and runtime settings](https://github.com/CrispStrobe/CrispEmbed/blob/"
                + report["commit"] + "/docs/ocr-portfolio-status.md). The original files remain available. "
                "See [conversion metadata](precision-variants.json) for source and output checksums.\n")
    card.write_text(text[:at] + section + text[at:])
    data = json.dumps(report, indent=2) + "\n"
    (folder / "precision-variants.json").write_text(data)
    (WORK / "prepared.json").write_text(data)


def publish(key):
    repo, rev, stem, _ = SOURCES[key]
    api = HfApi(token=os.environ["HF_TOKEN"])
    folder = WORK / "files"
    report = json.loads((WORK / "prepared.json").read_bytes())
    names = {f"{stem}-{r}.gguf" for r in NAMES[key]}
    require(set(report["files"]) == names and report["repository"] == repo, "Unexpected payload")
    allowed = names | {"precision-variants.json", "README.md", "LICENSE-APACHE-2.0.txt"}
    if key == "internvl":
        allowed.add("LICENSE-OpenGVLab.txt")
    require({p.name for p in folder.iterdir()} == allowed, "Unexpected files")
    info = api.model_info(repo)
    require(info.sha == rev and not (names & {s.rfilename for s in info.siblings}), "Destination changed")
    ops = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=folder / name) for name in sorted(allowed)]
    commit = api.create_commit(repo_id=repo, operations=ops, parent_commit=rev,
                               commit_message="Add audited vision-preserving OCR variants and conversion evidence")
    print("Published", repo, commit.oid, flush=True)
    readback(report, commit.oid)


def verify(key):
    repo, rev, stem, sha = SOURCES[key]
    report = json.loads((REPORTS / f"{key}-published.json").read_bytes())
    published = report["published"]
    require((report["repository"], report["revision"], report["source_sha256"]) == (repo, rev, sha),
            "Wrong conversion source")
    require(set(report["files"]) == {f"{stem}-{r}.gguf" for r in NAMES[key]}, "Unexpected file list")
    remote = hf_hub_download(repo, "precision-variants.json", revision=published, cache_dir=WORK, token=False)
    require(json.loads(Path(remote).read_bytes()) == {k: v for k, v in report.items()
                                                    if k not in ("published", "readback")}, "Report mismatch")
    sys.path.insert(0, str(ROOT / "tools"))
    from fetch_model_hashes import registry_urls
    cli = ROOT / "examples/cli"
    urls = registry_urls(cli / "model_mgr.cpp")
    header = " ".join((cli / "model_hashes.h").read_text().split())
    for filename, row in report["files"].items():
        url = f"https://huggingface.co/{repo}/resolve/{published}/{filename}"
        require(url in urls and f'"{url}", "{row["sha256"]}"' in header, "Missing registry pin")
    readback(report, published)


def readback(report, published):
    for filename in sorted(report["files"]):
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            path = hf_hub_download(report["repository"], filename, revision=published, cache_dir=tmp, token=False)
            require(digest(path) == report["files"][filename]["sha256"], "Readback mismatch")
    report.update(published=published, readback=True)
    (WORK / "verified.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    {"prepare": prepare, "publish": publish, "verify": verify}[sys.argv[2]](sys.argv[1])
