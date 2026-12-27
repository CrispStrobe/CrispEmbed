"""Verify artifacts against hosted evaluations and publish the selected GGUFs."""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs/validation/nlp"
REPO = "cstr/CrispNLP-GGUF"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upload", action="store_true")
    parser.add_argument(
        "--continued", action="store_true", help="publish the follow-up comparison"
    )
    args = parser.parse_args()
    directory = "followup" if args.continued else "distilled"
    report = REPORT / directory
    filename = "followup.json" if args.continued else "distillation.json"
    scores = json.loads((report / filename).read_text())
    folder = ROOT / "models/nlp" / directory
    hashes = {}
    paths = []
    for line in (report / "SHA256SUMS").read_text().splitlines():
        pin, name = line.split()
        lang = name.split("_")[0]
        if args.continued:
            if name != f"{lang}_v3_continued-q8_0.gguf":
                raise ValueError(f"Unknown follow-up model {name}")
            result = scores[f"{lang}_refined"]["evaluation"]
            if result["paired"]["sentence_percentile_95"][0] <= 0:
                raise ValueError(f"{name} has no clear improvement")
        elif name == "la_v3_distilled-mixed.gguf":
            result = json.loads((report / "la.mixed.json").read_text())
        elif name == f"{lang}_v3_distilled-q8_0.gguf":
            trial = scores[lang]
            if lang == "la":
                trial = trial["continuation"]
            result = trial["evaluation"]
        else:
            raise ValueError(f"Unknown variant {name}")
        paired = result["paired"]
        if paired["sha256"]["candidate"] != pin or paired["delta_points"] <= 0:
            raise ValueError(f"{name} did not improve")
        path = folder / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != pin:
            raise ValueError(f"{name} checksum mismatch")
        hashes[directory + "/" + name] = pin
        paths.append(path)
    if not paths:
        raise ValueError("No matching models")
    if not args.upload:
        return
    paths.extend([report / "README.md", report / "SHA256SUMS", *report.glob("*.json")])
    ops = [
        CommitOperationAdd(
            path_in_repo=directory + "/" + p.name, path_or_fileobj=str(p)
        )
        for p in paths
    ]
    ops.append(
        CommitOperationAdd(
            path_in_repo="README.md",
            path_or_fileobj=str(ROOT / "hf_readmes/CrispNLP-GGUF.md"),
        )
    )
    api = HfApi()
    rev = api.create_commit(
        repo_id=REPO,
        operations=ops,
        parent_commit=api.model_info(REPO).sha,
        commit_message=f"Publish experimental POS models and measurements in {directory}",
    ).oid
    print(rev, flush=True)
    files = api.model_info(REPO, revision=rev, files_metadata=True).siblings
    remote = {f.rfilename: f.lfs.sha256 for f in files if f.lfs}
    if any(remote.get(name) != pin for name, pin in hashes.items()):
        raise ValueError("published hashes differ")


if __name__ == "__main__":
    main()
