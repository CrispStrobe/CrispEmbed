"""Publish only measured, project-trained GGUF files and their credits."""

import argparse
import hashlib
import json
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs/validation/nlp/v3"
REPO = "cstr/CrispNLP-GGUF"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    scores = json.loads((REPORT / "scorecard.json").read_text())
    hashes = {}
    for lang in ["ar", "grc", "he", "fa", "la"]:
        name = f"{lang}_v3_md-q8_0.gguf"
        hashes[name] = scores[lang]["compact"]["panel"][f"compact/{lang}/{name}"][
            "sha256"
        ]
    hashes["la_v3_md-mixed.gguf"] = (REPORT / "la.mixed.sha256").read_text().split()[0]
    files = {}
    for name, expected in hashes.items():
        path = ROOT / "models/nlp/v3-compact" / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"unverified compact file {name}")
        files[name] = path
    args.manifest.write_text(
        "".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items()))
    )
    files.update(
        {
            "README.md": ROOT / "hf_readmes/CrispNLP-GGUF.md",
            "LICENSE": ROOT / "LICENSE",
            "SHA256SUMS": args.manifest,
            "scorecard.json": REPORT / "scorecard.json",
        }
    )
    for path in [
        *REPORT.glob("*.sources.json"),
        *REPORT.glob("*.expand.jsonl.receipt.json"),
        REPORT.parent / "fa/fa-credits.tsv",
        ROOT / "docs/arabic-training.md",
    ]:
        files["credits/" + path.name] = path
    if args.upload:
        api = HfApi()
        api.create_repo(REPO, exist_ok=True)
        result = api.create_commit(
            repo_id=REPO,
            operations=[
                CommitOperationAdd(path_in_repo=k, path_or_fileobj=str(v))
                for k, v in files.items()
            ],
            commit_message="Publish six verified compact v3 GGUFs, credits and scorecard",
            parent_commit=api.model_info(REPO).sha,
        )
        print(result.oid, flush=True)
        remote = {
            f.rfilename: f.lfs.sha256
            for f in api.model_info(
                REPO, revision=result.oid, files_metadata=True
            ).siblings
            if f.lfs
        }
        if any(remote.get(k) != v for k, v in hashes.items()):
            raise ValueError("remote checksum mismatch")


if __name__ == "__main__":
    main()
