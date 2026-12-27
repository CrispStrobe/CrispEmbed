"""Publish measured experimental variants without replacing existing GGUFs."""

import argparse
import hashlib
import json
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs/validation/nlp/refinement"
REPO = "cstr/CrispNLP-GGUF"
FILES = {
    "grc_v3_expanded-q8_0.gguf": "grc",
    "grc_v3_expanded-mixed.gguf": "grc-mixed",
    "he_v3_components-q8_0.gguf": "he",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    evidence = json.loads((REPORT / "candidates.json").read_text())
    folder = ROOT / "models/nlp/refinement"
    hashes = {}
    for name, key in FILES.items():
        pin = evidence[key]["paired"]["sha256"]["candidate"]
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != pin:
            raise ValueError(f"{name} checksum mismatch")
        hashes[name] = pin
    if (REPORT / "SHA256SUMS").read_text() != "".join(
        f"{h}  {n}\n" for n, h in hashes.items()
    ):
        raise ValueError("published checksum manifest differs from candidate report")
    if args.upload:
        api = HfApi()
        paths = [folder / name for name in FILES]
        paths += [
            REPORT / name
            for name in (
                "README.md",
                "SHA256SUMS",
                "refinement.json",
                "ar.components.jsonl.receipt.json",
                "fa.components.jsonl.receipt.json",
                "candidates.json",
                "grc.expand.jsonl.receipt.json",
                "he.components.jsonl.receipt.json",
                "grc.pos.json",
                "he.refined.json",
            )
        ]
        ops = [
            CommitOperationAdd(
                path_in_repo="refinement/" + p.name, path_or_fileobj=str(p)
            )
            for p in paths
        ]
        ops.append(
            CommitOperationAdd(
                path_in_repo="README.md",
                path_or_fileobj=str(ROOT / "hf_readmes/CrispNLP-GGUF.md"),
            )
        )
        rev = api.create_commit(
            repo_id=REPO,
            operations=ops,
            parent_commit=api.model_info(REPO).sha,
            commit_message="Add experimental Greek and Hebrew refinements with paired evaluations",
        ).oid
        print(rev, flush=True)
        files = api.model_info(REPO, revision=rev, files_metadata=True).siblings
        remote = {f.rfilename: f.lfs.sha256 for f in files if f.lfs}
        if any(remote.get("refinement/" + n) != h for n, h in hashes.items()):
            raise ValueError("published hashes differ")


if __name__ == "__main__":
    main()
