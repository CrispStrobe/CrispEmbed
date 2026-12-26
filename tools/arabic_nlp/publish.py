"""Verify the frozen release allowlist. Publishing requires an explicit --upload."""

from pathlib import Path
import argparse
import hashlib
import json

root = Path(__file__).resolve().parents[2]
repo = "cstr/CrispArabic-GGUF"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    receipt = root / "docs/validation/crisparabic/precision.json"
    data = json.loads(receipt.read_text())
    files = {
        "README.md": root / "hf_readmes/CrispArabic-GGUF.md",
        "LICENSE": root / "LICENSE",
        "precision.json": receipt,
    }
    for key, index in data["published"].items():
        name = key + ".gguf"
        path = args.directory / name
        expected = data["trials"][key][index]["sha256"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} differs from the accepted measurement")
        files[name] = path
    print("Validated", len(files) - 3, "models")
    if args.upload:
        from huggingface_hub import HfApi, CommitOperationAdd

        api = HfApi()
        revision = api.model_info(repo).sha
        changes = [
            CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path))
            for name, path in files.items()
        ]
        print(
            api.create_commit(
                repo_id=repo,
                operations=changes,
                parent_commit=revision,
                commit_message="Update measured CrispArabic GGUF variants and model card",
            ).oid
        )


if __name__ == "__main__":
    main()
