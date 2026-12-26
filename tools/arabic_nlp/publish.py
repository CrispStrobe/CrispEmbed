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
    parser.add_argument("--v2", action="store_true")
    args = parser.parse_args()
    prefix = "v2/" if args.v2 else ""
    directory = root / "docs/validation/crisparabic" / prefix
    receipt = directory / "precision.json"
    data = json.loads(receipt.read_text())
    files = {
        "README.md": root / "hf_readmes/CrispArabic-GGUF.md",
        "LICENSE": root / "LICENSE",
        prefix + "precision.json": receipt,
    }
    if args.v2:
        for report in ["metrics.json", "sm.json", "md.json", "lg.json", "counts.json"]:
            files[prefix + report] = directory / report
        files["TRAINING.md"] = root / "docs/arabic-training.md"
        metrics = json.loads(files["v2/metrics.json"].read_text())
        for size in ["sm", "md", "lg"]:
            for precision in ["f32", "q8_0"]:
                if f"ar_v2_{size}-{precision}" not in data["published"]:
                    raise ValueError(f"missing {size} {precision}")
    for key, index in data["published"].items():
        name = key + ".gguf"
        path = args.directory / name
        if args.v2 and name not in metrics:
            raise ValueError(f"missing test results for {name}")
        expected = data["trials"][key][index]["sha256"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} differs from the accepted measurement")
        files[name] = path
    print("Validated", len(data["published"]), "models")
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
