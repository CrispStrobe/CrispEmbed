"""Install or check a committed CrispEmbed package in a Dart workspace."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("consumer", type=Path)
parser.add_argument("--check", action="store_true")
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
target = args.consumer.resolve() / "packages/crisp_language"
if root == target or not (args.consumer / "pubspec.yaml").is_file():
    parser.error("Expected a separate consumer workspace")


def git(*cmd):
    return subprocess.check_output(["git", *cmd], cwd=root).decode().strip()


if git("status", "--porcelain", "--", "."):
    parser.error("Commit the supplier package before syncing")
tree = git("rev-parse", "HEAD:packages/crisp_language")
files = {p: (root / p).read_bytes() for p in git("ls-files", ".").splitlines()
         if p != "tool/sync.py"}
files["pubspec.yaml"] = files["pubspec.yaml"].replace(
    b"\nenvironment:", b"\nresolution: workspace\nenvironment:")
manifest = dict(repository="https://github.com/CrispStrobe/CrispEmbed",
                packageTree=tree,
                sha256={k: hashlib.sha256(v).hexdigest() for k, v in files.items()})
files["UPSTREAM.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
errors = []
for name, data in files.items():
    path = target / name
    if args.check:
        if not path.is_file() or path.read_bytes() != data:
            errors.append(name)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
for path in (target / "lib").rglob("*.dart"):
    if path.relative_to(target).as_posix() not in files:
        errors.append(str(path))
if errors:
    raise SystemExit("Divergent snapshot " + ", ".join(errors))
print(tree)
