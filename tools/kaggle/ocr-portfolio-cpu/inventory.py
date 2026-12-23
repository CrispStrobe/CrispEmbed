"""Read public Hub metadata only. Never fetch a model, checkpoint or reference."""
import argparse
import json
from pathlib import Path
import re
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
REGISTRY = ROOT / "examples/cli/model_mgr.cpp"
ALIASES = re.compile(r"ocr|^(?:hmer|bttr|ppformula|posformer|pix2tex|texo-|parseq|dbnet|pplcnet|surya-"
                     r"|mixtex|trocr|granite-vision|qwen[23]vl|smoldocling|h2ovl|internvl|mineru|oxr-"
                     r"|lfm2-vl|pix2struct|tesseract|texteller|smt-|tromr|flova|transcoda)")
FIXTURES = "cstr/crispembed-regression-fixtures"


def fetch(endpoint):
    with urllib.request.urlopen("https://huggingface.co/api/" + endpoint, timeout=30) as resp:
        return json.load(resp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if any Hub digest cannot be verified")
    args = parser.parse_args()
    dataset = fetch("datasets/" + FIXTURES)
    result = {"dataset": FIXTURES, "revision": dataset["sha"], "paths": [
        f["rfilename"] for f in dataset["siblings"]
        if f["rfilename"].startswith(("internvl2/", "lfm2_vl/", "ocr-quality-", "qwen35-"))]}
    source = re.sub(r'"\s*\n\s*"', '', REGISTRY.read_text(encoding="utf-8"))
    rows = re.findall(r'\{\s*"([^"]+)",\s*"([^"]+\.gguf)",\s*"([^"]*)"', source)
    hashes = (REGISTRY.parent / "model_hashes.h").read_text(encoding="utf-8")
    hashes = re.sub(r'"\s*\n\s*"', '', hashes)
    expected = dict(re.findall(r'\{\s*"([^"]+)",\s*"([0-9a-f]{64})"\s*\}', hashes))
    models = {}
    seen = {}
    for alias, file, url in rows:
        if not ALIASES.search(alias):
            continue
        entry = models[alias] = dict(file=file)
        match = re.fullmatch(r"https://huggingface.co/([^/]+/[^/]+)/resolve/([^/]+)/(.+)", url)
        if not match:
            entry["availability"] = "external" if url else "local"
            continue
        repo, revision, path = match.groups()
        key = repo, revision
        if key not in seen:
            try:
                meta = fetch("models/" + repo + "/revision/" + revision + "?blobs=true")
                seen[key] = meta["sha"], {x["rfilename"]: x for x in meta["siblings"]}
            except OSError:
                seen[key] = None, {}
        pin, files = seen[key]
        blob = files.get(path, {})
        digest = (blob.get("lfs") or {}).get("sha256")
        entry["pin"] = expected.get(url)
        entry["hub_sha256"] = digest
        entry["pin_status"] = ("unpinned" if not entry["pin"] else "unverified" if not digest
                               else "match" if digest == entry["pin"] else "mismatch")
        entry.update(repo=repo, revision=pin, path=path,
                     availability="listed" if path in files else "missing" if pin else "unverified",
                     reference_candidates=[x for x in files if "ref" in x.lower() and
                                           x.endswith((".gguf", ".bin", ".npz", ".zip"))])
    result["registry"] = models
    print(json.dumps(result, indent=1))
    if args.check:
        failed = [alias for alias, row in models.items()
                  if row["availability"] not in ("external", "local") and row["pin_status"] != "match"]
        if failed:
            raise SystemExit("Unverified Hub weights: " + ", ".join(failed))
        if not any(row.get("pin_status") == "match" for row in models.values()):
            raise SystemExit("No Hub weights found")


if __name__ == "__main__":
    main()
