"""Read public Hub metadata only. Never fetch a model, checkpoint or reference."""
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
    dataset = fetch("datasets/" + FIXTURES)
    result = {"dataset": FIXTURES, "revision": dataset["sha"], "paths": [
        f["rfilename"] for f in dataset["siblings"]
        if f["rfilename"].startswith(("internvl2/", "lfm2_vl/", "ocr-quality-", "qwen35-"))]}
    source = re.sub(r'"\s*\n\s*"', '', REGISTRY.read_text(encoding="utf-8"))
    rows = re.findall(r'\{\s*"([^"]+)",\s*"([^"]+\.gguf)",\s*"([^"]*)"', source)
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
                meta = fetch("models/" + repo + "/revision/" + revision)
                seen[key] = meta["sha"], [x["rfilename"] for x in meta["siblings"]]
            except OSError:
                seen[key] = None, []
        pin, files = seen[key]
        entry.update(repo=repo, revision=pin, path=path,
                     availability="listed" if path in files else "missing" if pin else "unverified",
                     reference_candidates=[x for x in files if "ref" in x.lower() and
                                           x.endswith((".gguf", ".bin", ".npz", ".zip"))])
    result["registry"] = models
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
