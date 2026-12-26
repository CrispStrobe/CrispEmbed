"""Install immutable Lector entries from the publication job's two verified.json reports."""
import argparse
import json
from pathlib import Path
import re
import runpy
import tempfile

import fetch_model_hashes as hashes

pub = runpy.run_path(str(Path(__file__).parent / "ci-heavy/lector_publish.py"))
END = "    { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr }"


def entries(reports, fetch):
    if len(reports) != 2 or {r["profile"] for r in reports} != set(pub["SOURCES"]):
        raise ValueError("Both Lector publication reports are required")
    rows, pins = [], {}
    for r in sorted(reports, key=lambda x: x["profile"]):
        name = r["profile"]
        repo = pub["destination"](name)
        rev = r["hub_revision"]
        if (repo != r["destination"] or not re.fullmatch(r"[a-f0-9]{40}", rev)
                or r["revision"] != pub["PROFILES"][name][0] or r["source_sha256"] != pub["SOURCES"][name]
                or set(r["files"]) != set(pub["RECIPES"])):
            raise ValueError("Lector revision or file set mismatch")
        tree = fetch(*repo.split("/"), rev)
        for kind, rules in pub["RECIPES"].items():
            item = r["files"][kind]
            alias = f"{name}-{kind}"
            filename = alias + ".gguf"
            if (item["filename"] != filename or item["overrides"] != rules or item["reading"]["stop"] != "eos"
                    or item["reading"]["raw"].strip() != pub["TEXT"] or not re.fullmatch("[a-f0-9]{64}", item["sha256"])
                    or item["bytes"] <= 0 or tree.get(filename) != (item["sha256"], item["bytes"])):
                raise ValueError(f"Unverified Lector file {filename}")
            card = "https://huggingface.co/" + repo
            url = f"{card}/resolve/{rev}/{filename}"
            pins[url] = item["sha256"]
            rows.append(f'    {{ "{alias}", "{filename}",\n'
                        f'      "{card}/resolve/{rev}/"\n'
                        f'      "{filename}",\n'
                        f'      "Lector {name[7:].upper()} {kind.upper()} Latin print (experimental, --ocr-engine lector)", '
                        f'"{item["bytes"] / 1e9:.2f} GB", "apache-2.0",\n'
                        f'      "{card}" }},\n')
    return "".join(rows), pins


def update(reports, fetch, cpp, header):
    rows, pins = entries(reports, fetch)
    src, old = cpp.read_text(), header.read_text()
    existing = dict(re.findall(r'\{ "([^"]+)",\s*"([0-9a-f]{64})" \}', old))
    if (src.count(END) != 1 or existing.keys() != hashes.registry_urls(cpp).keys()
            or old != hashes.render_header(existing, [])):
        raise ValueError("Resolve pre-existing registry or hash drift first")
    if rows in src and all(existing.get(url) == pin for url, pin in pins.items()):
        return
    if any(f'"{p}-' in src for p in pub["SOURCES"]):
        raise ValueError("Lector aliases already present, review before replacing")
    new = src.replace(END, rows + "\n" + END)
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / cpp.name
        staged.write_text(new)
        urls = hashes.registry_urls(staged)
        if set(urls) - set(existing) != set(pins) or not pins.keys() <= hashes.registry_sizes(staged).keys():
            raise ValueError("Model manager could not parse all six entries")
    existing.update(pins)
    rendered = hashes.render_header({u: existing[u] for u in urls}, [])
    header.write_text(rendered)
    cpp.write_text(new)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs=2, type=Path)
    args = parser.parse_args()
    update([json.loads(p.read_text()) for p in args.reports], hashes.fetch_tree, hashes.REGISTRY_CPP, hashes.HEADER_OUT)
