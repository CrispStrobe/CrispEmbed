"""Reduce and read the page and form replay. Standard library only.

    python pages.py --reduce RUN.log BUNDLE.py TRUTH_DIR COMMIT > pages.json
    python pages.py                                                            print the tables in HANDOFF.md

A run that replay.check rejects is still kept when missing rows are its only fault. The receipt then
says complete: false and lists what is missing. Any other fault stops the reduction.

TRUTH_DIR holds the page panel's .txt files. Form texts come from the regression fixtures.
Arms are simulated in PyTorch (replay.py). The native column is the CrispEmbed CPU result of the
published Q4_K file from the shared page panel, and is never mixed with the simulated ones.
"""
import difflib
import hashlib
import html
import json
from pathlib import Path
import re
import sys
import unicodedata

import recipes
import replay

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]


def normalize(text):
    """The shared panel's rule."""
    text = html.unescape(re.sub(r"<[^>]*>", "", text))
    return " ".join(unicodedata.normalize("NFC", text).split())


def cer(got, truth):
    got, truth = normalize(got), normalize(truth)
    row = list(range(len(truth) + 1))
    for i, a in enumerate(got, 1):
        above, row[0] = row[0], i
        for j, b in enumerate(truth, 1):
            above, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, above + (a != b))
    return round(row[-1] / len(truth), 4)


def edits(got, ref, limit=8):
    """Changed word groups, [reference, arm]."""
    a, b = normalize(ref).split(), normalize(got).split()
    found = [[" ".join(a[i:j])[:80], " ".join(b[k:n])[:80]]
             for tag, i, j, k, n in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if tag != "equal"]
    return dict(count=len(found), first=found[:limit])


def sha(value):
    return hashlib.sha256(value if isinstance(value, bytes) else json.dumps(value).encode()).hexdigest()


def reduce(log, bundle, truth_dir, commit):
    raw = Path(log).read_bytes()
    panel = json.loads((ROOT / "tests/results/vlm-runtime-panel-20261220.json").read_text(encoding="utf-8"))["pages"]
    names = [*panel, *replay.FORMS]
    missing = []
    try:
        replay.check(raw.decode(errors="replace"), names)
    except ValueError as error:
        missing = error.problems
        if not all(re.match(r"\w+: missing ", m) for m in missing):
            raise
    records = json.loads((ROOT / "tests/regression/images/cc0/ground_truth.json").read_text(encoding="utf-8"))["records"]
    truth = {r["file"]: r["text"] for r in records if r["file"] in replay.FORMS}
    truth.update({n: (Path(truth_dir) / n).with_suffix(".txt").read_text(encoding="utf-8") for n in panel})
    rows = [json.loads(line[4:]) for line in raw.decode(errors="replace").splitlines() if line.startswith("ROW {")]
    one = {r["kind"]: r for r in rows}
    out = dict(schema="crispembed.qwen3vl-page-replay.v1", execution="simulated in PyTorch float32, not native",
               complete=not missing, missing=missing, code_commit=commit, log_sha256=sha(raw), bundle_sha256=sha(Path(bundle).read_bytes()), counts=one["done"]["counts"],
               setup=one["setup"], weights=one["weights"], fox_reference=one["fox_reference"], seconds=one["done"]["seconds"],
               skipped=[r for r in rows if r["kind"] == "skipped"],
               truth_sha256={n: sha(t.encode()) for n, t in truth.items()}, pages={}, arms={})
    refs = {}
    for r in rows:
        if r["kind"] == "page_reference":
            refs[r["page"]] = r
            out["pages"][r["page"]] = dict(grid=r["grid"], tokens=len(r["tokens"]), tokens_sha256=sha(r["tokens"]), eos=r["eos"],
                                           rescored_differences=r["rescored_differences"], cer=cer(r["text"], truth[r["page"]]))
        elif r["kind"] == "page":
            out["arms"].setdefault(r["arm"], {})[r["page"]] = dict(r["logits"])
        elif r["kind"] == "text":
            ref, row = refs[r["page"]], out["arms"][r["arm"]][r["page"]]
            # Generation and scoring see the same history, so they should agree on the first changed choice.
            again = None if r["start"] is None else r["tokens"][r["start"]] == row["first_flips"][0][2]
            row["text"] = dict(
                start=r["start"], choice_repeated=again, exact=r["exact"], tokens=len(r["tokens"]), tokens_sha256=sha(r["tokens"]), eos=r["eos"],
                cer=out["pages"][r["page"]]["cer"] if r["exact"] else cer(r["text"], truth[r["page"]]), edits=edits(r["text"], ref["text"]))
    return out


def write(data):
    """One line per page and per arm and page."""
    def block(rows, pad):
        return "{\n" + ",\n".join(f"{pad}{json.dumps(k)}: {json.dumps(v)}" for k, v in rows.items()) + "\n" + pad[:-1] + "}"
    head = json.dumps({k: v for k, v in data.items() if k not in ("pages", "arms")}, indent=1)
    arms = ",\n".join(f"  {json.dumps(a)}: {block(rows, '   ')}" for a, rows in data["arms"].items())
    return f'{head[:-2]},\n "pages": {block(data["pages"], "  ")},\n "arms": {{\n{arms}\n }}\n}}\n'


def table(head, rows):
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [head, ["---"] * len(head), *rows])


def shown(text):
    return "missing" if text is None else f"{text['cer']:.4f}" + (" =" if text["exact"] else "")


def tables(data):
    storage = json.loads((HERE / "storage.json").read_text(encoding="utf-8"))
    shared = json.loads((ROOT / "tests/results/ocr-shared-page-panel-20261217.json").read_text(encoding="utf-8"))
    native = {row[0]: row[shared["columns"].index("qwen_cer")] for row in shared["cases"]}
    pages, arms = data["pages"], data["arms"]
    full = {a: r for a, r in arms.items() if len(r) == len(pages)}
    total = sum(p["tokens"] for p in pages.values())
    summary = table(["Arm", "File bytes", "Lowest cosine", "Lowest first-token cosine", f"Changed choices of {total}", "Pages with none"], [
        [f"`{a}`", f"{recipes.file_bytes(recipes.PAGE_ARMS[a], storage):,}", f"{min(p['cos_min'] for p in r.values()):.4f}",
         f"{min(p['cos_first'] for p in r.values()):.4f}", sum(p["flips"] for p in r.values()),
         f"{sum(not p['flips'] for p in r.values())}/{len(r)}"] for a, r in full.items()])
    cosines = table(["Page", "Tokens", *(f"`{a}`" for a in full)], [
        [n, p["tokens"], *(f"{r[n]['cos_min']:.4f} ({r[n]['flips']})" for r in full.values())] for n, p in pages.items()])
    texts = [a for a in recipes.PAGE_TEXT if a in arms]
    text = table(["Page", "Original", *(f"`{a}`" for a in texts), "Native Q4_K"], [
        [n, f"{p['cer']:.4f}", *(shown(arms[a][n].get("text")) for a in texts),
         f"{native[n]:.4f}" if n in native else "not run"] for n, p in pages.items()])
    return summary, cosines, text


if __name__ == "__main__":
    if sys.argv[1:2] == ["--reduce"]:
        sys.stdout.write(write(reduce(*sys.argv[2:6])))
    else:
        print("\n\n".join(tables(json.loads((HERE / "pages.json").read_text(encoding="utf-8")))))
