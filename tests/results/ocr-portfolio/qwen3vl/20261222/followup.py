"""Fill the rows that the page run in pages.json lacks, in a second GPU job. The jobs stay separate.

    python followup.py --manifest RUN2.log RUN2_BUNDLE.py > followup-cases.json
    python followup.py --bundle OUT.py RUN2_BUNDLE.py
    python followup.py --run DATA.json                            on the GPU host
    python followup.py --check RUN.log
    python followup.py --reduce RUN.log BUNDLE.py TRUTH_DIR COMMIT > followup.json
    python followup.py                                            print the tables in HANDOFF.md

The bundle carries the first job's own replay.py and recipes.py. Only the page loop is replaced: it
scores the reference tokens of the first job, runs the planned cases and repeats a few finished ones
as controls. Controls must agree to one unit in the last stored digit, or nothing is merged.
"""
import ast
import base64
import functools
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import recipes
import replay

HERE = Path(__file__).resolve().parent
# Finished rows to repeat. The q8_0 logits are on the pages whose texts are missing.
CONTROL_REFERENCE = ("simple_form.png", "real_de-degraded-freiligrath-46.jpg")
CONTROL_TEXT = (("q4_k", "simple_form.png"),)
CONTROL_LOGITS = (("q4_k", "simple_form.png"), ("mix-pos-down", "real_de-degraded-freiligrath-46.jpg"))
SETUP = ("gpu", "torch", "transformers", "source", "weights")
UNIT = dict(cos_min=1e-6, cos_p05=1e-6, cos_mean=1e-6, cos_first=1e-6, max_abs=1e-3)


def sha(value):
    return hashlib.sha256(value if isinstance(value, bytes) else json.dumps(value).encode()).hexdigest()


def read_rows(log):
    return [json.loads(line[4:]) for line in log.splitlines() if line.startswith("ROW {")]


def bundled(path):
    """The files embedded in a bundle written by replay.bundle."""
    tree = ast.parse(Path(path).read_text())
    return next(ast.literal_eval(n.iter.func.value) for n in tree.body if isinstance(n, ast.For) and isinstance(n.iter, ast.Call))


def manifest(log, bundle):
    """Planned rows that the first job did not deliver, plus controls, from its raw log and bundle."""
    first = json.loads((HERE / "pages.json").read_text())
    raw, code = Path(log).read_bytes(), Path(bundle).read_bytes()
    if (sha(raw), sha(code)) != (first["log_sha256"], first["bundle_sha256"]):
        raise ValueError("log or bundle is not the one in pages.json")
    rows, files = read_rows(raw.decode(errors="replace")), bundled(bundle)
    refs = {r["page"]: r for r in rows if r["kind"] == "page_reference"}
    have = {(r["kind"], r["arm"], r["page"]): r for r in rows if r["kind"] in ("page", "text")}
    planned = [("text", a, p) for a in recipes.PAGE_TEXT for p in refs]
    planned += [("page", a, p) for a in recipes.PAGE_REQUIRED + recipes.PAGE_EXTRA for p in refs]
    missing = [key for key in planned if key not in have]
    skipped = {({"text": "text", "logits": "page"}[r["step"]], r["arm"], r["page"]) for r in rows if r["kind"] == "skipped"}
    if set(missing) != skipped:
        raise ValueError("missing rows and skipped rows disagree")
    controls = [("text", *key) for key in CONTROL_TEXT] + [("page", *key) for key in CONTROL_LOGITS]
    controls += [("page", a, p) for kind, a, p in missing if kind == "text"]
    # Missing texts are generated in full. A repeated text starts where it did before.
    cases = [dict(kind=k, arm=a, page=p, role="missing", **({"start": 0} if k == "text" else {})) for k, a, p in missing]
    cases += [dict(kind=k, arm=a, page=p, role="control", **({"start": have[k, a, p]["start"]} if k == "text" else {}))
              for k, a, p in controls if (k, a, p) in have]
    # Missing texts first, then the controls, so that a short run still shows whether the jobs agree.
    arms = list(dict.fromkeys([m[1] for m in missing if m[0] == "text"] + [a for a, _ in CONTROL_TEXT] + [c["arm"] for c in cases]))
    cases.sort(key=lambda c: (arms.index(c["arm"]), c["kind"] != "text", c["role"] != "control"))
    data = json.loads(files["data.json"])
    return dict(
        schema="crispembed.qwen3vl-page-followup-cases.v1",
        first_job={k: first[k] for k in ("code_commit", "log_sha256", "bundle_sha256")},
        code_sha256={n: sha(files[n].encode()) for n in ("replay.py", "recipes.py")},
        setup={k: first["setup"][k] for k in SETUP}, weight_files_sha256=replay.SHA,
        worst_relative_error=first["weights"]["worst_relative_error"], fox_logits=first["fox_reference"]["logits"],
        prompt=replay.PAGE_PROMPT, max_pixels=replay.PAGE_PIXELS, cap=replay.CAP,
        images_sha256={n: sha(base64.b64decode(b)) for n, b in data["images"].items()},
        regenerate=list(CONTROL_REFERENCE), cases=cases,
        references={p: dict(grid=r["grid"], tokens_sha256=sha(r["tokens"]), tokens=r["tokens"]) for p, r in refs.items()})


def write(plan):
    """One line per case and per reference."""
    def lines(items):
        return ",\n".join("  " + i for i in items)
    head = json.dumps({k: v for k, v in plan.items() if k not in ("cases", "references")}, indent=1)
    cases = lines(json.dumps(c) for c in plan["cases"])
    refs = lines(f"{json.dumps(p)}: {json.dumps(r)}" for p, r in plan["references"].items())
    return f'{head[:-2]},\n "cases": [\n{cases}\n ],\n "references": {{\n{refs}\n }}\n}}\n'


def cases_file():
    return json.loads((HERE / "followup-cases.json").read_text())


def bundle(target, first_bundle):
    plan, files = cases_file(), bundled(first_bundle)
    if sha(Path(first_bundle).read_bytes()) != plan["first_job"]["bundle_sha256"]:
        raise ValueError("not the first job's bundle")
    files["data.json"] = json.dumps(dict(json.loads(files["data.json"]), followup=plan))
    files["followup.py"] = Path(__file__).read_text()
    text = Path(first_bundle).read_text()
    start = text.index("for name, text in ")
    end = text.index("\n", start)
    text = text[:start] + f"for name, text in {files!r}.items():" + text[end:]
    command = "'replay.py', '--run', 'data.json'"
    if text.count(command) != 1:
        raise ValueError("unexpected bundle")
    Path(target).write_text(text.replace(command, "'followup.py', '--run', 'data.json'"))


def digest(value):
    return sha(value.cpu().numpy().tobytes())


def case_rows(plan, page_names, inputs, decode, greedy, score, setup, left):
    """Stands in for replay.page_rows. Row kinds and fields are the same, with a few more fields."""
    begin = time.monotonic()
    kept = {}

    def attempt(minimum, step, **key):
        if left() < minimum:
            replay.emit("skipped", step=step.__name__, **key)
            return
        try:
            step(**key)
        except Exception as error:  # the check rejects the run, but later rows still help to explain it
            replay.emit("error", step=step.__name__, error=f"{type(error).__name__}: {error}"[:300], **key)

    def reference(page):
        batch, ids = inputs(page), plan["references"][page]["tokens"]
        logits = score(batch, ids).cpu()
        mine = logits.argmax(-1).tolist()  # this job's own choices on the first job's history
        again = greedy(batch, replay.CAP) == ids if page in plan["regenerate"] else None
        replay.emit("page_reference", page=page, grid=batch["image_grid_thw"][0].tolist(), tokens=mine,
                    eos=mine[-1] in replay.EOS, rescored_differences=sum(a != b for a, b in zip(mine, ids)), regenerated=again,
                    input_ids_sha256=digest(batch["input_ids"]), pixel_values_sha256=digest(batch["pixel_values"]), text=decode(mine))
        if mine != ids or again is False:
            raise ValueError("this job does not reproduce the reference tokens")
        kept[page] = (batch, ids, logits)

    def page(arm, page, role):
        batch, ids, saved = kept[page]
        replay.emit("page", arm=arm, act="kernel", page=page, role=role, logits=replay.compare_logits(saved, score(batch, ids)))

    def text(arm, page, role, start):
        batch, ids, _ = kept[page]
        out = ids[:start] + greedy(batch, replay.CAP - start, ids[:start])
        replay.emit("text", arm=arm, page=page, role=role, start=start, exact=out == ids, eos=out[-1] in replay.EOS,
                    tokens=out, text=decode(out))

    for name in page_names:
        attempt(200, reference, page=name)
    current = None
    for case in plan["cases"]:
        key = {k: v for k, v in case.items() if k != "kind"}
        if case["page"] not in kept:
            replay.emit("skipped", step=case["kind"], **key)
            continue
        if case["arm"] != current and left() > 60:
            current = case["arm"]
            setup(recipes.PAGE_ARMS[current], "kernel")
        attempt(90 if case["kind"] == "text" else 30, text if case["kind"] == "text" else page, **key)
    replay.emit("cases_done", cases=len(plan["cases"]), seconds=round(time.monotonic() - begin, 1))


def run(path):
    data = json.loads(Path(path).read_text())
    plan = data["followup"]
    replay.emit("inputs", code_sha256={n: sha((HERE / n).read_bytes()) for n in plan["code_sha256"]},
                images_sha256={n: sha(base64.b64decode(b)) for n, b in data["images"].items()}, weight_files_sha256=replay.SHA,
                prompt=replay.PAGE_PROMPT, max_pixels=replay.PAGE_PIXELS, cap=replay.CAP)
    replay.page_rows = functools.partial(case_rows, plan)
    replay.measure(**replay.load(path), limit=float(os.environ.get("QNT_SECONDS", 840)))


def check(log, plan):
    """Rows of a complete follow-up. Everything the manifest asks for, nothing else, on the same inputs."""
    replay.check(log, [])  # worker exit, completion row, errors, fox reference, repeated or empty rows, lengths
    rows = read_rows(log)
    one = {r["kind"]: r for r in rows}
    bad = []

    def same(what, got, want):
        if got != want:
            bad.append(f"{what} differs: {got!r:.200} != {want!r:.200}")

    if "skipped" in one:
        bad.append("skipped rows")
    for name in ("inputs", "setup", "weights", "cases_done"):
        if sum(r["kind"] == name for r in rows) != 1:
            raise ValueError(f"follow-up rejected: no single {name} row")
    for key in ("code_sha256", "images_sha256", "weight_files_sha256", "prompt", "max_pixels", "cap"):
        same(key, one["inputs"][key], plan[key])
    same("setup", {k: one["setup"][k] for k in SETUP}, plan["setup"])
    same("weights", one["weights"]["worst_relative_error"], plan["worst_relative_error"])
    same("fox logits", one["fox_reference"]["logits"], plan["fox_logits"])
    refs = {r["page"]: r for r in rows if r["kind"] == "page_reference"}
    same("reference pages", sorted(refs), sorted(plan["references"]))
    for page in refs.keys() & plan["references"].keys():
        want = plan["references"][page]
        same(f"{page} tokens", refs[page]["tokens"], want["tokens"])
        same(f"{page} tokens hash", sha(refs[page]["tokens"]), want["tokens_sha256"])
        same(f"{page} grid", refs[page]["grid"], want["grid"])
        same(f"{page} rescoring", refs[page]["rescored_differences"], 0)
        same(f"{page} regeneration", refs[page]["regenerated"], True if page in plan["regenerate"] else None)
    keys = ("kind", "arm", "page", "role", "start")
    got = [tuple(r.get(k) for k in keys) for r in rows if r["kind"] in ("page", "text")]
    want = [tuple(c.get(k) for k in keys) for c in plan["cases"]]
    same("cases", sorted(got, key=str), sorted(want, key=str))
    for r in rows:
        if r["kind"] == "text" and r["page"] in plan["references"]:
            ids, out = plan["references"][r["page"]]["tokens"], r["tokens"]
            same(f"{r['arm']} {r['page']} prefix", out[:r["start"]], ids[:r["start"]])
            same(f"{r['arm']} {r['page']} exact", r["exact"], out == ids)
            same(f"{r['arm']} {r['page']} eos", r["eos"], out[-1] in replay.EOS)
            if not r["eos"] and len(out) != plan["cap"]:
                bad.append(f"{r['arm']} {r['page']} stopped without EOS below the cap")
    if bad:
        raise ValueError("follow-up rejected: " + "; ".join(bad))
    return rows


def compare(old, new):
    """Differences of a repeated logits row, and its largest one in units of the last stored digit."""
    bad = [k for k in old if k not in UNIT and k not in ("text", "first_flips") and old[k] != new.get(k)]
    units = max(abs(old[k] - new[k]) / u for k, u in UNIT.items())
    if [f[:3] for f in old["first_flips"]] != [f[:3] for f in new["first_flips"]]:
        bad.append("first_flips")
    else:
        units = max([units, *(abs(a[3] - b[3]) / 1e-3 for a, b in zip(old["first_flips"], new["first_flips"]))])
    return bad + (["values"] if units > 1.01 else []), round(units, 2)


def reduce(log, bundle, truth_dir, commit):
    import pages
    plan, first = cases_file(), json.loads((HERE / "pages.json").read_text())
    raw = Path(log).read_bytes()
    rows = check(raw.decode(errors="replace"), plan)
    if json.loads(bundled(bundle)["data.json"])["followup"] != plan:
        raise ValueError("the bundle ran another manifest")
    fixtures = json.loads((pages.ROOT / "tests/regression/images/cc0/ground_truth.json").read_text())["records"]
    truth = {r["file"]: r["text"] for r in fixtures if r["file"] in replay.FORMS}
    truth.update({n: (Path(truth_dir) / n).with_suffix(".txt").read_text() for n in plan["references"] if n not in truth})
    if {n: sha(t.encode()) for n, t in truth.items()} != first["truth_sha256"]:
        raise ValueError("transcriptions differ from the first job's")
    one, refs = {r["kind"]: r for r in rows}, {r["page"]: r for r in rows if r["kind"] == "page_reference"}
    out = dict(schema="crispembed.qwen3vl-page-followup.v1", execution="simulated in PyTorch float32, not native",
               note="A second job. It completes the rows of pages.json and does not turn both jobs into one run.",
               code_commit=commit, log_sha256=sha(raw), bundle_sha256=sha(Path(bundle).read_bytes()),
               cases_sha256=sha((HERE / "followup-cases.json").read_bytes()), first_job=plan["first_job"],
               counts=one["done"]["counts"], seconds=one["done"]["seconds"], setup=one["setup"], contradictions=[],
               references={p: {k: r[k] for k in ("rescored_differences", "regenerated", "input_ids_sha256", "pixel_values_sha256")}
                           for p, r in refs.items()}, controls=[], arms={})
    scored = {(r["arm"], r["page"]): r["logits"] for r in rows if r["kind"] == "page"}
    for r in rows:
        if r["kind"] not in ("page", "text"):
            continue
        arm, page = r["arm"], r["page"]
        old = first["arms"].get(arm, {}).get(page, {})
        if r["kind"] == "text":
            text = dict(start=r["start"], exact=r["exact"], tokens=len(r["tokens"]), tokens_sha256=sha(r["tokens"]), eos=r["eos"],
                        cer=pages.cer(r["text"], truth[page]), edits=pages.edits(r["text"], refs[page]["text"]))
        if r["role"] == "control":
            if r["kind"] == "page":
                bad, units = compare(old, r["logits"])
            else:
                bad, units = [k for k in text if text[k] != old["text"][k]], 0
            out["controls"].append(dict(kind=r["kind"], arm=arm, page=page, largest_difference_units=units, differs=bad))
            out["contradictions"] += [f"{r['kind']} {arm} {page}: {bad}"] if bad else []
            continue
        row = out["arms"].setdefault(arm, {}).setdefault(page, {})
        if r["kind"] == "page":
            row.update(r["logits"])
        else:
            # Free-running and scored choices see the same history up to the first difference.
            ids = refs[page]["tokens"]
            at = next((i for i, (a, b) in enumerate(zip(r["tokens"], ids)) if a != b), None)
            flips = scored[arm, page]["first_flips"]
            row["text"] = dict(text, first_difference=at, first_scored_flip=flips[0][0] if flips else None)
    return out


def merged(first, second, plan):
    """Rows of both jobs by arm and page, each marked with its job. Refuses gaps and contradictions."""
    if second["contradictions"] or any(c["differs"] for c in second["controls"]):
        raise ValueError("controls disagree, the jobs cannot be combined")
    if second["first_job"] != {k: first[k] for k in second["first_job"]} or second["first_job"] != plan["first_job"]:
        raise ValueError("the follow-up belongs to another first job")
    if {k: second["setup"][k] for k in SETUP} != {k: first["setup"][k] for k in SETUP}:
        raise ValueError("the jobs ran different versions")
    done = {(c["kind"], c["arm"], c["page"]) for c in second["controls"]}
    if done != {(c["kind"], c["arm"], c["page"]) for c in plan["cases"] if c["role"] == "control"}:
        raise ValueError("a control is missing")
    logits, texts = {}, {}
    for job, data in ((1, first), (2, second)):
        for arm, rows in data["arms"].items():
            for page, row in rows.items():
                for store, value in ((logits, {k: v for k, v in row.items() if k != "text"}), (texts, row.get("text"))):
                    if not value:
                        continue
                    if (arm, page) in store:
                        raise ValueError(f"{arm} {page} is in both jobs")
                    store[arm, page] = dict(value, job=job)
    names = first["pages"]
    gaps = [(a, p) for a in recipes.PAGE_REQUIRED + recipes.PAGE_EXTRA for p in names if (a, p) not in logits]
    gaps += [(a, p, "text") for a in recipes.PAGE_TEXT for p in names if (a, p) not in texts]
    if gaps:
        raise ValueError(f"rows are still missing: {gaps}")
    if any(row["positions"] != names[p]["tokens"] for (_, p), row in logits.items()):
        raise ValueError("a row does not cover the reference")
    return logits, texts


def tables(first, second, plan):
    import pages
    logits, texts = merged(first, second, plan)
    storage, names = json.loads((HERE / "storage.json").read_text()), first["pages"]
    total = sum(p["tokens"] for p in names.values())
    arms = []
    for arm in recipes.PAGE_REQUIRED + recipes.PAGE_EXTRA:
        rows = [logits[arm, p] for p in names]
        jobs = "+".join(str(j) for j in sorted({r["job"] for r in rows}))
        arms.append([f"`{arm}`", jobs, f"{recipes.file_bytes(recipes.PAGE_ARMS[arm], storage):,}", f"{min(r['cos_min'] for r in rows):.4f}",
                     f"{min(r['cos_first'] for r in rows):.4f}", sum(r["flips"] for r in rows), f"{sum(not r['flips'] for r in rows)}/{len(rows)}"])
    shared = json.loads((pages.ROOT / "tests/results/ocr-shared-page-panel-20261217.json").read_text())
    native = {row[0]: row[shared["columns"].index("qwen_cer")] for row in shared["cases"]}
    # The first job copied the reference where scoring found no changed choice. Those cells were never generated.
    mark = lambda t: " †" if t["job"] == 2 else " copied" if t["start"] is None else ""
    text = [[p, f"{names[p]['cer']:.4f}", *(pages.shown(texts[a, p]) + mark(texts[a, p]) for a in recipes.PAGE_TEXT),
             f"{native[p]:.4f}" if p in native else "not run"] for p in names]
    extra = [[p, names[p]["tokens"], *(f"{logits[a, p]['cos_min']:.4f} ({logits[a, p]['flips']})" + (" †" if logits[a, p]["job"] == 2 else "")
                                      for a in recipes.PAGE_EXTRA)] for p in names]
    return (pages.table(["Arm", "Job", "File bytes", "Lowest cosine", "Lowest first-token cosine", f"Changed choices of {total}", "Pages with none"], arms),
            pages.table(["Page", "Tokens", *(f"`{a}`" for a in recipes.PAGE_EXTRA)], extra),
            pages.table(["Page", "Original", *(f"`{a}`" for a in recipes.PAGE_TEXT), "Native Q4_K"], text))


if __name__ == "__main__":
    mode, args = (sys.argv[1:2] or [""])[0], sys.argv[2:]
    if mode == "--manifest":
        sys.stdout.write(write(manifest(*args)))
    elif mode == "--bundle":
        bundle(*args)
    elif mode == "--run":
        run(*args)
    elif mode == "--check":
        found = check(Path(args[0]).read_text(errors="replace"), cases_file())
        print("complete:", found[-1]["counts"])
    elif mode == "--reduce":
        import pages
        data = reduce(*args)
        sys.stdout.write(pages.write(dict(data, pages=data.pop("references"))).replace('\n "pages": {', '\n "references": {'))
    else:
        print("\n\n".join(tables(*(json.loads((HERE / f"{n}.json").read_text()) for n in ("pages", "followup", "followup-cases")))))
