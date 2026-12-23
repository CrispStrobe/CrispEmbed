"""Paired runs of the published Qwen3-VL 2B Q8_0 file with the default trigram ban and without it.

protocol.json holds the pages, the pins, the metrics and the decision rule. It was written before the run.
Every arm is one `crispembed --ocr` process. The worker records raw output only; all metrics come from --reduce.

    python pairs.py --fetch                                     download the pinned weights and holdouts
    python pairs.py --run CLI PAGES_DIR SCRATCH OUT SECONDS     on the CPU worker
    python pairs.py --check trigram.jsonl
    python pairs.py --reduce trigram.jsonl receipt.json > trigram.json
    python pairs.py                                             print the tables
"""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.request

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import native_run  # noqa: E402
import pages  # noqa: E402
import replay  # noqa: E402

ROOT = native_run.ROOT
BAN = "CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM"
RECEIPT, FORM = "commons_example_receipt.png", "simple_form.png"
AUTHORED = ROOT / "tools/full-q6-authored-quality"
GOLD = ROOT / "docs/ocr-gold-corpus-v1.json"
NO_AMOUNTS = "fr-table-tableau-france-2"
AGENT = "CrispEmbed-OCR-research/1.0 (https://github.com/CrispStrobe/CrispEmbed)"
FATAL = ("guard", "cap", "timeout", "error")
UNFINISHED = ("timeout", "budget", "error")


def protocol():
    return json.loads((HERE / "protocol.json").read_text())


def arm(ban):
    """Environment and arguments. Everything but the ban is the shipped profile of the earlier runs."""
    env, args = native_run.profile("shipped")
    return (env if ban is None else dict(env, **{BAN: ban})), args


def plan():
    """Pairs in priority order. The arm order alternates from pair to pair."""
    out = []
    for i, p in enumerate(protocol()["pages"]):
        arms = [("ban3", None), ("ban0", "0")]
        out.append(dict(group="pair", page=p["page"], seconds=p["seconds"], arms=arms[::-1] if i % 2 else arms))
        if p["page"] == RECEIPT:
            out.append(dict(group="again", page=RECEIPT, seconds=p["seconds"], arms=arms[::-1]))
        if p["page"] == FORM:
            out.append(dict(group="explicit", page=FORM, seconds=p["seconds"], arms=[("ban3", "3")]))
    return out


def key(group, page, name):
    return f"{group}-{Path(page).stem}-{name}"


def cases():
    return {key(g["group"], g["page"], name): dict(group=g["group"], page=g["page"], name=name, ban=ban) for g in plan() for name, ban in g["arms"]}


def gold():
    return {p["id"]: p for p in json.loads(GOLD.read_text())["pages"]}


def label(item, folder):
    page = item["page"]
    if item["source"] == "existing":
        text = native_run.truth(folder, page)
    elif item["source"] == "cc0":
        text = next(r["text"] for r in json.loads((native_run.FORMS / "ground_truth.json").read_text())["records"] if r["file"] == page)
    elif item["source"] == "authored":
        text = next(c["gold"]["text"] for c in json.loads((AUTHORED / "fixtures.json").read_text())["cases"] if c["image"] == page)
    else:
        text = "\n".join(b["text"] for b in sorted(gold()[page]["blocks"], key=lambda b: b["order"]))
    if pages.sha(text.encode()) != item["label_sha256"]:
        raise ValueError(f"{page}: label differs from its pin")
    return text


def holdouts():
    """Downloaded pages. They lie beside the Hugging Face cache, so that --fetch and --run agree on the place."""
    return Path(os.environ["HF_HOME"]) / "trigram-holdouts"


def image(item, folder):
    page = item["page"]
    if item["source"] == "existing":
        return native_run.image(folder, page)
    if item["source"] in ("cc0", "authored"):
        path = (AUTHORED if item["source"] == "authored" else native_run.FORMS) / page
    else:
        path = holdouts() / (page + (".png" if item["source"] == "cord" else ".jpg"))
    if pages.sha(path.read_bytes()) != item["image_sha256"]:
        raise ValueError(f"{page}: image differs from its pin")
    return path


def weights():
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(replay.WEIGHTS[0], "qwen3-vl-2b-q8_0.gguf", revision=replay.WEIGHTS[1])
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != replay.SHA["q8_0"]:
            raise ValueError("weights differ from their pin")
    return path


def fetch():
    """Weights must arrive. A holdout that does not match its pin is not stored and becomes a missing pair."""
    weights()
    target, corpus = holdouts(), gold()
    target.mkdir(parents=True, exist_ok=True)
    wanted = {p["page"]: p["source"] for p in protocol()["pages"]}

    def store(page, data, suffix):
        same = pages.sha(data) == corpus[page]["image"]["sha256"]
        print(page, len(data), "match" if same else "differs from its pin", flush=True)
        if same:
            (target / (page + suffix)).write_bytes(data)
        return same

    for page in (p for p, s in wanted.items() if s == "commons"):
        links = [corpus[page]["image"]["url"], *corpus[page]["image"].get("fallback_urls", [])]
        for url in links * 2:
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=60) as answer:
                    if store(page, answer.read(), ".jpg"):
                        break
            except Exception as error:
                print(page, f"{type(error).__name__}: {error}"[:300], flush=True)
            time.sleep(5)
    try:
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq
        receipts = [p for p, s in wanted.items() if s == "cord"]
        repo, revision, name = re.fullmatch(r"https://huggingface\.co/datasets/(.+?)/resolve/(\w+)/(.+)",
                                            corpus[receipts[0]]["image"]["hf_parquet"]["url"]).groups()
        path = hf_hub_download(repo, name, revision=revision, repo_type="dataset")
        with open(path, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != corpus[receipts[0]]["image"]["hf_parquet"]["sha256"]:
                raise ValueError("the receipt file differs from its pin")
        column = pq.read_table(path, columns=["image"])["image"]
        for page in receipts:
            store(page, column[corpus[page]["image"]["hf_parquet"]["row"]].as_py()["bytes"], ".png")
    except Exception as error:
        print("receipts:", f"{type(error).__name__}: {error}"[:300], flush=True)


def run(cli, folder, scratch, out, seconds, *_):
    begin, out = time.monotonic(), Path(out)
    left = lambda: float(seconds) - (time.monotonic() - begin)
    rows, items, images = native_run.Rows(out / "trigram.jsonl"), {p["page"]: p for p in protocol()["pages"]}, {}
    (out / "logs").mkdir()
    (out / "pages").mkdir()
    model = weights()
    for page, item in items.items():
        try:
            text = label(item, folder)
            images[page] = image(item, folder)
            rows.add("page", page=page, image_sha256=pages.sha(images[page].read_bytes()), text=text)
            if item["source"] == "cord":  # not on the reviewer's machine
                (out / "pages" / images[page].name).write_bytes(images[page].read_bytes())
        except Exception as error:
            images.pop(page, None)
            rows.add("no_page", page=page, error=f"{type(error).__name__}: {error}"[:300])
    cpu = next((l.split(":")[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name")), "?")
    rows.add("setup", weights=replay.WEIGHTS, weight_sha256=replay.SHA["q8_0"], cli_sha256=pages.sha(Path(cli).read_bytes()), cpu=cpu, threads=4,
             protocol_sha256=pages.sha((HERE / "protocol.json").read_bytes()), planned=list(cases()), seconds=round(time.monotonic() - begin, 1))
    limit = protocol()["fixed"]["case_timeout_seconds"]
    for group in plan():
        page = group["page"]
        # An arm that loops needs longer than expected. A pair only starts if both arms fit with some reserve.
        if page not in images or left() < 1.15 * group["seconds"] * len(group["arms"]) + 30:
            rows.add("skipped", group=group["group"], page=page, reason="no image" if page not in images else "time", left=round(left()))
            continue
        for name, ban in group["arms"]:
            case, (env, args) = key(group["group"], page, name), arm(ban)
            log, allowed = out / "logs" / f"{case}.log", max(1, min(limit, left()))
            code, text, spent, peak = native_run.execute([cli, "-m", model, "--ocr", images[page], "-t", "4", *args], env, log, allowed)
            row = dict(case=case, env=env, args=args, exit=code, seconds=spent, allowed=round(allowed), peak_bytes=peak,
                       timeout=code < 0 and spent >= allowed, text=text.decode("utf-8", "replace").removesuffix("\n"))
            try:
                data = log.read_text(errors="replace")
                loop = re.search(r"the last (\d+) repeat a (\d+)-token cycle", data)
                row.update(native_run.parse(data), kv_slots=native_run.scores(data)[0], cycle=[int(loop[1]), int(loop[2])] if loop else None)
            except Exception as error:
                row.update(error=f"{type(error).__name__}: {error}"[:300])
            rows.add("case", **row)
    rows.add("done", counts=replay.count([r["kind"] for r in native_run.read(rows.path)]), seconds=round(time.monotonic() - begin, 1))


def stop(row):
    """How the process ended. budget is a cut by the worker's own time limit and says nothing about the arm."""
    if row["exit"] or not row.get("tokens"):
        return "error" if not row["timeout"] else "timeout" if row["allowed"] >= protocol()["fixed"]["case_timeout_seconds"] else "budget"
    if row["tokens"][-1] == native_run.IM_END:
        return "eos"
    return "guard" if row["repetition_stop"] else "cap" if len(row["tokens"]) == native_run.CAP_DEFAULT else "error"


def pair_faults(a, b):
    """Why two arms are not a clean comparison of the ban. a has the default ban, b has none."""
    if stop(a) in UNFINISHED or stop(b) in UNFINISHED:
        return ["an arm did not finish"]
    out = [f"{k} differs" for k in ("args", "kv_slots", "grid", "input_size") if a[k] != b[k]]
    if a["kv_slots"] is None or a["grid"] is None:
        out.append("no cache length or grid in the log")
    if {**a["env"], BAN: None} != {**b["env"], BAN: None}:
        out.append("other settings differ")
    want, got = native_run.ban_step(b["tokens"]), native_run.differs_at(a["tokens"], b["tokens"])
    if want != got:
        out.append(f"first difference at {got}, the ban first forbids a token at {want}")
    return out


def earlier():
    """Q8_0 rows of the two previous jobs with one of the two settings used here."""
    out = {}
    for name in ("native.json", "defaults/defaults.json"):
        for c in json.loads((HERE.parent / name).read_text())["cases"]:
            mode = c.get("mode") or c["name"]
            if c["quant"] == "q8_0" and mode in ("shipped", "shipped-ban0"):
                out.setdefault((c["page"], "ban0" if mode == "shipped-ban0" else "ban3"), []).append((c["tokens_sha256"], c["text_sha256"]))
    return out


def identity(row):
    return pages.sha(row["tokens"]), pages.sha(row["text"].encode())


def check(rows):
    """Errors that void the run, planned cases it lacks, and differences in the repeats."""
    bad, missing, notes, want, kinds = [], [], [], cases(), [r["kind"] for r in rows]
    if kinds.count("setup") != 1 or kinds.count("done") != 1 or kinds[-1] != "done":
        return ["no single setup row or no completion row at the end"], missing, notes
    if rows[-1]["counts"] != replay.count(kinds[:-1]):
        bad.append("completion row disagrees with the rows received")
    setup, items = next(r for r in rows if r["kind"] == "setup"), {p["page"]: p for p in protocol()["pages"]}
    if (setup["weights"], setup["weight_sha256"], setup["planned"], setup["protocol_sha256"], setup["threads"]) != \
            (list(replay.WEIGHTS), replay.SHA["q8_0"], list(want), pages.sha((HERE / "protocol.json").read_bytes()), 4):
        bad.append("setup differs from the plan")
    seen = {r["page"]: r for r in rows if r["kind"] == "page"}
    for page, r in seen.items():
        if (r["image_sha256"], pages.sha(r["text"].encode())) != (items[page]["image_sha256"], items[page]["label_sha256"]):
            bad.append(f"{page}: image or label differs from its pin")
    names = [r["case"] for r in rows if r["kind"] == "case"]
    if len(names) != len(set(names)) or set(names) - set(want):
        bad.append("repeated or unplanned cases")
    got = {r["case"]: r for r in rows if r["kind"] == "case"}
    missing += [f"no result: {name}" for name in want if name not in got]
    before = earlier()
    for name, r in got.items():
        case = want.get(name)
        if not case:
            continue
        if (r["env"], r["args"]) != tuple(arm(case["ban"])):
            bad.append(f"{name}: other settings")
        if case["page"] not in seen:
            bad.append(f"{name}: page without its pins")
        if stop(r) in UNFINISHED:
            notes.append(f"{name}: {stop(r)}, exit {r['exit']} after {r['seconds']} s")
            continue
        old = {o for o in before.get((case["page"], case["name"]), [])}
        if old and old != {identity(r)}:
            notes.append(f"{name}: tokens or text differ from the earlier jobs")
        first = got.get(key("pair", case["page"], case["name"]))
        if case["group"] != "pair" and first and "tokens" in first and identity(first) != identity(r):
            notes.append(f"{name}: tokens or text differ from the first run of this job")
    return bad, missing, notes


def leaders(text):
    return re.sub(r"(?:\s*[.·…•]){3,}", " ", text)


def groups(text, separated=False):
    """Digit groups. With separated only numbers that hold a decimal or thousands separator, in full."""
    if separated:
        found = re.findall(r"(?:(?<![.,\d])[.,])?\d+(?:[.,]\d+)*", leaders(text))
        return Counter(n for n in found if re.search("[.,]", n))
    return Counter(re.findall(r"\d+", text))


def recall(got, want):
    return dict(label=sum(want.values()), found=sum(got.values()), correct=sum((got & want).values()))


def trigrams(text):
    words = pages.normalize(leaders(text)).split()
    return Counter(zip(words, words[1:], words[2:]))


def measure(row, truth, item):
    text, got, want = row["text"], trigrams(row["text"]), trigrams(truth)
    out = dict(stop=stop(row), cycle=row.get("cycle"), count=len(row.get("tokens", [])), kv_slots=row.get("kv_slots"), grid=row.get("grid"),
               seconds=row["seconds"], peak_bytes=row["peak_bytes"], cer=pages.cer(text, truth), cer_leaders=pages.cer(leaders(text), leaders(truth)),
               numbers=recall(groups(text), groups(truth)),
               amounts=None if item["page"] == NO_AMOUNTS or not groups(truth, True) else recall(groups(text, True), groups(truth, True)),
               repeats=dict(extra=sum(max(0, n - max(1, want[g])) for g, n in got.items()), lost=sum(max(0, n - got[g]) for g, n in want.items() if n > 1)))
    if "tokens" in row:
        out.update(tokens_sha256=pages.sha(row["tokens"]), text_sha256=pages.sha(text.encode()))
    return out


def decide(pairs):
    """The rule of protocol.json."""
    valid = [p for p in pairs if not p["faults"]]
    held = [p for p in valid if p["source"] != "existing"]
    full = [p for p in valid if p["label"] == "full"]
    right = lambda p, name, kind: (p[name][kind] or dict(correct=0))["correct"]
    worse, better = {}, []
    # A pair with an unfinished arm is not valid, but the way it ended still counts.
    worse["ends"] = [p["page"] for p in pairs if p["ban0"]["stop"] in FATAL and p["ban3"]["stop"] == "eos"]
    worse["amounts"] = [p["page"] for p in valid if any(right(p, "ban0", k) < right(p, "ban3", k) for k in ("amounts", "numbers"))]
    worse["cer"] = [p["page"] for p in full if p["ban0"]["cer_leaders"] - p["ban3"]["cer_leaders"] > 0.005 + 1e-9]
    mean = {a: round(sum(p[a]["cer_leaders"] for p in full) / len(full), 4) if full else None for a in ("ban3", "ban0")}
    for p in held:
        gain = any(right(p, "ban0", k) > right(p, "ban3", k) for k in ("amounts", "numbers"))
        if p["page"] not in sum(worse.values(), []) and (gain or p["label"] == "full" and p["ban0"]["cer_leaders"] < p["ban3"]["cer_leaders"]):
            better.append(p["page"])
    failed = [f"{k}: {', '.join(v)}" for k, v in worse.items() if v]
    failed += ["mean cer"] if full and mean["ban0"] > mean["ban3"] else []
    failed += ["no holdout is better"] if not better else []
    failed += [f"only {len(held)} valid holdouts"] if len(held) < 4 else []
    return dict(recommend="ban 0" if not failed else "keep 3", failed=failed, valid=len(valid), valid_holdouts=len(held), better_holdouts=better,
                mean_cer_leaders=mean, full_pages=len(full))


def reduce(log, receipt):
    rows, receipt = native_run.read(log), json.loads(Path(receipt).read_text())
    bad, missing, notes = check(rows)
    if bad:
        raise ValueError("run rejected: " + "; ".join(bad))
    if receipt["outputs"]["trigram.jsonl"] != pages.sha(Path(log).read_bytes()):
        raise ValueError("the rows are not the ones in the worker's receipt")
    got = {r["case"]: r for r in rows if r["kind"] == "case"}
    truth, before = {r["page"]: r["text"] for r in rows if r["kind"] == "page"}, earlier()
    out = dict(schema="crispembed.qwen3vl-trigram-pairs.v1", complete=not missing, missing=missing, notes=notes, rows_sha256=receipt["outputs"]["trigram.jsonl"],
               worker={k: receipt.get(k) for k in ("base", "overlay_commit", "ggml", "seconds", "ccache", "steps")},
               setup={k: v for k, v in next(r for r in rows if r["kind"] == "setup").items() if k not in ("kind", "planned")},
               skipped=[{k: v for k, v in r.items() if k != "kind"} for r in rows if r["kind"] in ("skipped", "no_page")], pairs=[], repeats=[])
    for item in protocol()["pages"]:
        a, b = (got.get(key("pair", item["page"], n)) for n in ("ban3", "ban0"))
        if not a or not b:
            continue
        faults = pair_faults(a, b)
        out["pairs"].append(dict(
            page=item["page"], source=item["source"], label=item["label"], faults=faults, identical=a.get("tokens") == b.get("tokens"),
            ban_step=native_run.ban_step(b.get("tokens", [])), first_difference=native_run.differs_at(a.get("tokens", []), b.get("tokens", [])),
            earlier={n: [list(o) for o in before.get((item["page"], n), [])] == [list(identity(r))] * len(before.get((item["page"], n), []))
                     for n, r in (("ban3", a), ("ban0", b)) if (item["page"], n) in before and "tokens" in r},
            ban3=measure(a, truth[item["page"]], item), ban0=measure(b, truth[item["page"]], item),
            changed_by_ban=pages.edits(a["text"], b["text"], 12), errors_ban3=pages.edits(a["text"], truth[item["page"]], 12),
            errors_ban0=pages.edits(b["text"], truth[item["page"]], 12)))
    for name, case in cases().items():
        if case["group"] != "pair" and name in got and "tokens" in got[name]:
            first = got.get(key("pair", case["page"], case["name"]), {})
            out["repeats"].append(dict(case=name, ban=case["ban"], tokens_sha256=pages.sha(got[name]["tokens"]), kv_slots=got[name]["kv_slots"],
                                       same_as_first="tokens" in first and identity(first) == identity(got[name]), seconds=got[name]["seconds"]))
    out["decision"] = decide(out["pairs"])
    return out


def write(data):
    """One line per row."""
    lists = ("pairs", "repeats")
    head = json.dumps({k: v for k, v in data.items() if k not in lists}, indent=1, ensure_ascii=False)
    return head[:-2] + "".join(f',\n "{k}": [\n' + ",\n".join("  " + json.dumps(v, ensure_ascii=False) for v in data[k]) + "\n ]" for k in lists) + "\n}\n"


def tables(data):
    two = lambda p, f: " / ".join(f(p[a]) for a in ("ban3", "ban0"))
    share = lambda v: "-" if v is None else f"{v['correct']} of {v['label']}"
    rows = [[p["page"], p["source"], two(p, lambda a: f"{a['cer_leaders']:.4f}") + ("" if p["label"] == "full" else " (partial label)"),
             two(p, lambda a: share(a["amounts"])), two(p, lambda a: share(a["numbers"])), two(p, lambda a: f"{a['repeats']['extra']}+{a['repeats']['lost']}"),
             two(p, lambda a: str(a["count"])), two(p, lambda a: a["stop"]), p["ban0"]["kv_slots"], "-" if p["ban_step"] is None else p["ban_step"],
             two(p, lambda a: f"{a['seconds']:.0f}"), "; ".join(p["faults"]) or "ok"] for p in data["pairs"]]
    again = [[r["case"], r["ban"] or "unset", r["kv_slots"], "yes" if r["same_as_first"] else "NO", r["seconds"]] for r in data["repeats"]]
    return (pages.table(["Page", "Source", "CER 3 / 0", "Amounts", "Numbers", "Extra+lost repeats", "Tokens", "Stop", "KV slots", "Ban step", "Seconds", "Pair"], rows),
            pages.table(["Repeat", "Ban", "KV slots", "Same as the first run", "Seconds"], again), json.dumps(data["decision"], indent=1))


if __name__ == "__main__":
    mode, args = (sys.argv[1:2] or [""])[0], sys.argv[2:]
    if mode == "--fetch":
        fetch()
    elif mode == "--run":
        run(*args)
    elif mode == "--check":
        bad, missing, notes = check(native_run.read(args[0]))
        print(json.dumps(dict(rejected=bad, missing=missing, notes=notes), indent=1))
        sys.exit(bool(bad) or 2 * bool(missing))
    elif mode == "--reduce":
        sys.stdout.write(write(reduce(*args)))
    else:
        print("\n\n".join(tables(json.loads((HERE / "trigram.json").read_text()))))
