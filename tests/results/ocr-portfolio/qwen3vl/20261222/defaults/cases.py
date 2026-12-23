"""Missing default-decoding cases and one-factor controls for the published Qwen3-VL 2B files.

Every case is one `crispembed --ocr` process, run by ../native_run.py's functions. The order below is the
priority order: a short run loses the last groups first.

    python cases.py --fetch                                          download the pinned files
    python cases.py --run CLI PAGES_DIR SCRATCH OUT SECONDS PYTHON   on the CPU worker
    python cases.py --pixels SCRATCH OUT PAGES_DIR SOURCE_DIR        (called by --run)
    python cases.py --check defaults.jsonl
    python cases.py --reduce defaults.jsonl receipt.json PAGES_DIR > defaults.json
    python cases.py                                                  print the tables
"""
import difflib
import json
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import native_run  # noqa: E402
import pages  # noqa: E402
import replay  # noqa: E402

FORM, RECEIPT, TABLE = "simple_form.png", "commons_example_receipt.png", "table.png"
KAFKA, ECONOMIC = "real_de-antiqua-kafka-schloss-211.jpg", "real_en-form-economic-journal-67.jpg"
BAN, PIXELS, GUARD = "CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM", "CRISPEMBED_QWEN2VL_MAX_PIXELS", "CRISPEMBED_VLM_REPEAT_STOP"
REQUIRED = ("repeat", "missing", "ban", "unset")
RESIZED = "resized.png"  # the form after the original processor's own resize


def without(env, key):
    return {k: v for k, v in env.items() if k != key}


def plan():
    """Cases in priority order. `like` names the case of the first run with the same settings."""
    out = []

    def add(group, name, quant, page, env, args, **more):
        out.append(dict(dict(group=group, name=name, quant=quant, page=page, env=env, args=args, dump=False, forced=None,
                             source=None, like=None), **more))

    shipped, matched = native_run.profile("shipped"), native_run.profile("free")
    capped = lambda n: [*matched[1][:-1], str(n)]
    add("repeat", "shipped", "q8_0", RECEIPT, *shipped, like="shipped")
    for quant, names in (("q8_0", (TABLE, KAFKA, ECONOMIC)), ("q4_k", (FORM, RECEIPT, "de_prose.png", TABLE, KAFKA, ECONOMIC))):
        for page in names:
            add("missing", "shipped", quant, page, *shipped)
    # The other arm of this comparison is the repeated case above.
    add("ban", "shipped-ban0", "q8_0", RECEIPT, dict(shipped[0], **{BAN: "0"}), shipped[1])
    for quant in native_run.QUANTS:
        add("unset", "unset", quant, FORM, {}, [])

    def capacity(quant, page):
        short = len(native_run.plan()["references"][page]["tokens"])
        for name, args, forced in (("free", matched[1], None), ("free-again", matched[1], None), ("free-short", capped(short), None),
                                   ("forced", matched[1], "padded"), ("forced-short", matched[1], "plain")):
            add("capacity", name, quant, page, matched[0], args, forced=forced, dump=True, like="free" if name.startswith("free") else None)

    for quant in ("q4_k", "q8_0"):
        capacity(quant, RECEIPT)
    for quant in native_run.QUANTS:
        add("form", "matched", quant, FORM, *matched, like="free")
        add("form", "ban-default", quant, FORM, without(matched[0], BAN), matched[1])
        add("form", "guard-default", quant, FORM, without(matched[0], GUARD), matched[1])
        add("form", "prompt-short", quant, FORM, matched[0], ["--ocr-prompt", replay.FOX_PROMPT, *matched[1][2:]])
    for quant in native_run.QUANTS:
        add("pixels", "forced-native", quant, FORM, *matched, forced="padded", dump=True)
        add("pixels", "forced-resized", quant, FORM, *matched, forced="padded", dump=True, source=RESIZED)
        add("pixels", "free-resized", quant, FORM, *matched, source=RESIZED)
    capacity("q8_0", TABLE)
    return out


def key(case):
    return f"{case['group']}-{case['name']}-{case['quant']}-{Path(case['page']).stem}"


def need(case):
    """Seconds that must be left before a case may start."""
    return 150 if case["page"] in replay.FORMS else 300


def amounts(text):
    return re.findall(r"\d+\.\d{2}(?!\d)", text)


def changes(a, b):
    ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    return [[a[i:j], b[k:n]] for tag, i, j, k, n in ops if tag != "equal"]


def shared(a, b):
    """Positions whose logits were computed after the same tokens."""
    at = native_run.differs_at(a, b)
    return min(len(a), len(b)) if at is None else min(at + 1, len(a), len(b))


def bits(a, b):
    """Difference of two logit arrays without any tolerance."""
    import numpy as np
    gap = np.abs(a - b).max(1)
    same = (a.view(np.uint32) == b.view(np.uint32)).all(1)
    return dict(positions=len(a), identical=int(same.sum()), first_different=None if same.all() else int(np.flatnonzero(~same)[0]),
                max_abs=round(float(gap.max()), 4), choices_changed=int((a.argmax(1) != b.argmax(1)).sum()))


def resize_form(folder, target):
    """The original processor's resize step. The pixel step checks the result against its pixel values."""
    from PIL import Image
    _, h, w = native_run.plan()["references"][FORM]["grid"]
    Image.open(native_run.image(folder, FORM)).convert("RGB").resize((w * 16, h * 16), Image.Resampling.BICUBIC).save(target)


def run(cli, folder, scratch, out, seconds, python):
    begin, scratch, out, cases = time.monotonic(), Path(scratch), Path(out), plan()
    left = lambda: float(seconds) - (time.monotonic() - begin)
    rows, refs = native_run.Rows(out / "defaults.jsonl"), native_run.plan()["references"]
    (out / "logs").mkdir()
    files, source = native_run.fetch()
    names = {c["page"] for c in cases}
    images = {p: native_run.image(folder, p) for p in names}
    labels = {p: native_run.truth(folder, p) for p in names}
    images[RESIZED] = scratch / RESIZED
    resize_form(folder, images[RESIZED])
    cpu = next((l.split(":")[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name")), "?")
    rows.add("setup", weights=replay.WEIGHTS, weight_files_sha256=replay.SHA, cli_sha256=pages.sha(Path(cli).read_bytes()), cpu=cpu,
             threads=4, images_sha256={p: pages.sha(Path(images[p]).read_bytes()) for p in sorted(images)}, planned=[key(c) for c in cases],
             seconds=round(time.monotonic() - begin, 1))
    done = {}

    def logits(name, count):
        return native_run.native_logits(scratch / name, count)

    def compare(quant, page):
        """Which of repetition, forcing and cache length changes the logits."""
        for a, b in (("free", "free-again"), ("free", "forced"), ("free", "free-short"), ("free-short", "forced-short"), ("free", "forced-short")):
            one, two = (f"capacity-{n}-{quant}-{Path(page).stem}" for n in (a, b))
            if one in done and two in done:
                count = shared(done[one]["tokens"], done[two]["tokens"])
                rows.add("capacity", quant=quant, page=page, pair=[a, b], kv_slots=[done[one]["kv_slots"], done[two]["kv_slots"]],
                         **bits(logits(one, count), logits(two, count)))
        for path in scratch.glob(f"capacity-*-{quant}-{Path(page).stem}"):
            shutil.rmtree(path)

    for i, case in enumerate(cases):
        name, page, ref = key(case), case["page"], refs[case["page"]]["tokens"]
        if left() < need(case):
            rows.add("skipped", case=name)
        else:
            env, dump = dict(case["env"]), scratch / name if case["dump"] else None
            if case["forced"]:
                ids = scratch / f"{name}.ids"
                ids.write_text(" ".join(map(str, ref + [native_run.IM_END] * ((replay.CAP - len(ref)) * (case["forced"] == "padded")))))
                env["CRISPEMBED_QWEN2VL_FORCE_IDS"] = str(ids)
            if dump:
                dump.mkdir()
                env.update(CRISPEMBED_QWEN2VL_STAGE_DUMP=str(dump), CRISPEMBED_QWEN2VL_STAGE_DUMP_STEPS=str(replay.CAP),
                           CRISPEMBED_DUMP_PATCHES=str(dump / "patches.bin"))
            command = [cli, "-m", files[case["quant"]], "--ocr", images[case["source"] or page], "-t", "4", *case["args"]]
            log = out / "logs" / f"{name}.log"
            code, text, spent, peak = native_run.execute(command, env, log, min(900, left()))
            try:
                if code:
                    raise ValueError(f"exit {code}")
                data = log.read_text(errors="replace")
                found, text = native_run.parse(data), text.decode("utf-8", "replace").removesuffix("\n")
                got = found["tokens"]
                done[name] = dict(tokens=got, kv_slots=native_run.scores(data)[0])
                rows.add("case", case=name, env=env, args=case["args"], seconds=spent, peak_bytes=peak, **found, text=text,
                         kv_slots=done[name]["kv_slots"], eos=bool(got) and got[-1] == native_run.IM_END,
                         first_difference=native_run.differs_at(got, ref), cer=pages.cer(text, labels[page]),
                         edits=pages.edits(text, labels[page], 40))
            except Exception as error:
                rows.add("error", case=name, seconds=spent, error=f"{type(error).__name__}: {error}"[:300])
        if case["group"] != "form" and (i + 1 == len(cases) or cases[i + 1]["group"] != case["group"] or
                                        (cases[i + 1]["quant"], cases[i + 1]["page"]) != (case["quant"], page)):
            try:
                if case["group"] == "capacity":
                    compare(case["quant"], page)
                elif case["group"] == "pixels" and case["quant"] == native_run.QUANTS[-1] and source and left() > 240:
                    with (out / "pixels.log").open("wb") as log:
                        code = sp.run([python, __file__, "--pixels", scratch, out, folder, source], stdout=log, stderr=sp.STDOUT,
                                      timeout=min(900, left() - 60)).returncode
                    rows.add("pixels_exit", code=code)
            except Exception as error:
                rows.add("error", case=f"after {name}", error=f"{type(error).__name__}: {error}"[:300])
    rows.add("done", counts=replay.count([r["kind"] for r in native_run.read(rows.path)]), seconds=round(time.monotonic() - begin, 1))


def pixels(scratch, out, folder, source):
    """Original model on the original and on the native pixel values, at the same reference tokens."""
    import numpy as np
    from PIL import Image
    import torch
    import transformers
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    scratch, rows, tokens = Path(scratch), native_run.Rows(Path(out) / "defaults.jsonl"), native_run.plan()["references"][FORM]["tokens"]
    proc = transformers.AutoProcessor.from_pretrained(source, use_fast=False)
    batch = replay.adapter(proc, {FORM: Image.open(native_run.image(folder, FORM)).convert("RGB")}, "cpu")["inputs"](FORM)
    want, grid, values = batch["pixel_values"], batch["image_grid_thw"][0].tolist(), {}
    values["original"] = want
    for name in ("native", "resized"):
        dump = scratch / f"pixels-forced-{name}-q8_0-simple_form/patches.bin"
        head = np.fromfile(dump, dtype=np.int32, count=4).tolist()
        got = torch.from_numpy(np.fromfile(dump, dtype=np.float32, offset=16).reshape(head[:2]))
        if got.shape != want.shape or [1, *head[2:]] != grid or got.dtype != want.dtype:
            raise ValueError(f"{name}: patches {head} do not fit {list(want.shape)} {want.dtype} on {grid}")
        # Each row is channel, frame, row, column. Exchanging rows and columns shows what a wrong layout would cost.
        swapped = got.reshape(-1, 3, 2, 16, 16).transpose(3, 4).reshape(got.shape)
        gap, wrong = ((x - want).abs() * 127.5 for x in (got, swapped))
        rows.add("patches", source=name, shape=list(got.shape), grid=grid, max_levels=round(float(gap.max()), 4),
                 mean_levels=round(float(gap.mean()), 5), changed_share=round(float((gap > 0.5).float().mean()), 6),
                 swapped_mean_levels=round(float(wrong.mean()), 3))
        values[name] = got
    model = transformers.Qwen3VLForConditionalGeneration.from_pretrained(source, dtype=torch.float32, attn_implementation="sdpa").eval()

    def score(value):
        full = dict(batch, pixel_values=value, input_ids=torch.cat([batch["input_ids"], torch.tensor([tokens[:-1]])], 1))
        full["attention_mask"] = torch.ones_like(full["input_ids"])
        return model(**full, use_cache=False, logits_to_keep=len(tokens)).logits[0]

    arms = {f"original/{k}": score(values[k]) for k in ("original", "native")}
    arms["original/original again"] = score(want)
    for quant in native_run.QUANTS:
        for name in ("native", "resized"):
            folder = scratch / f"pixels-forced-{name}-{quant}-simple_form"
            if (folder / f"c0_decode{len(tokens) - 1}_logits.f32").is_file():
                arms[f"{quant}/{name}"] = torch.from_numpy(native_run.native_logits(folder, len(tokens)))
    differ = sum(a != b for a, b in zip(arms["original/original"].argmax(-1).tolist(), tokens))
    rows.add("pixel_reference", positions=len(tokens), differences=differ, torch=torch.__version__, transformers=transformers.__version__)
    pairs = [("original/original", b) for b in arms if b != "original/original"]
    pairs += [("original/native", f"{q}/native") for q in native_run.QUANTS if f"{q}/native" in arms]
    for a, b in pairs:
        cos = torch.nn.functional.cosine_similarity(arms[a].double(), arms[b].double(), dim=-1)
        rows.add("pixel_logits", pair=[a, b], below_097=(cos < 0.97).nonzero().flatten().tolist(), worst=int(cos.argmin()),
                 **replay.compare_logits(arms[a], arms[b]))


def check(rows):
    """Errors that void the run, required cases it lacks, and other gaps or differences."""
    bad, missing, notes, cases, refs = [], [], [], {key(c): c for c in plan()}, native_run.plan()["references"]
    first = json.loads((HERE.parent / "native.json").read_text())
    kinds = [r["kind"] for r in rows]
    if kinds.count("setup") != 1 or kinds.count("done") != 1 or kinds[-1] != "done":
        return ["no single setup row or no completion row at the end"], missing, notes
    if rows[-1]["counts"] != replay.count(kinds[:-1]):
        bad.append("completion row disagrees with the rows received")
    setup = next(r for r in rows if r["kind"] == "setup")
    pins = native_run.plan()["images_sha256"]
    if setup["weights"] != list(replay.WEIGHTS) or setup["weight_files_sha256"] != replay.SHA or setup["planned"] != list(cases) or \
            any(v != pins[p] for p, v in setup["images_sha256"].items() if p != RESIZED):
        bad.append("setup differs from the plan")
    notes += [f"{k} differs from the first run: {setup[k]}" for k in ("cli_sha256", "cpu") if setup[k] != first["setup"][k]]
    got = [r["case"] for r in rows if r["kind"] == "case"]
    if len(got) != len(set(got)):
        bad.append("repeated cases")
    for name in cases:
        if name not in got:
            (missing if cases[name]["group"] in REQUIRED else notes).append(f"no result: {name}")
    before = {(c["mode"], c["quant"], c["page"]): c for c in first["cases"]}
    for r in rows:
        if r["kind"] == "error" or r["kind"] == "pixels_exit" and r["code"]:
            notes.append(f"failed step: {r}")
        if r["kind"] != "case":
            continue
        name, case = r["case"], cases[r["case"]]
        env = {k: v for k, v in r["env"].items() if k in (BAN, PIXELS, GUARD)}
        others = set(r["env"]) - set(env)
        extra = ({"CRISPEMBED_QWEN2VL_FORCE_IDS"} if case["forced"] else set()) | \
            ({"CRISPEMBED_QWEN2VL_STAGE_DUMP", "CRISPEMBED_QWEN2VL_STAGE_DUMP_STEPS", "CRISPEMBED_DUMP_PATCHES"} if case["dump"] else set())
        if env != case["env"] or r["args"] != case["args"] or others != extra:
            bad.append(f"{name}: other settings")
        ref = refs[case["page"]]
        if case["forced"] and r["tokens"] != ref["tokens"]:
            bad.append(f"{name}: did not follow the reference")
        cap = int(case["args"][-1]) if case["args"] else native_run.CAP_DEFAULT
        if not case["forced"] and not r["eos"] and len(r["tokens"]) != cap and not r["repetition_stop"]:
            bad.append(f"{name}: stopped without EOS below the cap")
        if r["grid"] != ref["grid"]:
            bad.append(f"{name}: grid {r['grid']} instead of {ref['grid']}")
        if case["like"]:
            old = before[case["like"], case["quant"], case["page"]]
            if (pages.sha(r["tokens"]), pages.sha(r["text"].encode())) != (old["tokens_sha256"], old["text_sha256"]):
                notes.append(f"{name}: tokens or text differ from the first run")
    return bad, missing, notes


def reduce(log, receipt, folder):
    rows, receipt = native_run.read(log), json.loads(Path(receipt).read_text())
    bad, missing, notes = check(rows)
    if bad:
        raise ValueError("run rejected: " + "; ".join(bad))
    if receipt["outputs"]["defaults.jsonl"] != pages.sha(Path(log).read_bytes()):
        raise ValueError("the rows are not the ones in the worker's receipt")
    cases, setup = {key(c): c for c in plan()}, next(r for r in rows if r["kind"] == "setup")
    strip = lambda r, *drop: {k: v for k, v in r.items() if k not in ("kind", *drop)}
    out = dict(schema="crispembed.qwen3vl-native-defaults.v1", complete=not missing, missing=missing, notes=notes,
               rows_sha256=receipt["outputs"]["defaults.jsonl"],
               worker={k: receipt.get(k) for k in ("base", "overlay_commit", "ggml", "seconds", "toolchain", "ccache", "steps")},
               setup=strip(setup, "planned"), counts=rows[-1]["counts"], cases=[])
    texts = {r["case"]: r["text"] for r in rows if r["kind"] == "case"}
    for r in rows:
        if r["kind"] != "case":
            continue
        case = cases[r["case"]]
        row = {k: case[k] for k in ("group", "name", "quant", "page", "source", "forced")}
        row.update(env={k: v for k, v in r["env"].items() if k in (BAN, PIXELS, GUARD)}, args=r["args"])
        row.update({k: r[k] for k in ("first_difference", "eos", "repetition_stop", "cer", "edits", "kv_slots", "grid", "seconds", "peak_bytes")})
        row.update(count=len(r["tokens"]), tokens_sha256=pages.sha(r["tokens"]), text_sha256=pages.sha(r["text"].encode()))
        if not case["forced"]:
            row["tokens"] = r["tokens"]
        if case["page"] == RECEIPT and not case["forced"]:
            label = amounts(native_run.truth(folder, RECEIPT))
            row["amounts"] = dict(label=len(label), found=len(amounts(r["text"])), changed=changes(label, amounts(r["text"])))
        out["cases"].append(row)
    pair = [f"{n}-q8_0-{Path(RECEIPT).stem}" for n in ("repeat-shipped", "ban-shipped-ban0")]
    if all(n in texts for n in pair):
        out["ban_receipt"] = pages.edits(texts[pair[0]], texts[pair[1]], 40)
    for kind in ("capacity", "patches", "pixel_reference", "pixel_logits"):
        out[kind] = [strip(r) for r in rows if r["kind"] == kind]
    return out


def write(data):
    """One line per row."""
    lists = [k for k, v in data.items() if isinstance(v, list) and k not in ("missing", "notes")]
    head = json.dumps({k: v for k, v in data.items() if k not in lists}, indent=1, ensure_ascii=False)
    line = lambda v: "  " + json.dumps(v, ensure_ascii=False)
    return head[:-2] + "".join(f',\n "{k}": [\n' + ",\n".join(map(line, data[k])) + "\n ]" for k in lists) + "\n}\n"


def tables(data):
    stop = lambda c: "EOS" if c["eos"] else "guard" if c["repetition_stop"] else "cap"
    cases = [[c["group"], c["name"], c["quant"], c["page"], f"{c['cer']:.4f}", c["edits"]["count"], c["count"], stop(c), c["kv_slots"], c["seconds"]]
             for c in data["cases"] if not c["forced"]]
    slots = [[r["quant"], r["page"], " / ".join(r["pair"]), " / ".join(map(str, r["kv_slots"])), f"{r['identical']} of {r['positions']}",
              r["max_abs"], r["choices_changed"]] for r in data["capacity"]]
    form = [[" vs ".join(r["pair"]), f"{r['cos_min']:.4f}", f"{r['cos_mean']:.4f}", len(r["below_097"]), r["flips"], r["max_abs"]] for r in data["pixel_logits"]]
    return (pages.table(["Group", "Case", "File", "Page", "CER", "Edits", "Tokens", "Stop", "KV slots", "Seconds"], cases),
            pages.table(["File", "Page", "Pair", "KV slots", "Identical positions", "Max difference", "Changed choices"], slots),
            pages.table(["Pair", "Lowest cosine", "Mean", "Below 0.97", "Changed choices", "Max difference"], form))


if __name__ == "__main__":
    mode, args = (sys.argv[1:2] or [""])[0], sys.argv[2:]
    if mode == "--fetch":
        native_run.fetch()
    elif mode == "--run":
        run(*args)
    elif mode == "--pixels":
        pixels(*args)
    elif mode == "--check":
        bad, missing, notes = check(native_run.read(args[0]))
        print(json.dumps(dict(rejected=bad, missing=missing, notes=notes), indent=1))
        sys.exit(bool(bad) or 2 * bool(missing))
    elif mode == "--reduce":
        sys.stdout.write(write(reduce(*args)))
    else:
        print("\n\n".join(tables(json.loads((HERE / "defaults.json").read_text()))))
