"""Native CLI replay of the published Qwen3-VL 2B files on the eight simulated pages.

Each case is one `crispembed --ocr` process on the pinned image bytes. Nothing is copied from the
reference: text comes from stdout, token IDs from the runtime's own log. The rows go to native.jsonl
in the order they finish, all Q8_0 pages first, so that a short run still answers the main question.

    python native_run.py --fetch                                                download the pinned files
    python native_run.py --run CLI PAGES_DIR SCRATCH OUT SECONDS REF_PYTHON     on the CPU worker
    python native_run.py --reference SCRATCH OUT PAGES_DIR SOURCE_DIR           (called by --run)
    python native_run.py --check native.jsonl
    python native_run.py --reduce native.jsonl receipt.json > native.json
    python native_run.py                                                        print the tables
"""
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess as sp
import sys
import time

import pages
import replay

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
FORMS = ROOT / "tests/regression/images/cc0"
QUANTS = ("q8_0", "q4_k")
CONTROL = "simple_form.png"
VOCAB, HIDDEN = 151936, 2048
IM_END, END_OF_TEXT = replay.EOS
# Settings that differ from the shipped defaults, with those defaults (src/qwen2vl_ocr.cpp, generation_bounds.h).
MATCHED = {"CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM": ("0", "3"), "CRISPEMBED_QWEN2VL_MAX_PIXELS": (str(replay.PAGE_PIXELS), "16777216"),
           "CRISPEMBED_VLM_REPEAT_STOP": ("0", "200")}
CAP_DEFAULT = 2048
# Default decoding on the same pixels. The two forms are below the pixel limit, so for them this is the plain default.
SHIPPED = ("CRISPEMBED_QWEN2VL_MAX_PIXELS",)
UNMATCHED = ["stops on 151645 only, the simulation also on 151643", "stb_image decoder and native bicubic resize instead of PIL",
             "ggml CPU kernels and F16 KV cache instead of PyTorch float32",
             "forced runs of 6f39192c0 used a shorter KV cache than the free runs, which shifts their logits (score_shift)"]


def plan():
    return json.loads((HERE / "followup-cases.json").read_text())


def names():
    return list(json.loads((HERE / "pages.json").read_text())["pages"])


def image(folder, page):
    path = (FORMS if page in replay.FORMS else Path(folder)) / page
    if pages.sha(path.read_bytes()) != plan()["images_sha256"][page]:
        raise ValueError(f"{page}: image differs from its pin")
    return path


def truth(folder, page):
    if page in replay.FORMS:
        text = next(r["text"] for r in json.loads((FORMS / "ground_truth.json").read_text())["records"] if r["file"] == page)
    else:
        text = (Path(folder) / page).with_suffix(".txt").read_text()
    if pages.sha(text.encode()) != json.loads((HERE / "pages.json").read_text())["truth_sha256"][page]:
        raise ValueError(f"{page}: label differs from its pin")
    return text


def profile(mode, dump=None, forced=None):
    """Extra environment and arguments of one case."""
    keys = SHIPPED if mode == "shipped" else MATCHED
    env = {k: MATCHED[k][0] for k in keys}
    args = [] if mode == "shipped" else ["--ocr-prompt", replay.PAGE_PROMPT, "--ocr-max-tokens", str(replay.CAP)]
    if dump:
        env.update(CRISPEMBED_QWEN2VL_STAGE_DUMP=str(dump), CRISPEMBED_QWEN2VL_STAGE_DUMP_STEPS=str(replay.CAP),
                   CRISPEMBED_DUMP_PATCHES=str(dump / "patches.bin"), QWEN_DBG="1")
    if forced:
        env["CRISPEMBED_QWEN2VL_FORCE_IDS"] = str(forced)
    return env, args


def parse(log):
    """What the runtime reports about itself."""
    tokens = [(int(i), int(t)) for i, t in re.findall(r"^\s*gen\[(\d+)\]: token=(-?\d+)", log, re.M)]
    if [i for i, _ in tokens] != list(range(len(tokens))):
        raise ValueError("token log has gaps")
    grid = re.search(r"(\d+)x(\d+) → (\d+)x(\d+), (\d+) patches \((\d+)x(\d+)\)", log)
    ms = {k: int(v) for k, v in re.findall(r"^\s*\[time\] (preprocess|vision|generate) (\d+)ms", log, re.M)}
    return dict(tokens=[t for _, t in tokens], grid=[1, int(grid[6]), int(grid[7])] if grid else None, ms=ms,
                input_size=[int(grid[1]), int(grid[2])] if grid else None, repetition_stop="repeat a" in log and "stopped after" in log)


def scores(log):
    """KV cache length and the score of each native choice before any forced one replaces it."""
    slots = re.search(r"backend KV cache: .*max_seq=(\d+)", log)
    return int(slots[1]) if slots else None, [float(s) for s in re.findall(r"^\s*gen\[\d+\]: token=-?\d+ score=(-?[\d.]+)", log, re.M)]


def ban_step(ids, n=3):
    """First step at which the default n-gram ban forbids the token that was chosen freely."""
    seen = set()
    for i in range(len(ids)):
        gram = tuple(ids[i - n + 1:i + 1])
        if len(gram) == n:
            if gram in seen:
                return i
            seen.add(gram)
    return None


def differs_at(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


def execute(command, env, log, limit):
    """Run one process. Returns exit code, stdout, seconds and peak resident bytes."""
    start = time.monotonic()
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("CRISPEMBED_", "QWEN"))}
    out = Path(log).with_suffix(".out")
    with open(log, "wb") as err, open(out, "wb") as text:
        proc = sp.Popen([str(c) for c in command], env=dict(clean, **env), stdout=text, stderr=err, start_new_session=True)
        while True:
            pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
            if pid:
                break
            if time.monotonic() - start > limit:
                os.killpg(proc.pid, signal.SIGKILL)
                _, status, usage = os.wait4(proc.pid, 0)
                break
            time.sleep(0.05)
    proc.returncode = os.waitstatus_to_exitcode(status)
    return proc.returncode, out.read_bytes(), round(time.monotonic() - start, 1), usage.ru_maxrss * 1024


def native_logits(folder, count):
    import numpy as np
    paths = [folder / "c0_prefill_logits_last.f32", *(folder / f"c0_decode{i}_logits.f32" for i in range(1, count))]
    rows = np.stack([np.fromfile(p, dtype=np.float32) for p in paths])
    if rows.shape != (count, VOCAB):
        raise ValueError(f"logit dump has shape {rows.shape}")
    return rows


def compare(dump, reference, count):
    import numpy as np
    import torch
    ref = torch.from_numpy(np.load(reference, mmap_mode="r")[:count].copy())
    return replay.compare_logits(ref, torch.from_numpy(native_logits(dump, count)))


class Rows:
    def __init__(self, path):
        self.path = Path(path)

    def add(self, kind, **row):
        with self.path.open("a") as f:
            f.write(json.dumps(dict(kind=kind, **row)) + "\n")
        shown = {k: v for k, v in row.items() if k not in ("tokens", "text", "command")}
        print(kind, json.dumps(shown)[:600], flush=True)


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def fetch():
    """Download into the Hugging Face cache, native files first."""
    from huggingface_hub import hf_hub_download, snapshot_download
    files = {}
    for q in QUANTS:
        files[q] = hf_hub_download(replay.WEIGHTS[0], f"qwen3-vl-2b-{q}.gguf", revision=replay.WEIGHTS[1])
        with open(files[q], "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != replay.SHA[q]:
                raise ValueError(f"{q}: weights differ from their pin")
    try:
        source = snapshot_download(replay.SOURCE[0], revision=replay.SOURCE[1],
                                   allow_patterns=["*.safetensors", "*.json", "merges.txt", "chat_template.jinja"])
    except Exception as error:  # the native rows do not need it
        source = None
        print(f"source: {type(error).__name__}: {error}"[:300], flush=True)
    return files, source


def run(cli, folder, scratch, out, seconds, ref_python):
    begin, scratch, out = time.monotonic(), Path(scratch), Path(out)
    left = lambda: float(seconds) - (time.monotonic() - begin)
    rows, refs = Rows(out / "native.jsonl"), plan()["references"]
    (out / "logs").mkdir()
    files, source = fetch()
    if not source:
        rows.add("error", step="source", error="the original model could not be downloaded")
    images = {p: image(folder, p) for p in refs}
    labels = {p: truth(folder, p) for p in refs}
    cpu = next((l.split(":")[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name")), "?")
    rows.add("setup", weights=replay.WEIGHTS, weight_files_sha256=replay.SHA, images_sha256={p: plan()["images_sha256"][p] for p in refs},
             cli_sha256=pages.sha(Path(cli).read_bytes()), cpu=cpu, threads=4, matched={k: v[0] for k, v in MATCHED.items()},
             prompt=replay.PAGE_PROMPT, cap=replay.CAP, seconds=round(time.monotonic() - begin, 1))
    ids = {}

    def case(mode, quant, page, need, forced=None):
        key = dict(mode=mode, quant=quant, page=page)
        if left() < need:
            return rows.add("skipped", **key)
        name = f"{mode}-{quant}-{Path(page).stem}"
        dump = scratch / name if mode in ("free", "forced") else None
        if dump:
            dump.mkdir()
        env, args = profile(mode, dump, forced)
        command = [cli, "-m", files[quant], "--ocr", images[page], "-t", "4", *args]
        code, text, spent, peak = execute(command, env, out / "logs" / f"{name}.log", min(900, left()))
        try:
            if code:
                raise ValueError(f"exit {code}")
            found = parse((out / "logs" / f"{name}.log").read_text(errors="replace"))
            got, ref = found["tokens"], refs[page]["tokens"]
            text = text.decode("utf-8", "replace").removesuffix("\n")
            row = dict(env=env, args=args, seconds=spent, peak_bytes=peak, **found, text=text, eos=bool(got) and got[-1] == IM_END,
                       second_stop_id_at=got.index(END_OF_TEXT) if END_OF_TEXT in got else None)
            if dump:
                row["prompt_tokens"] = (dump / "c0_prefill_final_norm.f32").stat().st_size // (4 * HIDDEN)
            if mode != "forced":
                ids[mode, quant, page] = got
                row.update(exact=got == ref, first_difference=differs_at(got, ref), cer=pages.cer(text, labels[page]),
                           label_edits=pages.edits(text, labels[page])["count"])
            rows.add("case", **key, **row)
        except Exception as error:
            rows.add("error", step="case", **key, seconds=spent, error=f"{type(error).__name__}: {error}"[:300])

    case("plain", "q8_0", CONTROL, 60)
    for quant in QUANTS:
        for page in refs:
            case("free", quant, page, 240)
    if source and left() > 600:
        with (out / "reference.log").open("wb") as log:
            try:
                code = sp.run([ref_python, __file__, "--reference", scratch, out, folder, source], stdout=log, stderr=sp.STDOUT,
                              timeout=min(1800, left() - 60)).returncode
            except sp.TimeoutExpired:
                code = 124
        rows.add("reference_exit", code=code)
    ready = {r["page"] for r in read(rows.path) if r["kind"] == "reference"}

    def logits(mode, quant, page, count):
        row = compare(scratch / f"{mode}-{quant}-{Path(page).stem}", scratch / "reference" / f"{page}.npy", count)
        rows.add("logits", quant=quant, page=page, source=mode, complete=count == len(refs[page]["tokens"]), **row)

    short = sorted(refs, key=lambda p: len(refs[p]["tokens"]))
    for quant in QUANTS:
        for page in short:
            got, ref = ids.get(("free", quant, page)), refs[page]["tokens"]
            if page not in ready or got is None:
                continue
            try:
                if got == ref:
                    logits("free", quant, page, len(ref))
                    continue
                forced = scratch / f"{page}.ids"
                # The runtime sizes its KV cache by the list, and the cache length changes the attention sums
                # (see score_shift). Padding after the final stop token keeps the length of the free run.
                forced.write_text(" ".join(map(str, ref + [IM_END] * (replay.CAP - len(ref)))))
                case("forced", quant, page, 240, forced)
                done = (scratch / f"forced-{quant}-{Path(page).stem}" / f"c0_decode{len(ref) - 1}_logits.f32").is_file()
                # Without the forced run, only the shared history up to the first difference is comparable.
                logits(*(("forced", quant, page, len(ref)) if done else ("free", quant, page, min(differs_at(got, ref) + 1, len(got), len(ref)))))
            except Exception as error:
                rows.add("error", step="logits", quant=quant, page=page, error=f"{type(error).__name__}: {error}"[:300])
    for quant in QUANTS:
        for page in short:
            got = ids.get(("free", quant, page))
            if got is not None and ban_step(got) is not None:
                case("shipped", quant, page, 240)
    rows.add("done", counts=replay.count([r["kind"] for r in read(rows.path)]), seconds=round(time.monotonic() - begin, 1))


def reference(scratch, out, folder, source):
    """Original model on this CPU: its logits on the pinned history, its pixels against the native ones."""
    import numpy as np
    from PIL import Image
    import torch
    import transformers
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    scratch, rows, refs = Path(scratch), Rows(Path(out) / "native.jsonl"), plan()["references"]
    (scratch / "reference").mkdir()
    proc = transformers.AutoProcessor.from_pretrained(source, use_fast=False)
    photos = {p: Image.open(image(folder, p)).convert("RGB") for p in refs}
    tools = replay.adapter(proc, photos, "cpu")
    for r in [r for r in read(rows.path) if r["kind"] == "case" and r["mode"] == "free"]:
        rows.add("decoded", quant=r["quant"], page=r["page"], same=tools["decode"](r["tokens"]) == r["text"],
                 edits=pages.edits(r["text"], tools["decode"](refs[r["page"]]["tokens"])))
    batches, sha = {}, lambda t: pages.sha(t.numpy().tobytes())
    for page in refs:
        batch = batches[page] = tools["inputs"](page)
        dump = scratch / f"free-q8_0-{Path(page).stem}" / "patches.bin"
        row = dict(page=page, grid=batch["image_grid_thw"][0].tolist(), prompt_tokens=batch["input_ids"].shape[1],
                   input_ids_sha256=sha(batch["input_ids"]), pixel_values_sha256=sha(batch["pixel_values"]))
        if dump.is_file():
            head = np.fromfile(dump, dtype=np.int32, count=4)
            native = np.fromfile(dump, dtype=np.float32, offset=16).reshape(head[0], head[1])
            want = batch["pixel_values"].numpy()
            if native.shape == want.shape:
                gap = np.abs(native - want) * 127.5  # both are normalized with mean and deviation 0.5
                row["pixels"] = dict(max_levels=round(float(gap.max()), 2), mean_levels=round(float(gap.mean()), 5),
                                     changed_share=round(float((gap > 0.5).mean()), 6))
        rows.add("inputs", **row)
    model = transformers.Qwen3VLForConditionalGeneration.from_pretrained(source, dtype=torch.float32, attn_implementation="sdpa").eval()
    for page, batch in batches.items():
        start, tokens = time.monotonic(), refs[page]["tokens"]
        full = dict(batch, input_ids=torch.cat([batch["input_ids"], torch.tensor([tokens[:-1]])], 1))
        full["attention_mask"] = torch.ones_like(full["input_ids"])
        logits = model(**full, use_cache=False, logits_to_keep=len(tokens)).logits[0]
        np.save(scratch / "reference" / f"{page}.npy", logits.numpy())
        differ = sum(a != b for a, b in zip(logits.argmax(-1).tolist(), tokens))
        rows.add("reference", page=page, exact=differ == 0, differences=differ, positions=len(tokens), torch=torch.__version__,
                 transformers=transformers.__version__, seconds=round(time.monotonic() - start, 1))


def check(rows):
    """Errors that void the run, planned rows it lacks, and differences from the simulation's profile."""
    bad, missing, notes, cases, refs = [], [], [], plan(), plan()["references"]
    kinds = [r["kind"] for r in rows]
    if kinds.count("setup") != 1 or kinds.count("done") != 1 or kinds[-1] != "done":
        bad.append("no single setup row or no completion row at the end")
    elif rows[-1]["counts"] != replay.count(kinds[:-1]):
        bad.append("completion row disagrees with the rows received")
    for r in rows:
        if r["kind"] == "setup":
            want = dict(weights=list(replay.WEIGHTS), weight_files_sha256=replay.SHA, prompt=replay.PAGE_PROMPT, cap=replay.CAP,
                        images_sha256={p: cases["images_sha256"][p] for p in refs}, matched={k: v[0] for k, v in MATCHED.items()})
            bad += [f"setup {k} differs" for k, v in want.items() if r[k] != v]
        if r["kind"] == "error":
            missing.append(f"error: {r}")
    seen = [(r["mode"], r["quant"], r["page"]) for r in rows if r["kind"] == "case"]
    if len(seen) != len(set(seen)):
        bad.append("repeated cases")
    want = [("plain", "q8_0", CONTROL), *(("free", q, p) for q in QUANTS for p in refs)]
    missing += [f"case: {' '.join(c)}" for c in want if c not in seen]
    free = {(r["quant"], r["page"]): r for r in rows if r["kind"] == "case" and r["mode"] == "free"}
    for r in rows:
        if r["kind"] != "case":
            continue
        name, ref = f"{r['mode']} {r['quant']} {r['page']}", refs[r["page"]]
        env, args = profile(r["mode"])
        if any(r["env"].get(k) != env.get(k) for k in MATCHED) or r["args"] != args:
            bad.append(f"{name}: other settings")
        if ("CRISPEMBED_QWEN2VL_FORCE_IDS" in r["env"]) != (r["mode"] == "forced"):
            bad.append(f"{name}: forced tokens do not belong here")
        if not r["tokens"] or not r["text"].strip():
            bad.append(f"{name}: no text")
        cap = CAP_DEFAULT if r["mode"] == "shipped" else replay.CAP
        if r["mode"] == "forced":
            bad += [] if r["tokens"] == ref["tokens"] else [f"{name}: did not follow the reference"]
        elif not r["eos"] and len(r["tokens"]) != cap and not r["repetition_stop"]:
            bad.append(f"{name}: stopped without EOS below the cap")
        if r["grid"] != ref["grid"]:
            notes.append(f"{name}: grid {r['grid']} instead of {ref['grid']}")
        if r["mode"] == "plain" and ("q8_0", r["page"]) in free and any(r[k] != free["q8_0", r["page"]][k] for k in ("tokens", "text")):
            notes.append(f"{name}: writing the dumps changes the output")
    first = json.loads((HERE / "followup.json").read_text())["references"]
    inputs, refrows = ({r["page"]: r for r in rows if r["kind"] == k} for k in ("inputs", "reference"))
    for page in refs:
        if page not in inputs or page not in refrows:
            missing.append(f"reference: {page}")
            continue
        notes += [f"{page}: {k} of the original processor differs from the simulation's" for k in ("input_ids_sha256", "pixel_values_sha256")
                  if inputs[page][k] != first[page][k]]
        if not refrows[page]["exact"]:
            notes.append(f"{page}: the original model on this CPU prefers {refrows[page]['differences']} other tokens")
        notes += [f"{q} {page}: {free[q, page]['prompt_tokens']} prompt tokens instead of {inputs[page]['prompt_tokens']}" for q in QUANTS
                  if (q, page) in free and free[q, page]["prompt_tokens"] != inputs[page]["prompt_tokens"]]
    scored = {(r["quant"], r["page"]): r for r in rows if r["kind"] == "logits"}
    for q, p in ((q, p) for q in QUANTS for p in refs):
        if (q, p) not in scored or not scored[q, p]["complete"]:
            missing.append(f"logits: {q} {p}")
        elif scored[q, p]["positions"] != len(refs[p]["tokens"]):
            bad.append(f"logits {q} {p}: wrong number of positions")
    decoded = {(r["quant"], r["page"]): r["same"] for r in rows if r["kind"] == "decoded"}
    notes += [f"{q} {p}: stdout is not the original tokenizer's text of the same tokens" for (q, p), same in decoded.items() if not same]
    missing += [f"decoded: {q} {p}" for q, p in free if (q, p) not in decoded]
    return bad, missing, notes


def reduce(log, receipt):
    rows = read(log)
    bad, missing, notes = check(rows)
    if bad:
        raise ValueError("native run rejected: " + "; ".join(bad))
    first, second = (json.loads((HERE / f"{n}.json").read_text()) for n in ("pages", "followup"))
    receipt = json.loads(Path(receipt).read_text())
    if receipt["outputs"]["native.jsonl"] != pages.sha(Path(log).read_bytes()):
        raise ValueError("the rows are not the ones in the worker's receipt")
    one = {r["kind"]: r for r in rows}
    texts = {(r["mode"], r["quant"], r["page"]): r["text"] for r in rows if r["kind"] == "case"}

    def log_scores(*key):
        name = f"logs/{key[0]}-{key[1]}-{Path(key[2]).stem}.log"
        data = (Path(log).parent / name).read_bytes()
        if receipt["outputs"][name] != pages.sha(data):
            raise ValueError(f"{name} is not the one in the worker's receipt")
        return scores(data.decode(errors="replace"))

    against = {(r["quant"], r["page"]): r["edits"] for r in rows if r["kind"] == "decoded"}
    out = dict(schema="crispembed.qwen3vl-native-pages.v1", execution="native ggml CPU, one CLI process per page", complete=not missing,
               missing=missing, mismatches=notes, unmatched=UNMATCHED, rows_sha256=receipt["outputs"]["native.jsonl"],
               worker={k: receipt.get(k) for k in ("base", "overlay_commit", "ggml", "seconds", "toolchain", "ccache")},
               setup={k: v for k, v in one["setup"].items() if k != "kind"}, defaults={k: v[1] for k, v in MATCHED.items()},
               cap_default=CAP_DEFAULT, counts=one["done"]["counts"],
               pages={p: {} for p in names()}, cases=[])
    for r in rows:
        if r["kind"] == "inputs":
            out["pages"][r["page"]].update({k: r[k] for k in ("grid", "prompt_tokens", "pixels") if k in r})
        if r["kind"] == "reference":
            out["pages"][r["page"]].update(reference_differences=r["differences"], reference_seconds=r["seconds"])
        if r["kind"] != "case" or r["mode"] == "forced":
            continue
        q, p = r["quant"], r["page"]
        row = {k: r[k] for k in ("mode", "quant", "page", "exact", "first_difference", "eos", "second_stop_id_at", "repetition_stop", "cer",
                                 "label_edits", "seconds", "ms", "peak_bytes")}
        row.update(kv_slots=log_scores(r["mode"], q, p)[0], tokens=len(r["tokens"]),
                   tokens_sha256=pages.sha(r["tokens"]), text_sha256=pages.sha(r["text"].encode()))
        if r["mode"] == "free":
            row.update(ban_step=ban_step(r["tokens"]), edits_against_original=against.get((q, p)))
            for data in (first, second):
                sim = data["arms"].get(q, {}).get(p, {}).get("text")
                if sim:
                    row["simulated"] = dict(same_tokens=sim["tokens_sha256"] == row["tokens_sha256"], cer=sim["cer"], generated=sim["start"] is not None)
        if r["mode"] == "shipped":
            row["edits_against_free"] = pages.edits(r["text"], texts["free", q, p])
        out["cases"].append(row)
    out["logits"] = [{k: v for k, v in r.items() if k != "kind"} for r in rows if r["kind"] == "logits"]
    for row in out["logits"]:
        q, p = row["quant"], row["page"]
        if row["source"] == "forced":
            # Free and forced runs see the same history before the first different choice.
            (slots, a), (short, b) = log_scores("free", q, p), log_scores("forced", q, p)
            stop = next(c["first_difference"] for c in out["cases"] if (c["mode"], c["quant"], c["page"]) == ("free", q, p))
            gaps = [round(abs(x - y), 2) for x, y in zip(a[:stop], b[:stop])]
            row["score_shift"] = dict(kv_slots=[slots, short], steps=stop, changed=sum(g > 0 for g in gaps), max=max(gaps, default=0.0))
    return out


def write(data):
    """One line per case, page and logit row."""
    head = json.dumps({k: v for k, v in data.items() if k not in ("pages", "cases", "logits")}, indent=1)
    lines = lambda items: ",\n".join("  " + i for i in items)
    return (f'{head[:-2]},\n "pages": {{\n' + lines(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in data["pages"].items()) +
            "\n }," + ",".join(f'\n "{k}": [\n' + lines(map(json.dumps, data[k])) + "\n ]" for k in ("cases", "logits")) + "\n}\n")


def tables(data):
    first = json.loads((HERE / "pages.json").read_text())["pages"]
    by = {(c["mode"], c["quant"], c["page"]): c for c in data["cases"]}
    logits = {(r["quant"], r["page"]): r for r in data["logits"]}
    result, scores, cost = [], [], []
    for page, ref in first.items():
        cells = []
        for q in QUANTS:
            c = by.get(("free", q, page))
            if not c:
                cells += ["missing"] * 2
                continue
            sim = c.get("simulated")
            cells += [f"{c['cer']:.4f}" + (" exact" if c["exact"] else f" (from {c['first_difference']})") + ("" if c["eos"] else " no EOS"),
                      f"{sim['cer']:.4f}" + (" same IDs" if sim["same_tokens"] else "") + ("" if sim["generated"] else " copied") if sim else "none"]
            cost.append([page, f"`{q}`", c["tokens"], c["seconds"], round(c["ms"].get("vision", 0) / 1000, 1),
                         round(c["ms"].get("generate", 0) / 1000, 1), f"{c['peak_bytes'] / 1e9:.2f}"])
        result.append([page, f"{ref['cer']:.4f}", *cells])
        scores.append([page, ref["tokens"], *(f"{r['cos_min']:.4f} / {r['cos_first']:.4f} / {r['flips']}" + ("" if r["complete"] else f" of first {r['positions']}")
                                              if (r := logits.get((q, page))) else "missing" for q in QUANTS)])
    return (pages.table(["Page", "Original CER", "Native Q8_0", "Simulated Q8_0", "Native Q4_K", "Simulated Q4_K"], result),
            pages.table(["Page", "Tokens", "Q8_0 lowest / first cosine / changed", "Q4_K lowest / first cosine / changed"], scores),
            pages.table(["Page", "File", "Tokens", "Seconds", "Vision s", "Generate s", "Peak GB"], cost))


if __name__ == "__main__":
    mode, args = (sys.argv[1:2] or [""])[0], sys.argv[2:]
    if mode == "--fetch":
        fetch()
    elif mode == "--run":
        run(*args)
    elif mode == "--reference":
        reference(*args)
    elif mode == "--check":
        bad, missing, notes = check(read(args[0]))
        print(json.dumps(dict(rejected=bad, missing=missing, mismatches=notes), indent=1))
        sys.exit(bool(bad) or 2 * bool(missing))
    elif mode == "--reduce":
        sys.stdout.write(write(reduce(*args)))
    else:
        print("\n\n".join(tables(json.loads((HERE / "native.json").read_text()))))
