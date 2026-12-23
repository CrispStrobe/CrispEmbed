"""Matched-logit replay of the original Qwen3-VL 2B with published GGUF weights swapped in.

The pinned Transformers model runs in float32. Each arm replaces chosen matrices with the
dequantized tensors of the published Q8_0 or Q4_K file, and optionally rounds activations
like ggml's CPU kernels. All arms score the same reference tokens. This is a model of the
native runtime, not the native runtime: KV storage and kernels are not exercised.

    python replay.py --bundle OUT.py PAGES_DIR [pages]   write one self-contained script for a GPU host;
                                                 "pages" skips the fox arms that fox.json already has
    python replay.py --run DATA.json             run on the GPU host; prints one JSON row per line
    python replay.py --check RUN.log             reject a page run that is not complete
"""
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import recipes

HERE = Path(__file__).resolve().parent
SOURCE = ("Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203")
WEIGHTS = ("cstr/qwen3-vl-2b-crispembed-gguf", "acb20ce2bc93007925ef5369e69b36441ca551b2")
SHA = {"q8_0": "5671745822fa70fd8ded5d78226a4d2f51e4141cb97b9788bf6e9b4a4a704446",
       "q4_k": "3651e80aa17d973fe2b12e234eba0f5e3735e2dfc9983448b9a8c4badf3c7de7"}
PACKAGES = ["transformers==4.57.6", "gguf==0.17.1", "accelerate"]
FOX = "d139a96e514217e63970cea943e93b82a02521108ce2a2367069a14d57c87f39"
FORMS = {"simple_form.png": "3d986ec0d131e4e429127627929e12fd4845313f43849c26bb3d1231c3b038dc",
         "commons_example_receipt.png": "0b9d3b590e617f331d17cf4a622f2088693ad58ac4654a9e297afc0d8881840f"}
FOX_PROMPT = "Read this text."
PAGE_PROMPT = "Read all the text in this image. Output the exact text content only."  # src/qwen2vl_ocr.cpp default
PAGE_PIXELS = 1_000_000
CAP = 1024
EOS = (151645, 151643)
FOX_LOGITS = {785: 40.13679885864258, 2124: 36.146080017089844}  # archived CPU reference


def hf_name(name):
    """GGUF tensor name to the original parameter name (models/convert-qwen3vl-to-gguf.py)."""
    if name == "l.embed_tokens.weight":
        return "model.language_model.embed_tokens.weight"
    if name == "v.pos_embed.weight":
        return "model.visual.pos_embed.weight"
    kind, group, index, rest = name.split(".", 3)
    if kind == "l":
        ops = dict(attn_q="self_attn.q_proj", attn_k="self_attn.k_proj", attn_v="self_attn.v_proj", attn_o="self_attn.o_proj",
                   ffn_gate="mlp.gate_proj", ffn_up="mlp.up_proj", ffn_down="mlp.down_proj")
        return f"model.language_model.layers.{index}.{ops[rest.removesuffix('.weight')]}.weight"
    ops = dict(attn_qkv="attn.qkv", attn_proj="attn.proj", ffn_fc1="mlp.linear_fc1", ffn_fc2="mlp.linear_fc2",
               fc1="linear_fc1", fc2="linear_fc2")
    base = "deepstack_merger_list" if group == "deepstack" else "blocks"
    return f"model.visual.{base}.{index}.{ops[rest.removesuffix('.weight')]}.weight"


def unpack(raw, kind):
    """Dequantize rows of Q8_0 or Q4_K bytes (uint8 tensor) to float32."""
    import torch
    rows = raw.shape[0]
    if kind == "q8_0":
        b = raw.reshape(-1, 34)
        scale = b[:, :2].contiguous().view(torch.float16).float()
        return (b[:, 2:].contiguous().view(torch.int8).float() * scale).reshape(rows, -1)
    b = raw.reshape(-1, 144)
    scale = b[:, :4].contiguous().view(torch.float16).float()
    s = b[:, 4:16].reshape(-1, 3, 4)
    d, m, high = s[:, 0], s[:, 1], s[:, 2]
    sc = torch.cat([d & 0x3F, (high & 0x0F) | ((d >> 2) & 0x30)], 1).float() * scale[:, :1]
    mn = torch.cat([m & 0x3F, (high >> 4) | ((m >> 2) & 0x30)], 1).float() * scale[:, 1:]
    q = b[:, 16:].reshape(-1, 4, 32)
    q = torch.stack([q & 0x0F, q >> 4], 2).reshape(-1, 8, 32).float()
    return (q * sc[:, :, None] - mn[:, :, None]).reshape(rows, -1)


def round_input(x, kind):
    """Round activations as ggml does before a Q8_0 (32 wide) or Q4_K (256 wide) product."""
    import torch
    if kind == "q8_0":
        b = x.reshape(*x.shape[:-1], -1, 32)
        d = b.abs().amax(-1, keepdim=True) / 127
        v = b * torch.where(d > 0, 1 / d, 0)
        q = torch.sign(v) * torch.floor(v.abs() + 0.5)
        return (q * d.half().float()).reshape(x.shape)
    b = x.reshape(*x.shape[:-1], -1, 256)
    peak = b.gather(-1, b.abs().argmax(-1, keepdim=True))
    scale = torch.where(peak != 0, -127 / peak, 0)
    q = torch.round(b * scale).clamp(max=127)
    return (q * torch.where(peak != 0, 1 / scale, 0)).reshape(x.shape)


def compare_rows(ref, got):
    import torch
    ref, got = ref.double(), got.double()
    cos = torch.nn.functional.cosine_similarity(ref, got, dim=-1)
    worst = int(cos.argmin())
    return dict(cos=round(float(cos.min()), 6), below=int((cos < 0.999).sum()), rows=len(cos), worst=worst,
                norms=[round(float(ref[worst].norm()), 2), round(float(got[worst].norm()), 2)],
                max_abs=round(float((ref - got).abs().max()), 4))


def compare_logits(ref, got, chunk=128):
    """Per-position cosine, choice changes and margins on one shared token history."""
    import torch
    cos, worst, first, flips = [], 0.0, None, []
    for start in range(0, len(ref), chunk):
        a, b = ref[start:start + chunk].to(got.device).float(), got[start:start + chunk].float()
        cos += torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=-1).tolist()
        worst = max(worst, float((a - b).abs().max()))
        top, mine = a.topk(2, -1), b.argmax(-1)
        for i in (mine != top.indices[:, 0]).nonzero().flatten().tolist():
            flips.append([start + i, int(top.indices[i, 0]), int(mine[i]), round(float(top.values[i, 0] - a[i, mine[i]]), 3)])
    order = sorted(cos)
    return dict(positions=len(cos), cos_min=round(order[0], 6), cos_p05=round(order[len(order) // 20], 6),
                cos_mean=round(sum(cos) / len(cos), 6), cos_first=round(cos[0], 6), max_abs=round(worst, 3),
                flips=len(flips), first_flips=flips[:6])


def pages(folder):
    """Name to (bytes, digest) for fox, the six-page panel and two forms from another set."""
    root = HERE.parents[4]
    panel = json.loads((root / "tests/results/vlm-runtime-panel-20261220.json").read_text())["pages"]
    files = [("fox.png", root / "tests/regression/images/fox.png", FOX)]
    files += [(n, Path(folder) / n, d) for n, d in panel.items()]
    files += [(n, root / "tests/regression/images/cc0" / n, d) for n, d in FORMS.items()]
    out = {}
    for name, path, digest in files:
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"{name}: image differs from its pin")
        out[name] = data
    return out


def bundle(target, folder, part="all"):
    if part not in ("all", "pages"):
        raise ValueError(f"unknown part: {part}")
    data = dict(fox=part == "all", images={n: base64.b64encode(b).decode() for n, b in pages(folder).items()},
                reference=json.loads((HERE / "logs.json").read_text())["reference_tokens"])
    files = {"replay.py": Path(__file__).read_text(), "recipes.py": (HERE / "recipes.py").read_text(),
             "data.json": json.dumps(data)}
    Path(target).write_text(
        "import pathlib, subprocess, sys\nroot = pathlib.Path('/content/qnt'); root.mkdir()\n"
        f"for name, text in {files!r}.items():\n    (root / name).write_text(text)\n"
        "p = subprocess.Popen([sys.executable, '-u', 'replay.py', '--run', 'data.json'], cwd=root, text=True,\n"
        "                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT)\n"
        "for line in p.stdout:\n    print(line, end='', flush=True)\n"
        "code = p.wait()\nprint(f'\\nWORKER EXIT {code}', flush=True)\nsys.exit(code)\n")


def check(log, page_names):
    """Row counts of a complete page run. The Colab CLI returns 0 even when the worker fails."""
    lines = log.splitlines()
    rows = [json.loads(line[4:]) for line in lines if line.startswith("ROW {")]
    other = [line for line in lines if not line.startswith("ROW {")]
    bad = [line for line in other if line.startswith("Traceback") or re.fullmatch(r"exit [1-9]\d*", line.strip())]
    if [line for line in other if line.startswith("WORKER EXIT")] != ["WORKER EXIT 0"]:
        bad.append("no single clean worker exit")
    kinds = [row["kind"] for row in rows]
    if kinds.count("done") != 1 or kinds[-1] != "done":
        bad.append("no completion row at the end")
    elif rows[-1]["counts"] != count(kinds[:-1]):
        bad.append("completion row disagrees with the rows received")
    bad += [f"{row['kind']}: {row}" for row in rows if row["kind"] == "error"]
    for kind, key in (("fox_reference", "exact"), ("fox_restored", "identical")):
        if [row[key] for row in rows if row["kind"] == kind] != [True]:
            bad.append(f"{kind} is missing or negative")
    lengths = {row["page"]: len(row["tokens"]) for row in rows if row["kind"] == "page_reference"}
    for kind, arms in (("page_reference", (None,)), ("page", recipes.PAGE_REQUIRED), ("text", recipes.PAGE_TEXT)):
        got = [(row.get("arm"), row["page"]) for row in rows if row["kind"] == kind]
        want = {(arm, page) for arm in arms for page in page_names}
        if len(got) != len(set(got)):
            bad.append(f"{kind}: repeated rows")
        if want - set(got):
            bad.append(f"{kind}: missing {sorted(want - set(got), key=str)}")
    for row in rows:
        if row["kind"] in ("page_reference", "text") and not (row["tokens"] and row["text"].strip()):
            bad.append(f"{row['kind']}: {row['page']} has no text")
        if row["kind"] == "page" and row["logits"]["positions"] != lengths.get(row["page"]):
            bad.append(f"page: {row['arm']} {row['page']} does not cover the reference")
    if bad:
        error = ValueError("run rejected: " + "; ".join(bad))
        error.problems = bad
        raise error
    return rows[-1]["counts"]


def count(kinds):
    return {k: kinds.count(k) for k in sorted(set(kinds))}


EMITTED = []


def emit(kind, **row):
    EMITTED.append(kind)
    print("ROW " + json.dumps(dict(kind=kind, **row)), flush=True)


def adapter(proc, images, device):
    """Model inputs by page name, and text from token ids."""
    def inputs(name):
        fox = name == "fox.png"
        if not fox:
            proc.image_processor.size = {"shortest_edge": 65536, "longest_edge": PAGE_PIXELS}
            proc.image_processor.max_pixels = PAGE_PIXELS
        chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": FOX_PROMPT if fox else PAGE_PROMPT}]}]
        prompt = proc.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        return dict(proc(images=[images[name]], text=prompt, return_tensors="pt").to(device))

    return dict(inputs=inputs, decode=lambda ids: proc.tokenizer.decode(ids, skip_special_tokens=True), names=list(images))


def page_rows(page_names, inputs, decode, greedy, score, setup, left):
    """Score every arm on the reference tokens of each page, then write free-running text.

    An error is reported and the other pages go on. `check` rejects the run afterwards.
    """
    def attempt(minimum, step, **key):
        if left() < minimum:
            emit("skipped", step=step.__name__, **key)
            return
        try:
            step(**key)
        except Exception as error:  # keep the remaining pages of a run that cannot be repeated
            emit("error", step=step.__name__, error=f"{type(error).__name__}: {error}"[:300], **key)

    kept, flips = {}, {}

    def reference(page):
        batch = inputs(page)
        ids = greedy(batch, CAP)
        logits = score(batch, ids).cpu()
        kept[page] = (batch, ids, logits)
        # The uncached scores must choose the tokens that cached generation wrote.
        differ = sum(a != b for a, b in zip(logits.argmax(-1).tolist(), ids))
        emit("page_reference", page=page, grid=batch["image_grid_thw"][0].tolist(), tokens=ids, eos=ids[-1] in EOS,
             rescored_differences=differ, text=decode(ids))

    def logits(arm, page):
        batch, ids, saved = kept[page]
        row = compare_logits(saved, score(batch, ids))
        flips[arm, page] = row["first_flips"][0][0] if row["flips"] else None
        emit("page", arm=arm, act="kernel", page=page, logits=row)

    def text(arm, page):
        batch, ids, _ = kept[page]
        # Up to its first changed choice the arm writes the reference, so generation starts there.
        start = flips[arm, page]
        out = ids if start is None else ids[:start] + greedy(batch, CAP - start, ids[:start])
        emit("text", arm=arm, page=page, start=start, exact=out == ids, eos=out[-1] in EOS, tokens=out, text=decode(out))

    for page in page_names:
        attempt(200, reference, page=page)
    for arms, step in ((recipes.PAGE_REQUIRED, logits), (recipes.PAGE_TEXT, text), (recipes.PAGE_EXTRA, logits)):
        for arm in arms:
            if left() > 60:
                setup(recipes.PAGE_ARMS[arm], "kernel")
            for page in kept:
                # A text without a changed choice copies the reference and needs no generation.
                copied = step is text and flips.get((arm, page), 0) is None
                attempt(5 if copied else 90 if step is text else 60, step, arm=arm, page=page)


def load(path):
    """Fetch pinned inputs on the GPU host."""
    start = time.monotonic()
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *PACKAGES])
    from concurrent.futures import ThreadPoolExecutor
    import io
    import gguf
    from huggingface_hub import hf_hub_download, snapshot_download
    from PIL import Image
    import torch
    import transformers
    from safetensors import safe_open

    def fetch(q):
        file = hf_hub_download(WEIGHTS[0], f"qwen3-vl-2b-{q}.gguf", revision=WEIGHTS[1])
        with open(file, "rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != SHA[q]:
                raise ValueError(f"{q}: weights differ from their pin")
        return file

    with ThreadPoolExecutor() as pool:
        jobs = {q: pool.submit(fetch, q) for q in SHA}
        folder = pool.submit(snapshot_download, SOURCE[0], revision=SOURCE[1], allow_patterns=[
            "*.safetensors", "*.json", "merges.txt", "chat_template.jinja"]).result()
        files = {q: job.result() for q, job in jobs.items()}
    data = json.loads(Path(path).read_text())
    images = {n: Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB") for n, b in data["images"].items()}
    proc = transformers.AutoProcessor.from_pretrained(folder, use_fast=False)
    model = transformers.Qwen3VLForConditionalGeneration.from_pretrained(
        folder, dtype=torch.float32, attn_implementation="sdpa", device_map="cuda").eval()
    quant = {q: {t.name: t for t in gguf.GGUFReader(f).tensors if t.tensor_type.name.startswith("Q")} for q, f in files.items()}
    where = {k: s for s in (safe_open(f, "pt") for f in sorted(Path(folder).glob("*.safetensors"))) for k in s.keys()}

    emit("setup", seconds=round(time.monotonic() - start, 1), gpu=torch.cuda.get_device_name(), torch=torch.__version__,
         transformers=transformers.__version__, source=SOURCE, weights=WEIGHTS)
    return dict(model=model, quant=quant, original=lambda n: where[n].get_tensor(n), gold=data["reference"],
                logits=FOX_LOGITS, start=start, fox_arms=recipes.fox_arms() if data["fox"] else [],
                **adapter(proc, images, "cuda"))


def measure(model, quant, original, inputs, names, decode, gold, logits, start, limit, fox_arms):
    import torch
    left = lambda: limit - (time.monotonic() - start)
    device = model.device
    page_names, names = names[1:], list(quant["q4_k"])
    torch.set_grad_enabled(False)
    params = dict(model.named_parameters())

    def weight(name, source):
        if source == "orig":
            return original(hf_name(name)).to(device).float()
        t = quant[source][name]
        if t.tensor_type.name.lower() != source:
            raise ValueError(f"{name}: {source} file stores {t.tensor_type.name}")
        raw = torch.from_numpy(t.data.copy()).to(device)
        return unpack(raw.reshape(params[hf_name(name)].shape[0], -1), source)

    # A wrong name, transpose or unpacking shows up here as a large weight error.
    worst = {}
    for q in SHA:
        for name in names:
            source = quant[q][name].tensor_type.name.lower()
            ref = weight(name, "orig")
            err = float((weight(name, source) - ref).norm() / ref.norm())
            worst[source] = max(worst.get(source, (0, "")), (round(err, 5), name))
        if worst["q8_0"][0] > 0.03 or worst.get("q4_k", (0,))[0] > 0.2:
            raise ValueError(f"weight mapping is wrong: {worst}")
    emit("weights", worst_relative_error=worst, tensors=len(names))

    current, kinds = dict.fromkeys(names, "orig"), {}
    modules = {n: model.lm_head if n == "l.embed_tokens.weight" else model.get_submodule(hf_name(n).removesuffix(".weight"))
               for n in names if n != "v.pos_embed.weight"}
    for name, module in modules.items():
        module.register_forward_pre_hook(
            lambda _, args, key=name: (round_input(args[0], kinds[key]), *args[1:]) if kinds.get(key) else None)

    def setup(rules, act):
        for name, source in recipes.assign(rules, names).items():
            if current[name] != source:
                params[hf_name(name)].copy_(weight(name, source))
                current[name] = source
        kinds.clear()
        if act == "kernel":
            kinds.update({n: s for n, s in current.items() if s != "orig"})
        elif act != "none":
            kinds.update({n: recipes.pick(act, n) for n in names if recipes.pick(act, n) != "orig"})

    taps, watch = {}, [False]
    visual, text = model.model.visual, model.model.language_model

    def tap(module, key, before=False):
        def save(_, args, value=None):
            if watch[0]:
                x = args[0] if before else value
                x = x[0] if isinstance(x, tuple) else x
                taps[key] = x.detach().reshape(-1, x.shape[-1]).clone()
        module.register_forward_pre_hook(save) if before else module.register_forward_hook(save)

    tap(visual.blocks[0], "patch_plus_position", True)
    for i, block in enumerate(visual.blocks):
        tap(block, f"vis_layer_{i}")
    for op in ("norm1", "attn", "norm2", "mlp"):
        tap(getattr(visual.blocks[10], op), f"vis_10_{op}")
    tap(visual.merger, "vis_merger_output")
    for i, layer in enumerate(visual.deepstack_merger_list):
        tap(layer, f"deepstack_{i}")
    for i, layer in enumerate(text.layers):
        tap(layer, f"llm_layer_{i}")
    tap(text.norm, "llm_final_norm")

    def extend(batch, ids):
        extra = torch.tensor([ids], device=device, dtype=torch.long)
        full = dict(batch, input_ids=torch.cat([batch["input_ids"], extra], 1))
        full["attention_mask"] = torch.ones_like(full["input_ids"])
        if "mm_token_type_ids" in batch:  # Transformers 5
            full["mm_token_type_ids"] = torch.cat([batch["mm_token_type_ids"], torch.zeros_like(extra)], 1)
        return full

    def greedy(batch, cap, prefix=()):
        batch = extend(batch, list(prefix))
        out = model.generate(**batch, max_new_tokens=cap, do_sample=False, temperature=None, top_p=None, top_k=None)
        return out[0, batch["input_ids"].shape[1]:].tolist()

    def score(batch, ids):
        """Logits that predict each of ids, given the reference history."""
        return model(**extend(batch, ids[:-1]), use_cache=False, logits_to_keep=len(ids)).logits[0]

    fox = inputs("fox.png")
    prompt = fox["input_ids"].shape[1]
    base = greedy(fox, 48)
    watch[0] = True
    ref = score(fox, gold).clone()
    clean = {k: v.clone() for k, v in taps.items()}
    found = {i: float(ref[0, i]) for i in logits}
    emit("fox_reference", tokens=base, exact=base == gold, grid=fox["image_grid_thw"][0].tolist(), prompt_tokens=prompt, logits=found)
    if base != gold or any(abs(found[i] - v) > 0.02 for i, v in logits.items()):
        raise ValueError("this host does not reproduce the archived reference")
    # Leave time for the pages, which need the most of it.
    skipped = []
    generate = {"q4_k", "q8_0", "q4_k-pos", "q4_k-tower", "q4_k-vision", "q4_k-both", "d-q4-attn-q8", "d-q4-ffn-q8", "d-q4-down-q8"}
    for name, rules, act in fox_arms:
        if left() < 0.52 * limit:
            skipped.append([name, act if isinstance(act, str) else "rules"])
            continue
        setup(rules, act)
        watch[0] = True
        got = score(fox, gold)
        row = compare_logits(ref, got)
        stages = {k: compare_rows(v[:prompt] if k.startswith("llm") else v, taps[k][:prompt] if k.startswith("llm") else taps[k])
                  for k, v in clean.items()}
        watch[0] = False
        emit("fox", arm=name, act=act if isinstance(act, str) else "rules", margin=round(float(got[0, 785] - got[0, 2124]), 3),
             logits=row, stages=stages, tokens=greedy(fox, 48) if name in generate else None)
    watch[0] = False
    setup([], "none")
    emit("fox_restored", identical=bool(torch.equal(score(fox, gold), ref)), skipped=skipped, seconds=round(time.monotonic() - start, 1))
    del clean
    taps.clear()

    page_rows(page_names, inputs, decode, greedy, score, setup, left)
    emit("done", counts=count(EMITTED), seconds=round(time.monotonic() - start, 1))


if __name__ == "__main__":
    if sys.argv[1] == "--bundle":
        bundle(*sys.argv[2:5])
    elif sys.argv[1] == "--check":
        panel = json.loads((HERE.parents[4] / "tests/results/vlm-runtime-panel-20261220.json").read_text())["pages"]
        print("complete:", check(Path(sys.argv[2]).read_text(errors="replace"), [*panel, *FORMS]))
    else:
        measure(**load(sys.argv[2]), limit=float(os.environ.get("QNT_SECONDS", 840)))
