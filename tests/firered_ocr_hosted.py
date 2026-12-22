"""FireRed-OCR F16, Q8_0 and Q4_K through the real CLI on one private Kaggle CPU worker.

python tests/firered_ocr_hosted.py prepare ACCOUNT FOLDER writes the upload folder.
Append smoke to the prepare command for a tokenizer and synthetic CLI replay.
The upload carries the lane files as a payload, because the worker clones REV.
python tests/firered_ocr_hosted.py draw FILE draws the holdout page.
Use precision for per-position logits and private candidate chunks. No Hub publication.
Use decoder to compare Q8 attention and feed-forward projections separately.
Full, decoder and smoke runs retain only logs and JSON.
"""
import base64
import hashlib
import html
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time

REV = "cb5f1d3b78d00725e23aa9aded27e927a0782024"
SOURCE, SOURCE_REV = "FireRedTeam/FireRed-OCR", "7bf5e9d91d3bb6bf91a3b6bc66d163096b696e50"
HUB, HUB_REV = "cstr/firered-ocr-crispembed-GGUF", "6b24bd0aeca967ba886df8ce9557e9ceabffc7fa"
OLD_Q4 = "d85072b974fbac61e937e0afb35573e4d2a60aaaaf8ef6bf5539f94c66ce04cc"
# The control has the same architecture and must keep the repeated n-gram ban.
SIBLING, SIBLING_REV = "cstr/qwen3-vl-2b-crispembed-gguf", "acb20ce2bc93007925ef5369e69b36441ca551b2"
SIBLING_Q4 = "3651e80aa17d973fe2b12e234eba0f5e3735e2dfc9983448b9a8c4badf3c7de7"
PROMPT_URL = ("https://raw.githubusercontent.com/FireRedTeam/FireRed-OCR/"
              "9a368c297c8e54ab3c4c66f403a5d3b4e792552c/conv_for_infer.py")
BAN = "CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM"
PROMPT_SHA = "754fa424cca7abda57961523324880424d84b9edfccecef9b938115fc35611fc"
LANE = "tests/results/ocr-portfolio/firered/20261222"
IMAGES = "tests/regression/images"
CASES = {
    "sentence": (f"{IMAGES}/fox.png", "d139a96e514217e63970cea943e93b82a02521108ce2a2367069a14d57c87f39"),
    "digits": (f"{LANE}/digits.png", "7aa646f25dd785ec68f55249ce221adbb1dd981187a09c62b2a079fd2d56a220"),
    "table": (f"{LANE}/table.png", "37e63f34b21a6706c2f83d7740276f65cf311a5b81f2452bcb3b23f06501566a"),
    "latex": (f"{IMAGES}/formula_quadratic.png",
              "fc17ba10f6a558c4d5d49791a481d393e8e670c6be906721b7cf0d13de69d901"),
    "holdout": (f"{LANE}/holdout.png", "68ffb6a991b96336a6f032cb384242f3290df99d9390a585a4dd003f30c3ba9d"),
}
TABLE = [["Item", "Qty", "Price"], ["Paper", "12", "3.50"], ["Ink", "4", "18.25"], ["Clips", "250", "0.75"]]
TITLE = "Stock Report March 2026"
NOTE = ("This report lists the stock of the north store. Items marked Open are on order. "
        "Items marked Paid were delivered and settled.")
LEDGER = [["Code", "Item", "Qty", "Price", "Status"],
          ["A-101", "Paper", "12", "3.50", "Paid"], ["A-102", "Paper", "12", "3.50", "Paid"],
          ["A-103", "Paper", "24", "3.50", "Open"], ["B-201", "Ink", "4", "18.25", "Paid"],
          ["B-202", "Ink", "4", "18.25", "Open"], ["B-203", "Ink", "0", "18.25", "Open"],
          ["C-301", "Clips", "250", "0.75", "Paid"], ["C-302", "Clips", "250", "0.75", "Paid"],
          ["C-303", "Clips", "0", "0.75", "Open"], ["D-401", "Folder", "30", "1.20", "Paid"],
          ["D-402", "Folder", "30", "1.20", "Paid"], ["D-403", "Folder", "0", "1.20", "Open"]]
FOOTER = "Next count: 14 April 2026"
FILES = ["models/convert-qwen3vl-to-gguf.py", "src/qwen2vl_ocr.cpp", "src/qwen2vl_ocr.h", "tests/firered_ocr_encode.cpp", f"{LANE}/holdout.png",
         "models/convert-firered-ocr-to-gguf.py", "tests/firered_ocr_fixture.py", "tests/firered_ocr_hosted.py",
         "tests/test_firered_ocr_conversion.py", f"{LANE}/digits.png", f"{LANE}/table.png"]
LIMIT, BUDGET = {"holdout": 1024}, 85 * 60
PAYLOAD = {}
SMOKE = False
PRECISION = False
DECODER = False
SCRATCH = Path("/kaggle/temp") if Path("/kaggle/temp").is_dir() else Path("/tmp")
OUT, ROOT = Path("/kaggle/working"), SCRATCH / "firered"


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def correct(case, text):
    """Check the printed content. Layout markup is free, digits and cells are not."""
    if case == "sentence":
        return "The quick brown fox jumps over the lazy dog. 12345" in " ".join(text.split())
    if case == "digits":
        return re.findall(r"[\d,]+", text) == ["704,5", "198,872,9707,13"]
    if case in ("table", "holdout"):
        rows = [re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S)
                for row in re.findall(r"<tr[^>]*>(.*?)</tr>", text, re.S)]
        rows = [[html.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in row] for row in rows]
        if case == "table":
            return rows == TABLE
        return rows == LEDGER and all(part in " ".join(text.split()) for part in (TITLE, NOTE, FOOTER))
    formula = re.sub(r"\s+", "", text)
    return r"x=\frac{-b\pm\sqrt{b^2-4ac}}{2a}" in re.sub(r"\^\{(\d)\}", r"^\1", formula)


def judge(case, text, gold, stderr):
    """The load message separates an ID dump from printed digits, the text alone cannot.

    Files without BPE data ignore the prompt, so their IDs need not match the reference.
    """
    loaded = re.search(r"loaded BPE tokenizer \((\d+) tokens, (\d+) merges\)", stderr)
    policy = re.search(r"detected FireRed-OCR from general.name, no-repeat n-gram (\d+)", stderr)
    prompt = re.search(r"prompt tokenized to (\d+) tokens", stderr)
    ids = [int(x) for x in re.findall(r"gen\[\d+\]: token=(\d+)", stderr)]
    return dict(tokenizer=[int(x) for x in loaded.groups()] if loaded else None,
                prompt_tokens=int(prompt[1]) if prompt else None, firered_ban=int(policy[1]) if policy else None,
                ids=ids, eos=ids[-1:] == [151645],
                id_dump=not loaded and bool(re.fullmatch(r"\d+(,\d+)*", text.strip())),
                ids_exact=ids == gold["ids"], exact=text.strip() == gold["text"].strip(),
                correct=correct(case, text))


def native_chat(prompt, images):
    """Prompt layout hardcoded in src/qwen2vl_ocr.cpp for Qwen3-VL models."""
    return [151644, 872, 198, 151652, *[151655] * images, 151653, *prompt, 151645, 198, 151644, 77091, 198]


def draw(path):
    import textwrap
    from PIL import Image, ImageDraw, ImageFont
    fonts = "/usr/share/fonts/truetype/dejavu/DejaVuSans"
    head, body = ImageFont.truetype(f"{fonts}-Bold.ttf", 30), ImageFont.truetype(f"{fonts}.ttf", 20)
    page = Image.new("RGB", (800, 880), "white")
    pen, edges, y = ImageDraw.Draw(page), [40, 180, 340, 460, 600, 760], 190
    pen.text((40, 30), TITLE, "black", head)
    pen.multiline_text((40, 85), "\n".join(textwrap.wrap(NOTE, 66)), "black", body, spacing=8)
    for row in LEDGER:
        for left, right, cell in zip(edges, edges[1:], row):
            pen.rectangle((left, y, right, y + 46), outline="black")
            pen.text((left + 12, y + 11), cell, "black", body)
        y += 46
    pen.text((40, y + 30), FOOTER, "black", body)
    page.save(path)


def prepare(account, folder, mode="full"):
    if mode not in ("full", "smoke", "precision", "decoder"):
        raise ValueError(mode)
    root, folder = Path(__file__).resolve().parents[1], Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    files = list(FILES)
    if mode == "decoder":
        files.append("tests/firered_ocr_decoder.py")
    if mode in ("precision", "decoder"):
        files.extend(["tests/firered_ocr_precision.py", f"{LANE}/hosted-ngram.json"])
    payload = {f: base64.b64encode((root / f).read_bytes()).decode() for f in files}
    source = Path(__file__).read_text(encoding="utf-8")
    assert source.count("\nPAYLOAD = {}\n") == 1
    source = source.replace("\nPAYLOAD = {}\n", f"\nPAYLOAD = {json.dumps(payload)}\n")
    if mode == "smoke":
        source = source.replace("SMOKE = False", "SMOKE = True", 1)
    if mode == "decoder":
        source = source.replace("DECODER = False", "DECODER = True", 1)
    if mode in ("precision", "decoder"):
        source = source.replace("PRECISION = False", "PRECISION = True", 1)
    (folder / "firered.py").write_text(source, encoding="utf-8")
    template = root / "tools/kaggle/ocr-portfolio-cpu/kernel-metadata.template.json"
    meta = json.loads(template.read_text().replace("${KAGGLE_ACCOUNT}", account))
    meta.update(id=f"{account}/crispembed-firered-ngram-cpu-1222", title="CrispEmbed FireRed Ngram CPU 1222",
                code_file="firered.py")
    if mode == "smoke":
        meta.update(id=f"{account}/crispembed-firered-eos-cpu-1222", title="CrispEmbed FireRed EOS CPU 1222")
    if mode == "precision":
        meta.update(id=f"{account}/crispembed-firered-position-cpu-1222",
                    title="CrispEmbed FireRed Position CPU 1222")
    if mode == "decoder":
        meta.update(id=f"{account}/crispembed-firered-decoder-cpu-1222",
                    title="CrispEmbed FireRed Decoder CPU 1222")
    assert meta["is_private"] == "true" and meta["enable_gpu"] == "false"
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))


def upstream_prompt():
    import ast
    import urllib.request
    with urllib.request.urlopen(PROMPT_URL, timeout=60) as response:
        data = response.read()
    assert hashlib.sha256(data).hexdigest() == PROMPT_SHA
    return next(ast.literal_eval(n.value) for n in ast.walk(ast.parse(data))
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "PROMPT")


def bake(folder):
    """Greedy upstream answers, one at a time so that a timeout keeps the finished ones."""
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(folder)
    model = Qwen3VLForConditionalGeneration.from_pretrained(folder, dtype=torch.float32).eval()
    prompt, gold = upstream_prompt(), {}
    if PRECISION:
        import numpy as np
        merger = []
        model.model.visual.merger.register_forward_hook(
            lambda module, args, output: merger.append(output.detach().float().cpu().numpy()))
    prompt_ids = processor.tokenizer(prompt).input_ids
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    for case, (image, _) in CASES.items():
        start = time.monotonic()
        inputs = processor(images=[Image.open(image).convert("RGB")], text=[chat], return_tensors="pt")
        size = inputs.input_ids.shape[1]
        with torch.inference_mode():
            result = model.generate(**inputs, max_new_tokens=LIMIT.get(case, 256), do_sample=False,
                                    return_dict_in_generate=PRECISION, output_logits=PRECISION)
            if PRECISION:
                ids = result.sequences[0, size:].tolist()
                if len(result.logits) != len(ids) or len(merger) != 1:
                    raise RuntimeError(f"incomplete upstream trace for {case}")
                np.save(ROOT / f"{case}.npy", torch.cat(result.logits).float().cpu().numpy())
                np.save(ROOT / f"{case}.merger.npy", merger.pop())
            else:
                ids = result[0, size:].tolist()
            del result
        text = processor.decode(ids, skip_special_tokens=True)
        chat_ids = inputs.input_ids[0].tolist()
        gold[case] = dict(ids=ids, text=text, eos=ids[-1] in (151643, 151645), prompt_tokens=size,
                          native_prompt=chat_ids == native_chat(prompt_ids, chat_ids.count(151655)),
                          grid=inputs.image_grid_thw[0].tolist(), correct=correct(case, text),
                          seconds=round(time.monotonic() - start, 1))
        (OUT / "upstream.json").write_text(json.dumps(dict(
            prompt=prompt, prompt_tokens=len(prompt_ids), eos=model.generation_config.eos_token_id,
            cases=gold), indent=1))
        print(case, gold[case], flush=True)


def model_name(path):
    from gguf import GGUFReader
    field = GGUFReader(path).fields.get("general.name")
    return field.contents() if field else None


def eos_probe(folder):
    """Print A, <|endoftext|>, B with a synthetic model. Upstream stops before B."""
    import firered_ocr_fixture as fixture
    source, model = Path(folder) / "source", Path(folder) / "model.gguf"
    source.mkdir(parents=True)
    vocab, merges = fixture.build_tokenizer()
    fixture.write_tokenizer(source, vocab, merges)
    fixture.write_model(source, [vocab["A"], 151643, vocab["B"]])
    sp.check_call([sys.executable, "models/convert-firered-ocr-to-gguf.py", "--model", source,
                   "--output", model, "--fp16"])
    run = sp.run([os.environ["CRISPEMBED_CLI"], "-m", model, "--ocr", CASES["sentence"][0], "--ocr-max-tokens", "16"],
                 capture_output=True, text=True, timeout=200)
    ids = [int(x) for x in re.findall(r"gen\[\d+\]: token=(\d+)", run.stderr)]
    (OUT / "eos.json").write_text(json.dumps(dict(rc=run.returncode, text=run.stdout, ids=ids)))


def worker():
    begin = time.monotonic()
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      HF_HUB_DOWNLOAD_TIMEOUT="90", OMP_NUM_THREADS="4", PYTHONUNBUFFERED="1")
    if PRECISION:
        os.environ.update(CRISPEMBED_BUILD_MODE="portable", OPENBLAS_NUM_THREADS="1")
    ROOT.mkdir(parents=True)
    os.chdir(ROOT)
    for command in (["init", "-q"], ["fetch", "-q", "--depth=1", "https://github.com/CrispStrobe/CrispEmbed.git", REV],
                    ["checkout", "-q", "FETCH_HEAD"], ["submodule", "update", "--init", "--depth=1", "ggml"]):
        sp.check_call(["git", *command])
    report = dict(code=REV, source=[SOURCE, SOURCE_REV], overlay={}, models={}, cli={}, steps={})
    for name, data in PAYLOAD.items():
        Path(name).parent.mkdir(parents=True, exist_ok=True)
        Path(name).write_bytes(base64.b64decode(data))
        report["overlay"][name] = sha256(name)
    for image, digest in CASES.values():
        assert sha256(image) == digest, image
    sys.path.insert(0, str(ROOT))
    import kaggle_harness as h
    h.init_progress()

    def save():
        (OUT / "report.json").write_text(json.dumps(report, indent=1))

    def stage(name, command, limit, log=True):
        """Run one bounded step under a heartbeat and keep its log and exit code."""
        h.step(name)
        limit = min(limit, BUDGET - (time.monotonic() - begin))
        start = time.monotonic()
        with h.build_heartbeat(name), (OUT / f"{name}.log").open("w") as stream:
            try:
                code = sp.run([str(c) for c in command], stdout=stream, stderr=sp.STDOUT,
                              timeout=max(limit, 1)).returncode
            except sp.TimeoutExpired:
                code = 124
        report["steps"][name] = dict(rc=code, seconds=round(time.monotonic() - start, 1))
        save()
        print(name, report["steps"][name], flush=True)
        return code == 0

    def need(*args):
        if not stage(*args):
            raise SystemExit(f"{args[0]} failed")

    def decode(label, model, case, options, tokens, ban=None):
        name = f"{label}-{case}" + ("" if ban is None else f"-ban{ban}")
        env = dict(os.environ, **({} if ban is None else {BAN: str(ban)}))
        h.step(name)
        limit = min(700, BUDGET - (time.monotonic() - begin))
        command = ["build/crispembed", "-m", model, "--ocr", CASES[case.split("-")[0]][0],
                   "--ocr-max-tokens", tokens, "-t", 4, *options]
        start = time.monotonic()
        try:
            with h.build_heartbeat(name):
                run = sp.run([str(c) for c in command], capture_output=True, text=True, errors="replace",
                             env=env, timeout=max(limit, 1))
            row = dict(rc=run.returncode, text=run.stdout.strip())
            (OUT / f"{name}.log").write_text(run.stderr)
            gold = json.loads((OUT / "upstream.json").read_text())["cases"].get(case.split("-")[0])
            if gold:
                row.update(judge(case.split("-")[0], run.stdout, gold, run.stderr))
        except sp.TimeoutExpired:
            row = dict(rc=124)
        row["seconds"] = round(time.monotonic() - start, 1)
        report["cli"][name] = row
        save()
        print(name, row, flush=True)

    with h.build_heartbeat("prepare"):
        h.install_build_toolchain()
    need("pip", [sys.executable, "-m", "pip", "install", "-q", "transformers==5.16.1", "tokenizers==0.23.3",
                 "huggingface-hub==1.33.0", "gguf==0.19.0", "safetensors==0.8.0"], 600)
    need("configure", ["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=OFF",
                       "-DGGML_VULKAN=OFF", *h.cache_and_link_flags()], 300)
    need("build", ["cmake", "--build", "build", "-j4", "--target", "crispembed-cli", "crispembed-quantize"], 2400)
    os.environ["LD_LIBRARY_PATH"] = str(ROOT / "build")
    os.environ["CRISPEMBED_CLI"] = str(ROOT / "build/crispembed")
    os.environ.pop(BAN, None)

    if SMOKE:
        # Exercise the real CLI and tokenizer without downloading model weights.
        source = ROOT / "tokenizer"
        need("tokenizer", [sys.executable, "-c",
             "import sys; from huggingface_hub import snapshot_download as s; "
             "s(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], "
             "allow_patterns=['*.json', 'merges.txt', '*.jinja'])", SOURCE, SOURCE_REV, source], 300)
        os.environ["FIRERED_TOKENIZER"] = str(source)
        need("regression", [sys.executable, "tests/test_firered_ocr_conversion.py", "-v"], 1200)
        need("eos-probe", [sys.executable, "tests/firered_ocr_hosted.py", "eos", ROOT / "eos"], 300)
        probe = json.loads((OUT / "eos.json").read_text())
        if probe["rc"] or probe["text"].strip() != "A":
            raise RuntimeError("FireRed secondary stop failed")
        report.update(finished=True, seconds=round(time.monotonic() - begin, 1))
        save()
        return

    source = ROOT / "FireRed-OCR"
    need("download", [sys.executable, "-c", "import sys; from huggingface_hub import snapshot_download as s; "
                      "s(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], allow_patterns="
                      "['*.safetensors', '*.json', 'merges.txt', '*.jinja'])", SOURCE, SOURCE_REV, source], 1200)
    report["source_files"] = {p.name: sha256(p) for p in sorted(source.iterdir()) if p.is_file()}
    save()
    os.environ["FIRERED_TOKENIZER"] = str(source)
    need("regression", [sys.executable, "tests/test_firered_ocr_conversion.py", "-v"], 1200)
    # Upstream also stops at <|endoftext|>. Record what the CLI does with it.
    stage("eos-probe", [sys.executable, "tests/firered_ocr_hosted.py", "eos", ROOT / "eos"], 300)
    f16 = ROOT / "firered-f16.gguf"
    need("convert", [sys.executable, "models/convert-firered-ocr-to-gguf.py", "--model", source,
                     "--output", f16, "--fp16"], 1200)
    files = {"f16": f16}
    for kind in ("q8_0", "q4_k"):
        files[kind] = ROOT / f"firered-{kind}.gguf"
        need(f"quantize-{kind}", ["build/crispembed-quantize", f16, files[kind], kind], 900)
    for kind, path in files.items():
        report["models"][kind] = dict(sha256=sha256(path), bytes=path.stat().st_size, name=model_name(path))
    save()
    need("upstream", [sys.executable, Path(__file__).resolve(), "bake", source], 1800)
    if PRECISION:
        sys.path.insert(0, str(ROOT / "tests"))
        import firered_ocr_precision
        report["build_mode"] = os.environ["CRISPEMBED_BUILD_MODE"]
        if DECODER:
            import firered_ocr_decoder
            firered_ocr_decoder.audit(sys.modules[__name__], files, report, save, need, decode)
        else:
            firered_ocr_precision.audit(sys.modules[__name__], files, report, save, need)
        return
    prompt = json.loads((OUT / "upstream.json").read_text())["prompt"]
    options = ["--ocr-prompt", prompt]
    # Default settings first. The explicit bans are the override and the rollback.
    for case, ban in [*((c, None) for c in CASES), ("table", 3), ("table", 0), ("holdout", 3)]:
        for kind, path in files.items():
            decode(kind, path, case, options, LIMIT.get(case, 256), ban)
    for kind, path in files.items():
        decode(kind, path, "sentence-builtin", [], 256)

    def fetch(name, repo, revision, file, digest):
        code = ("import sys; from huggingface_hub import hf_hub_download as d; "
                "d(sys.argv[1], sys.argv[2], revision=sys.argv[3], local_dir=sys.argv[4])")
        path = ROOT / name / file
        if not stage(name, [sys.executable, "-c", code, repo, file, revision, path.parent], 900):
            return None
        assert sha256(path) == digest, path
        report["models"][name] = dict(sha256=digest, bytes=path.stat().st_size, name=model_name(path))
        return path

    sibling = fetch("sibling-q4_k", SIBLING, SIBLING_REV, "qwen3-vl-2b-q4_k.gguf", SIBLING_Q4)
    for ban in (None, 3, 0):
        if sibling:
            decode("sibling-q4_k", sibling, "table", options, 256, ban)
    # The published file has no BPE data, so it prints IDs. Its other name must also lift the ban.
    old = fetch("old-q4_k", HUB, HUB_REV, "firered-ocr-q4_k.gguf", OLD_Q4)
    for ban in (None, 0, 3):
        if old:
            decode("old-q4_k", old, "table", [], 256, ban)
    report["finished"] = True
    report["seconds"] = round(time.monotonic() - begin, 1)
    save()


if __name__ == "__main__":
    if sys.argv[1:2] == ["prepare"]:
        prepare(*sys.argv[2:])
    elif sys.argv[1:2] == ["bake"]:
        bake(sys.argv[2])
    elif sys.argv[1:2] == ["eos"]:
        eos_probe(sys.argv[2])
    elif sys.argv[1:2] == ["draw"]:
        draw(sys.argv[2])
    elif PAYLOAD:
        worker()
    else:
        raise SystemExit(__doc__)
