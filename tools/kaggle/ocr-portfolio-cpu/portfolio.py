"""Kaggle CPU only. Render the account in metadata outside the checkout."""
import collections
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import time

REV = "ec113deee749fb13a35f8542ab57fbb0e919edff"
CASES = """
parseq tesseract-lstm tesseract-lstm-deu ppocrv6-tiny-long-line ppocrv6-tiny
ppocrv6-small ppocrv6-medium got-ocr2 bttr hmer posformer ppformulanet mixtex
tromr flova transcoda smoldocling texo-distill bttr-live hmer-live posformer-live
ppformulanet-l-q4-live smt pix2tex texteller glm-ocr internvl2-1b granite-vision
lightonocr paddleocr-vl qwen3vl-2b qwen2vl-3b deepseek-ocr2 deepseek-ocr2-stacked
unlimited-ocr-stacked
""".split()
SCRIPT = Path(__file__).resolve()
OUT = Path("/kaggle/working")
ROOT = Path("/tmp/portfolio")
os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_DISABLE_XET="1",
                  HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DOWNLOAD_TIMEOUT="90",
                  OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")


SHARD = "portfolio"
PROBES = {}


def add(stem, revision, harness, reference, variants, repo=None, weights=None):
    repo = repo or stem + "-crispembed-GGUF"
    for variant in variants.split():
        name = stem + "-" + variant
        PROBES[name] = dict(repo="cstr/" + repo, revision=revision, file=name + ".gguf",
                            reference=reference + ".gguf", target="test-" + harness,
                            weights=weights)


for size, rec, det, ref, suffix in [
    ("tiny", "048985e2a4d59ba3cb3387c7b6580a6e8d11886d", "ea48411f2f3ee9fc72578ddfebec57515a587ed1",
     "ac264907c7a2e24463ba4d166c5ce51db5ac62d2", "fox-top-ref"),
    ("small", "7bcdd84946a8046c40fab8c383b274ca2cdf04d9", "a4d2cee6b6370e6219cbccc41ca8757fd9092145",
     "1d590de7f5809d748e410fdd05bc46f4f225239e", "fox-ref"),
    ("medium", "c67c83efd46f8efc4a0183fc26afbc06b6235ae7", "62f655124d0b0bc71c7379ae598efe7807de1b97",
     "2c2babde13542211e1e5312b8f48c1b38cf43927", "fox-ref-final"),
]:
    base = "PP-OCRv6_" + size
    add(base + "_rec", rec, "ppocrv6-rec", base + "_rec-fox-ref",
        "f32 f16 q8-head", base + "_rec-GGUF")
    add(base + "_det", ref, "ppocrv6-det-diff", "references/" + base + "_det-" + suffix,
        "f16", base + "_det-GGUF", ("cstr/PP-OCRv6-" + size + "-det-GGUF", det))

add("trocr-small-printed", "6336865663c9068c3dae952dd514f30fd76d99b1", "math-ocr-diff",
    "references/trocr-small-printed-encoder-ref", "f32 f16 q8_0 q4_k", "trocr-small-printed-GGUF")
add("got-ocr2", "fcd5c99c58186cf4e24e3345896e5eac12c83fdc", "got-ocr-diff",
    "got-ocr2-ref-full", "f16-r2 q8_0-r2 q4_k q8-q4k-mix")
add("glm-ocr", "0df19adef6735c2b3fb8daa9ef1744e357e35b65", "glm-ocr-diff",
    "glm-ocr-ref-full", "f16 q8_0 q4_k")
add("qari-ocr-2b", "9fde29df98b116289c0bd055d541f26c3799bb33", "qwen2vl-diff",
    "diff-harness-ref/qari-ocr-ref", "q8_0 f16 q4_k", "qari-ocr-crispembed-GGUF")
add("firered-ocr", "6b24bd0aeca967ba886df8ce9557e9ceabffc7fa", "qwen2vl-diff",
    "firered-ocr-ref", "q8_0 f16 q4_k")
add("qwen3-vl-2b", "acb20ce2bc93007925ef5369e69b36441ca551b2", "qwen2vl-diff",
    "qwen3-vl-2b-diff-ref", "q8_0 f16 q4_k", "qwen3-vl-2b-crispembed-gguf")
add("h2ovl-mississippi-2b", "1c620f2ae9bf23b121613b4a350a3a7303834951",
    "internvl2-diff", "h2ovl-mississippi-2b-ref", "q8_0 f16")
add("granite-vision-3.3-2b", "64c137eab189a949d5cb759daec363fc43807938",
    "granite-vision-diff", "granite-vision-ref", "q8_0 f16 q4_k", "granite-vision-crispembed-GGUF")
PANEL = {
    # Six-page supplement to the December 20 model pins. Use default prompts.
    "smoldocling-q8_0": ("smoldocling-GGUF", "24e36e26ee3a898465861cb2f0b54e2302a8ad9a"),
    "paddleocr-vl-1.6-f16": ("paddleocr-vl-1.6-GGUF", "559be8dd7e4139ab1afe071a0ff24cadfc8e53a7"),
    "internvl2.5-2b-q8_0": ("internvl2.5-2b-crispembed-GGUF", "f57a449655f31262a83db61ca62be7f69d118502"),
    "h2ovl-800m-q8_0": ("h2ovl-800m-crispembed-GGUF", "7675e98db02702f848250b4090a34f6cd48bed56"),
    "granite-vision-3.3-2b-q8_0": ("granite-vision-crispembed-GGUF", "64c137eab189a949d5cb759daec363fc43807938"),
    "unlimited-ocr-2-q8_0-sh16": ("Unlimited-OCR-2-GGUF", "238d25ee2f87c6587bc285c1548d77fe2edcb407"),
    "deepseek-ocr2-q4_k-stacked": ("deepseek-ocr2-crispembed-GGUF", "731d9377ea2a2f32b663267130ded422e8fe06f2"),
    "unlimited-ocr-q4_k-stacked": ("unlimited-ocr-crispembed-GGUF", "79d6658f26712df9479a77d0f0a5aaf8f807b6b5"),
    "olmocr-2-7b-q4_k": ("olmOCR-2-7B-1025-GGUF", "87c42a706d14c3eb424c3bcea3c9b81bf202284f"),
}
PANEL_MODE = SHARD
PUBLISHED_GRID = ("publicprose", "publicprint", "publiclayout")
if SHARD in ("torchprose", "torchprint", "torchlayout"):
    PANEL_MODE = SHARD.replace("torch", "public")
if PANEL_MODE in PUBLISHED_GRID:
    REV = ("8056c7412f49f807c0e7ad35bb9c78b9c40c5578" if SHARD == PANEL_MODE else
           "d10d930ffe1f450f53a231050d1af0ca4e38e883")
    PANEL = {"granite-vision-3.3-2b-q8_0-vis-f16": (
        "granite-vision-crispembed-GGUF", "1f751fe8a902bf6dd632ed967cfc80dd9114e7f5")}
    SHARD = "pages"
INTERN_CONTROLS = ("internform", "interntable", "internvision", "internfull")
INTERN_Q4 = ("intern4", "internblock", *INTERN_CONTROLS)
INTERN_EXACT = ("internexactform", "internexacttable")
INTERN_MODES = ("internchat", "internpages", *INTERN_Q4, *INTERN_EXACT)
if SHARD in ("dash", "dashprint", "dashlayout"):
    REV = "9f5b9b53aeab3d23e4c0fde74b9efd1e594d19a8"
    PANEL = {"unlimited-ocr-2-q8_0-sh16": PANEL["unlimited-ocr-2-q8_0-sh16"]}
    SHARD = "pages"
if SHARD in INTERN_MODES:
    REV = "7a3e6759683a6eed7052ec5b4a6d95bcf1ea1384"
    suffix = "q4_k" if SHARD in INTERN_Q4 else "q8_0"
    if SHARD in INTERN_EXACT:
        suffix = "f16"
    PANEL = {"internvl2.5-2b-" + suffix: PANEL["internvl2.5-2b-q8_0"]}
    SHARD = "pages"
if SHARD in ("grid8", "grid4", "grid16", "gridprint", "gridlayout"):
    REV = "949f40e6dad6cc7d9a890ae69af493d56cf78f86"
    suffix = {"grid8": "q8_0", "grid4": "q4_k"}.get(SHARD, "f16")
    PANEL = {"granite-vision-3.3-2b-" + suffix: PANEL["granite-vision-3.3-2b-q8_0"]}
    SHARD = "pages"
if SHARD in ("gridmixprint", "gridmixlayout", "gridmixprose"):
    REV = "84327da74f803db1fed9dc829e44d75f7bf2845e"
    PANEL = {"granite-vision-3.3-2b-mixed": PANEL["granite-vision-3.3-2b-q8_0"]}
    SHARD = "pages"
if SHARD in ("granite8", "granite4", "granite16"):
    REV = "c50b6346cb17809b2b1d14563bdbe1cb0e2c3db4"
    suffix = {"granite8": "q8_0", "granite4": "q4_k", "granite16": "f16"}[SHARD]
    PANEL = {"granite-vision-3.3-2b-" + suffix: PANEL["granite-vision-3.3-2b-q8_0"]}
    SHARD = "pages"
if SHARD in ("upstream", "legacy", "holdout"):
    SHARD = "pages"
    PANEL = {f"paddleocr-vl-{size}-{q}": (f"paddleocr-vl-{size}-GGUF", rev)
             for size, rev in [("1.6", "559be8dd7e4139ab1afe071a0ff24cadfc8e53a7"),
                               ("0.9b", "b009ad150a651289c55c455bd10aa3767c93e949")]
             for q in ["q8_0", "q4_k"]}
    if PANEL_MODE == "upstream":
        PANEL["paddleocr-vl-1.6-f16"] = ("paddleocr-vl-1.6-GGUF", "559be8dd7e4139ab1afe071a0ff24cadfc8e53a7")
    if PANEL_MODE == "holdout":
        REV = "9f5b9b53aeab3d23e4c0fde74b9efd1e594d19a8"

if SHARD == "precision":
    CASES = list(PROBES)
elif SHARD == "pages":
    CASES = list(PANEL)
elif SHARD in ("recheck", "consent"):
    REV = "c955dcdfdceb1915b237cb6dcf0b3a08dcbd2411"
    CASES = ["tesseract-lstm", "tesseract-lstm-deu", "transcoda", "posformer", "posformer-live",
             "got-ocr2", "parseq", "hmer-live", "ppformulanet-l-q4-live", "ppocrv6-tiny",
             "ppocrv6-small", "ppocrv6-medium", "jina-ocr-v1"]
    CASES += [n for n in PROBES if n.startswith(("got-ocr2-", "PP-OCRv6_"))]
    if SHARD == "consent":
        CASES = [n for n in CASES if n.startswith(("got-ocr2", "posformer", "transcoda", "jina-"))]
        SHARD = "recheck"

LINES = {
    "eng": "The quick brown fox", "deu": "Grüße aus München", "fra": "École française",
    "spa": "Buenos días", "ita": "Città di Roma", "por": "São Paulo",
    "nld": "Een mooie dag", "rus": "Добрый день", "ara": "مرحبا بالعالم",
    "chi_sim": "今天天气很好", "jpn": "日本語の文章", "kor": "안녕하세요",
}

LINE_CONTROL = SHARD == "recoder"
FAST = SHARD == "fast"
REPAIRED = SHARD == "repaired"
RECODED = SHARD == "recoded"
if RECODED:
    SHARD = "lines"
if LINE_CONTROL or FAST:
    SHARD = "lines"
if SHARD == "lines":
    REV = "afb24ab4d60944d2213f0e14ae6013ce0ffe2950"
    CASES = list(LINES) + ["dbnet_trocr", "parseq", "parseq-tiny"]
    CASES += [n for n in PROBES if "_det-" in n]
    if LINE_CONTROL:
        REV = "ccf319d4437b0fa4c00b983b1fb611ec7b6026ea"
        CASES = list(LINES)
    if FAST:
        REV = "6c9bf8f39c12939d85de65c73f5affe9a4a333dd"
        CASES = ["pix2struct-base", "pix2struct-textcaps", *LINES, "parseq", "hmer-live",
                 "ppformulanet-l-q4-live", "paddleocr-vl", "texo-distill"]
    if RECODED:
        REV = "1778b22ff556e5d0ed1db66f70cdeed3e9e5907c"
        CASES = ["chi_sim", "jpn", "kor", "fast-chi_sim", "fast-jpn", "fast-kor", "teleocr-q4_k-mix"]

# Leave empty unless the operator has accepted the specific terms for this replay.
ACCEPTED = {}


def intern_control(base, full, mode, scratch):
    """Use the exact published Q4 decoder except for the indicated F16 group."""
    import gguf
    import re
    patterns = {"vision": r"v[.]", "attention": r"l[.]blk[.][0-9]+[.]attn_",
                "down": r"l[.]blk[.][0-9]+[.]ffn_down[.]"}
    if mode == "f16":
        return full, {}
    reader = gguf.GGUFReader(base)
    original = {t.name: t for t in gguf.GGUFReader(full).tensors}
    path = Path(scratch) / ("internvl2.5-2b-" + mode + ".gguf")
    writer = gguf.GGUFWriter(path, arch=reader.fields["general.architecture"].contents())
    for field in reader.fields.values():
        if field.name.startswith("GGUF.") or field.name == "general.architecture":
            continue
        kind = field.types[0]
        sub = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), kind, sub_type=sub)
    replaced = collections.Counter()
    for tensor in reader.tensors:
        if re.match(patterns[mode], tensor.name) and tensor.tensor_type.name not in ("F16", "F32"):
            source = original[tensor.name]
            assert (source.shape == tensor.shape).all() and source.tensor_type.name in ("F16", "F32")
            replaced[tensor.tensor_type.name] += 1
            tensor = source
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return str(path), dict(replaced)


def pages(name, scratch):
    import hashlib
    import html
    import re
    import unicodedata
    from huggingface_hub import hf_hub_download
    from rapidfuzz.distance import Levenshtein

    def normalize(text):
        text = html.unescape(re.sub(r"<[^>]*>", "", text))
        return " ".join(unicodedata.normalize("NFC", text).split())

    root = (Path("tests/regression/images") if PANEL_MODE == "holdout" else
            next(Path("/kaggle/input").rglob("de_prose.png")).parent)
    hashes = json.loads(Path("tests/results/vlm-runtime-panel-20261220.json").read_bytes())["pages"]
    repo, rev = PANEL[name]
    if PANEL_MODE == "upstream":
        os.environ["CRISPEMBED_PADDLEOCR_VL_INTERP_POS"] = "1"
    if PANEL_MODE.startswith("gridmix"):
        source = hf_hub_download("cstr/" + repo, "granite-vision-3.3-2b-f16.gguf",
                                 revision=rev, cache_dir=scratch)
        model = str(Path(scratch) / (name + ".gguf"))
        rules = ["vis.*=f16", "proj.*=f16", "llm.layer.*.attn.*=q8_0",
                 "llm.layer.*.ffn.down.weight=q6_k", "llm.layer.39.*=q8_0"]
        sp.check_call(["build/crispembed-quantize", source, model, "q4_k",
                       *[x for rule in rules for x in ("--tensor-type", rule)]])
        assert Path(model).stat().st_size == 2829603648
    else:
        model = hf_hub_download("cstr/" + repo, name + ".gguf", revision=rev, cache_dir=scratch)
    if name.startswith("unlimited-ocr-2-"):
        os.environ["CRISPEMBED_UNLIMITED_OCR2"] = "1"
    trials = [(f, "") for f in hashes]
    if PANEL_MODE == "holdout":
        cases = json.loads(Path("tests/fixtures/paddleocr-vl/cases.json").read_bytes())["cases"]
        truth = {Path(c["image"]).name: c.get("gold") or Path(c["gold_file"]).read_text()
                 for c in cases if c["id"] in {"german-line", "japanese-print"}}
        records = json.loads((root / "cc0/ground_truth.json").read_bytes())["records"]
        truth.update({"cc0/" + r["file"]: r["text"] for r in records
                      if r["file"] in {"simple_form.png", "commons_example_receipt.png"}})
        assert len(truth) == 4
        hashes = {f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in truth}
        trials = [(f, mode) for f in truth for mode in ("original", "interp")]
    if PANEL_MODE.startswith("dash"):
        os.environ.update(CRISPEMBED_UNLIMITED_OCR_BENCH="1", UOCR_DBG="1")
        trials = [("en_prose.png", m) for m in ("fast", "exact16", "fast16", "clean")]
        if PANEL_MODE == "dashprint":
            trials = [(f, "clean") for f in hashes if f.startswith(("de_", "real_de-"))]
            assert len(trials) == 3
        elif PANEL_MODE == "dashlayout":
            trials = [(f, "clean") for f in hashes if "form" in f or f == "table.png"]
            assert len(trials) == 2
    if PANEL_MODE in INTERN_EXACT:
        os.environ.update(CRISPEMBED_INTERNVL2_GELU_ERF="1", CRISPEMBED_INTERNVL2_F32_EXACT="1")
        key = next(f for f in hashes if "form" in f) if PANEL_MODE == "internexactform" else "table.png"
        trials = [(key, "chat-pil-greedy-erf-full")]
    if PANEL_MODE == "internchat":
        trials = [(f, m) for f in ("en_prose.png", "real_de-antiqua-kafka-schloss-211.jpg")
                  for m in ("chat", "chat-pil", "chat-pil-greedy")]
    if PANEL_MODE == "internpages":
        trials = [(f, "chat-pil-greedy") for f in hashes if f != "en_prose.png" and "antiqua" not in f]
        assert len(trials) == 4
    controls = PANEL_MODE in INTERN_CONTROLS
    if controls:
        assert name.endswith("q4_k")
        base = model
        full = hf_hub_download("cstr/" + repo, "internvl2.5-2b-f16.gguf", revision=rev, cache_dir=scratch)
        if PANEL_MODE in ("internvision", "internfull"):
            group = "vision" if PANEL_MODE == "internvision" else "f16"
            trials = [(f, group) for f in hashes if "form" not in f and f != "table.png"]
            assert len(trials) == 4
        else:
            filename = next(f for f in hashes if "form" in f) if PANEL_MODE == "internform" else "table.png"
            trials = [(filename, mode) for mode in ("f16", "vision", "attention", "down")]
        candidates = {}
    if PANEL_MODE == "internblock":
        trials = [(f, "chat-pil-block") for f in hashes]
    if PANEL_MODE == "intern4":
        trials = [(f, "chat-pil-greedy") for f in hashes]
    if PANEL_MODE.startswith("grid"):
        os.environ.update(CRISPEMBED_GRANITE_ANYRES="1", CRISPEMBED_GRANITE_OCR_BENCH="1")
        trials = [(f, "anyres") for f in ("en_prose.png", "de_prose.png")]
        if PANEL_MODE in ("gridprint", "gridmixprint"):
            trials = [(f, "anyres") for f in hashes if f.startswith("real_de-")]
        elif PANEL_MODE in ("gridlayout", "gridmixlayout"):
            trials = [(f, "anyres") for f in hashes if "form" in f or f == "table.png"]
        assert len(trials) == 2
    if PANEL_MODE in PUBLISHED_GRID:
        with open(model, "rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        assert checksum == "85c97effc6033003ad352b8764b03ad75e298b6bd3b0780afced5c3ef0f50c97"
        os.environ["CRISPEMBED_GRANITE_OCR_BENCH"] = "1"
        def group(f):
            if f.startswith("real_de-"):
                return "publicprint"
            return "publicprose" if f.endswith("_prose.png") else "publiclayout"
        trials = [(f, "") for f in hashes if group(f) == PANEL_MODE]
        assert len(trials) == 2
    if PANEL_MODE.startswith("granite"):
        trials = [(f, mode) for f in ("en_prose.png", "de_prose.png") for mode in ("nearest", "bicubic")]
    for filename, mode in trials:
        digest = hashes[filename]
        if controls:
            if mode not in candidates:
                candidates[mode] = intern_control(base, full, mode, scratch)
            model, replaced = candidates[mode]
        if PANEL_MODE == "holdout":
            os.environ["CRISPEMBED_PADDLEOCR_VL_INTERP_POS"] = str(int(mode == "interp"))
        elif PANEL_MODE in INTERN_MODES:
            os.environ.update(CRISPEMBED_INTERNVL25_2B_PROMPT="1",
                              CRISPEMBED_INTERNVL2_PIL_RESIZE=str(int(controls or "pil" in mode)),
                              CRISPEMBED_INTERNVL2_GREEDY=str(int(controls or "greedy" in mode)))
        elif mode:
            os.environ["CRISPEMBED_GRANITE_BICUBIC"] = str(int(mode == "bicubic"))
        page = root / filename
        assert hashlib.sha256(page.read_bytes()).hexdigest() == digest
        gold = normalize(truth[filename] if PANEL_MODE == "holdout" else page.with_suffix(".txt").read_text())
        cmd = ["build/crispembed", "-m", model, "--ocr", str(page), "--ocr-max-tokens", "1024", "-t", "4"]
        if PANEL_MODE.startswith("dash"):
            os.environ["CRISPEMBED_UNLIMITED_OCR2_FAST"] = str(int(mode != "exact16"))
            os.environ["CRISPEMBED_UNLIMITED_OCR2_OUTPUT"] = "clean" if mode == "clean" else "raw"
            if mode.endswith("16"):
                cmd[cmd.index("1024")] = "16"
        start = time.monotonic()
        try:
            proc = sp.run(cmd, text=True, errors="replace", capture_output=True, timeout=1000)
            code, actual, err = proc.returncode, normalize(proc.stdout), proc.stderr
        except sp.TimeoutExpired as exc:
            code, actual, err = 124, "", (exc.stderr or b"").decode(errors="replace")
        row = dict(model=name, revision=rev, page=filename, seconds=round(time.monotonic()-start, 2),
                   code=code, length=len(actual), truth_length=len(gold),
                   cer=Levenshtein.distance(gold, actual)/len(gold) if actual and not code else None,
                   error=err[-500:] if code or not actual else None,
                   repeat="repetition" in err.lower())
        print(row, flush=True)
        case = name
        if controls:
            row.update(replaced=replaced, bytes=Path(model).stat().st_size)
        if (controls or PANEL_MODE in PUBLISHED_GRID or PANEL_MODE in INTERN_EXACT or PANEL_MODE in ("gridprint", "gridlayout", "gridmixprint", "gridmixlayout",
                                       "internblock", "internpages", "intern4", "dashprint", "dashlayout")) and actual and not code:
            expected_words = collections.Counter(re.findall(r"\w+", gold))
            found_words = collections.Counter(re.findall(r"\w+", actual))
            row.update(expected_words=sum(expected_words.values()), found_words=sum(found_words.values()),
                       matched_words=sum((expected_words & found_words).values()))
        if PANEL_MODE in PUBLISHED_GRID:
            row.update(commit=REV, model_sha256=checksum, grid=re.findall(r"grid=([0-9]+x[0-9]+)", err),
                       text_sha256=hashlib.sha256(actual.encode()).hexdigest())
            (OUT / (case + "-" + page.name + ".log")).write_text(actual + "\n---\n" + err[-2000:])
        if PANEL_MODE == "holdout" or PANEL_MODE in PUBLISHED_GRID:
            row["sha256"] = digest
            digits = lambda s: "".join(c for c in s if c.isdecimal())
            row["gold_digits"] = len(digits(gold))
            row["digit_edits"] = Levenshtein.distance(digits(gold), digits(actual)) if actual and not code else None
        if PANEL_MODE.startswith("dash"):
            ids = re.search(r"gen_ids \(\d+\):([ \d]+)", err)
            row["ids"] = list(map(int, ids[1].split())) if ids else []
            row["bench"] = re.findall(r"\[(?:unlimited_ocr-bench|uocr2-fast)\] ([^\n]*ms[^\n]*)", err)
            if mode.endswith("16"):
                row["cer"] = None
        if PANEL_MODE in INTERN_MODES:
            row["matched_chat"] = "internvl2_5 prompt" in err
            row["tiles"] = [int(x) for x in re.findall(r"(\d+) tiles \(", err)]
        if mode:
            case += "-" + mode
            (OUT / (case + "-" + page.name + ".log")).write_text(actual + "\n---\n" + err[-2000:])
        with (OUT / (case + ".jsonl")).open("a") as summary:
            print(json.dumps(row), file=summary)
    if PANEL_MODE in PUBLISHED_GRID:
        results = [json.loads(line) for line in (OUT / (name + ".jsonl")).read_text().splitlines()]
        assert len(results) == 2 and all(r["grid"] and r["cer"] is not None for r in results)
    return 0


def precision(name, scratch):
    import gguf
    from huggingface_hub import hf_hub_download
    p = PROBES[name]
    repo, rev = p["repo"], p["revision"]
    filename = p["reference"]
    if SHARD == "recheck" and p["target"] == "test-ppocrv6-rec":
        filename = "references/" + filename.replace("-ref.gguf", "-ref-current.gguf")
    print("Reference", repo, rev, filename, flush=True)
    ref = hf_hub_download(repo, filename, revision=rev, cache_dir=scratch)
    repo, rev = p["weights"] or (repo, rev)
    weights = hf_hub_download(repo, p["file"], revision=rev, cache_dir=scratch)
    types = {x.name: x.tensor_type.name for x in gguf.GGUFReader(weights).tensors}
    (OUT / (name + ".types.json")).write_text(json.dumps(types))
    cmd = ["build/" + p["target"], weights, ref]
    image = "tests/regression/images/fox.png"
    if p["target"] == "test-ppocrv6-rec":
        os.environ["PPOCRV6_REF"] = ref
        cmd[-1] = image
    elif p["target"] == "test-ppocrv6-det-diff":
        cmd.append(image)
    elif p["target"] == "test-math-ocr-diff":
        os.environ["MATH_OCR_DIFF_REF"] = ref
        enc = next(x for x in gguf.GGUFReader(ref).tensors if x.name == "enc_output")
        cmd[-1] = str(Path(scratch) / "encoder.bin")
        enc.data.astype("float32").tofile(cmd[-1])
    return sp.call(cmd)


ALIASES = """
smt-fp pix2struct-base pix2struct-textcaps paddleocr-vl-q4k paddleocr-vl-1.6 paddleocr-vl-1.6-q4k
paddleocr-vl-1.8 h2ovl-mississippi-800m h2ovl-mississippi-2b nanonets-ocr2-1.5b german-ocr-3.1
firered-ocr firered-ocr-q4k qari-ocr granite-vision-q4k internvl2-2b ovisocr2-f16
minicpm-ocr-q4_k-mix-experimental mineru25-pro-q8_0 mineru25-pro-q4_k-mix
unlimited-ocr2-q8_0-experimental unlimited-ocr2-q4_k-mix-experimental
""".split()
if SHARD == "aliases":
    REV = "9c85a16e1184ca6ed7dc38374eb61ac7340ea481"
    CASES = ["tesseract-lstm", "tesseract-lstm-deu", "ppocrv6-tiny", "ppocrv6-small",
             "ppocrv6-medium", "smoldocling", "granite-vision", *ALIASES]

if REPAIRED:
    REV = "8d2a582759253749065c4ebc9462002ec5c7513b"
    SHARD = "aliases"
    CASES = ["pix2struct-base", "pix2struct-textcaps", "german-ocr-3.1"]


PADDLE = SHARD == "paddle"
if PADDLE:
    REV = "1778b22ff556e5d0ed1db66f70cdeed3e9e5907c"
    SHARD = "aliases"
    CASES = ["paddleocr-vl", "paddleocr-vl-q4k", "paddleocr-vl-1.6", "paddleocr-vl-1.6-q4k", "paddleocr-vl-1.8"]
    ALIASES.append("paddleocr-vl")

if SHARD == "remaining":
    REV = "1778b22ff556e5d0ed1db66f70cdeed3e9e5907c"
    SHARD = "aliases"
    CASES = ["texo-distill", "internvl2-1b", "unlimited-ocr2-q8", "unlimited-ocr2"]
    ALIASES.extend(CASES)

if SHARD in ("ovis", "ovis3"):
    solo = SHARD == "ovis3"
    REV = "1778b22ff556e5d0ed1db66f70cdeed3e9e5907c"
    SHARD = "aliases"
    ALIASES.append("ovisocr3-f16")
    CASES = ["ovisocr2-f16", "ovisocr3-f16", "firered-ocr", "firered-ocr-q4k"]
    if solo:
        CASES = ["ovisocr3-f16"]

if SHARD == "extended":
    REV = "ccf319d4437b0fa4c00b983b1fb611ec7b6026ea"
    CASES = """surya-det pplcnet-textline-ori oxr-1.0-dfine-layout teleocr-f16 teleocr-q8_0
    teleocr-q4_k-m teleocr-q4_k-mix oxr-1.0-f16 oxr-1.0-q8_0 oxr-1.0-q4_k-head
    nanonets-ocr-s lfm2-vl jina-ocr-v1""".split()


def alias_probe(name, scratch):
    registry = json.loads(Path("tests/results/ocr-portfolio/registry.json").read_bytes())["registry"]
    if name == "ovisocr3-f16":
        import hashlib
        deps = Path(scratch) / "deps"
        sp.check_call([sys.executable, "-m", "pip", "install", "-q", "--target", deps,
                       "transformers==5.16.1", "tokenizers==0.23.3", "numpy==2.2.6",
                       "huggingface-hub==1.33.0", "gguf==0.19.0", "safetensors==0.8.0"])
        env = dict(os.environ, HF_HOME=scratch, PYTHONPATH=str(deps))
        sp.check_call([sys.executable, "-c",
                       "import runpy,sys; from pathlib import Path; "
                       "runpy.run_path('tools/ci-heavy/ovisocr3_native14.py')"
                       "['installed_hf_stop_probe'](Path(sys.argv[1]))", scratch], env=env)
        env["CRISPEMBED_OVISOCR3_HF_STOP_PROOF"] = str(Path(scratch) / "ovisocr3-hf-stop-runtime.json")
        path = Path(scratch) / "ovisocr3-f16.gguf"
        sp.check_call([sys.executable, "models/convert-qwen35-ocr-to-gguf.py",
                       "--model", "ATH-MaaS/OvisOCR3", "--revision", "5f6ce6932efee9ec10c30746db55bd780214b7fd",
                       "--profile", "ovisocr3-hf-reference", "--dtype", "f16", "--output", path],
                      env=env)
        proof = json.loads(Path("tests/results/qwen35-ocr/ovisocr3-native-model.json").read_bytes())
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        print("F16", digest)
        assert digest == proof["producer"]["exports"]["f16"]["model_sha256"]
    else:
        path = download_alias(registry[name], scratch)
    return run_alias(name, path, scratch)


def download_alias(entry, scratch):
    from huggingface_hub import hf_hub_download
    for attempt in range(3):
        try:
            path = hf_hub_download(entry["repo"], entry["path"], revision=entry["revision"], cache_dir=scratch)
            return path
        except OSError:
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def run_alias(name, path, scratch):
    import gguf
    from huggingface_hub import hf_hub_download
    types = {x.name: x.tensor_type.name for x in gguf.GGUFReader(path).tensors}
    (OUT / (name + ".types.json")).write_text(json.dumps(types))
    image = {"smt-fp": "page_transcoda.png", "texo-distill": "formula_quadratic.png",
             "german-ocr-3.1": "cc0/german_official_print.jpg",
             "qari-ocr": "cc0/arabic_printed_line.png"}.get(name, "fox.png")
    sample = "tests/regression/images/" + image
    if REPAIRED and name == "german-ocr-3.1":
        from PIL import Image, ImageDraw, ImageFont
        line = Image.new("RGB", (580, 112), "white")
        font = ImageFont.truetype("DejaVuSans.ttf", 46)
        ImageDraw.Draw(line).text((12, 21), "Grüße aus München 123", font=font, fill="black")
        sample = "german-line.png"
        line.save(sample)
    if name == "surya-det":
        return sp.call(["build/test-surya-det", path, sample])
    if name == "pplcnet-textline-ori":
        return sp.call(["build/test-pplcnet-orientation", path, sample],
                       env=dict(os.environ, PPLCNET_ORIENTATION_GRAPH_PARITY="1"))
    if name.startswith("oxr-"):
        os.environ.update(CRISPEMBED_OXR="1", CRISPEMBED_OXR_FORCE_CPU="1")
        if name.endswith("-layout"):
            return sp.call(["build/test-oxr-dfine-diff", "--model", path, "--image", sample,
                            "--repeat", "2", "--threads", "4"])
    args = ["-m", path, "--ocr", sample, "--ocr-max-tokens", "512"]
    if PADDLE:
        gold = "The quick brown fox jumps over the lazy dog. 12345"
        keys = ["INTERP_POS", "PREPROC", "EXACT_OPS", "NO_DUMMY_PREFIX"]
        for variant, options in [("default", []), ("positions", keys[:1]), ("all", keys)]:
            overrides = {"CRISPEMBED_PADDLEOCR_VL_" + k: "1" for k in options}
            result = sp.run(["build/crispembed", *args, "-t", "4"], capture_output=True, text=True,
                            errors="replace", env=dict(os.environ, **overrides))
            print(variant, result.stderr[-400:], flush=True)
            row = dict(variant=variant, truth=gold, text=" ".join(result.stdout.split()), rc=result.returncode)
            with (OUT / (name + ".jsonl")).open("a") as summary:
                print(json.dumps(row), file=summary)
        return 0
    engine = None
    if name.startswith("teleocr-"):
        os.environ["CRISPEMBED_TELEOCR"] = "1"
        engine = "teleocr"
    elif name.startswith("oxr-"):
        engine = "oxr"
    elif name == "lfm2-vl":
        entry = json.loads(Path("tests/results/ocr-portfolio/registry.json").read_bytes())["registry"][name]
        hf_hub_download(entry["repo"], "mmproj-LFM2.5-VL-3B-F16.gguf",
                        revision=entry["revision"], cache_dir=scratch)
        engine = name
    elif name.startswith("pix2struct"):
        args = ["-m", path, "--pix2struct", sample]
    elif name.startswith("mineru"):
        engine = "mineru25-pro"
        os.environ["CRISPEMBED_MINERU25_PRO"] = "1"
    elif name.startswith("unlimited-ocr2"):
        engine = "unlimited-ocr2"
        os.environ["CRISPEMBED_UNLIMITED_OCR2"] = "1"
    elif name.startswith("minicpm"):
        engine = "minicpm-ocr"
        os.environ.update(CRISPEMBED_MINICPM_OCR="1", CRISPEMBED_QWEN35_OCR="1",
                          CRISPEMBED_QWEN35_QUANT="1")
    elif name.startswith("ovisocr"):
        engine = name.split("-")[0]
        os.environ["CRISPEMBED_" + engine.upper() + "_FRONTEND"] = "1"
        os.environ["CRISPEMBED_" + engine.upper() + "_INFERENCE"] = "1"
        os.environ.update(CRISPEMBED_QWEN35_OCR="1",
                          CRISPEMBED_QWEN35_VISION_PRECISE_NORM="1", CRISPEMBED_QWEN35_VISION_PRECISE_ATTN="1",
                          CRISPEMBED_QWEN35_VISION_CASCADE_NORM="0")
    if engine:
        args = ["--ocr-pipeline", sample, "--ocr-engine", engine, "--ocr-rec", path,
                "--ocr-max-tokens", "512", "--json"]
    if (FAST or REPAIRED) and name.startswith("pix2struct"):
        from PIL import Image
        os.environ["CRISPEMBED_PIX2STRUCT_BENCH"] = "1"
        for mode in ["RGB", "RGBA", "L"]:
            pic = Path(scratch) / f"{mode}.png"
            Image.open(sample).convert(mode).save(pic)
            for dec in ("0", "1"):
                r = sp.run(["build/crispembed", "-m", path, "--pix2struct", pic, "-t", "4",
                            "--pix2struct-max-tokens", "16"], capture_output=True, text=True,
                           errors="replace", env=dict(os.environ, CRISPEMBED_PIX2STRUCT_GGML_DECODE=dec))
                print(mode, dec, r.returncode, repr(r.stdout[:80]), r.stderr[-1600:], flush=True)
    proc = sp.run(["build/crispembed", *args, "-t", "4"], stdout=sp.PIPE, text=True, errors="replace")
    text = proc.stdout.strip()
    if engine and text:
        text = json.loads(text)["full_text"]
    data = dict(alias=name, sample=sample, text=text, rc=proc.returncode, revision=REV)
    (OUT / (name + ".json")).write_text(json.dumps(data))
    return proc.returncode or int(not text.strip())


def line_cases(name, scratch):
    import hashlib
    import urllib.request
    import gguf
    from PIL import Image, ImageDraw, ImageFont
    from huggingface_hub import hf_hub_download
    from rapidfuzz.distance import Levenshtein

    def get(repo, file, revision):
        return hf_hub_download("cstr/" + repo, file, revision=revision, cache_dir=scratch)

    def cli(cmd, truth, variant, **env):
        r = sp.run(["build/crispembed", *cmd, "-t", "4"], text=True, errors="replace",
                   capture_output=True, env=dict(os.environ, **env))
        text = r.stdout.strip()
        if "--ocr-pipeline" in cmd and text.startswith("regions="):
            text = " ".join(text.partition("\n")[2].split())
        row = dict(name=name, variant=variant, rc=r.returncode, truth=truth, text=text,
                   distance=Levenshtein.distance(truth, text), error=r.stderr[-350:] if not text else None)
        with (OUT / (name + ".jsonl")).open("a") as summary:
            print(json.dumps(row), file=summary)

    lang = name.removeprefix("fast-")
    if lang not in LINES:
        det = get("dbnet-ic15-GGUF", "dbnet-ic15-f16.gguf", "980de5fa2523c5b8257fca82f51a5b5de13c9716")
        if name == "dbnet_trocr":
            model = get("trocr-small-printed-GGUF", "trocr-small-printed-q8_0.gguf",
                        "6336865663c9068c3dae952dd514f30fd76d99b1")
        else:
            model = get("parseq-GGUF", name + "-q8_0.gguf", "7c4a81fb963e4580aa55bc91ac5b12d48ea4617c")
        folder = Path("tests/regression/images")
        cases = [(folder / "fox.png", "The quick brown fox jumps over the lazy dog. 12345")]
        cases += [(folder / "cc0" / item["file"], item["text"]) for item in
                  json.loads((folder / "cc0/ground_truth.json").read_bytes())["records"]]
        for image, truth in cases:
            cli(["--ocr-pipeline", image, "--ocr-engine", name.split("-")[0],
                 "--ocr-det", det, "--ocr-rec", model], truth, image.name)
        return 0

    src = "e12c65a915945e4c28e237a9b52bc4a8f39a0cec"
    trained = Path(scratch) / (lang + ".traineddata")
    dataset = "tessdata_best"
    if FAST or name.startswith("fast-"):
        dataset, src = "tessdata_fast", "87416418657359cb625c412a48b6e1d6d41c29bd"
    urllib.request.urlretrieve(f"https://raw.githubusercontent.com/tesseract-ocr/{dataset}/{src}/{trained.name}",
                               trained)
    print("traineddata", hashlib.sha256(trained.read_bytes()).hexdigest())
    face = {"ara": "Noto Sans Arabic", "jpn": "Noto Sans CJK JP", "chi_sim": "Noto Sans CJK SC",
            "kor": "Noto Sans CJK KR"}.get(lang, "DejaVu Sans")
    filename, index = sp.check_output(["fc-match", "-f", "%{file}|%{index}", face], text=True).split("|")
    font = ImageFont.truetype(filename, 40, index=int(index))
    text = LINES[lang]
    x, y, w, h = font.getbbox(text)
    im = Image.new("L", (w-x+24, h-y+20), 255)
    ImageDraw.Draw(im).text((12-x, 10-y), text, font=font, fill=0)
    image = OUT / (name + ".png")
    im.save(image)
    ref = OUT / (name + "-ref.gguf")
    bake = sp.call([sys.executable, "tools/dump_tesseract_reference.py", "--model", trained,
                    "--image", image, "--output", ref])
    fresh = str(Path(scratch) / "source.gguf")
    conv = sp.call([sys.executable, "models/convert-tesseract-to-gguf.py",
                    "--model", trained, "--output", fresh])
    for q in ["source", "f32", "f16", "q8_0", "q4_k"]:
        if q == "source" and conv:
            continue
        model = fresh if q == "source" else get("tesseract-lstm-GGUF", f"tesseract-{lang}-{q}.gguf",
                                                 "e5ec90633b66bc683cb18d941d4f9816ac51127a")
        print(q, {t.name: t.tensor_type.name for t in gguf.GGUFReader(model).tensors}, flush=True)
        if not bake:
            with (OUT / f"{name}-{q}.log").open("w") as log:
                code = sp.call(["build/test-tesseract-lstm-diff", model, ref, image], stdout=log, stderr=sp.STDOUT)
                print(q, "diff", code)
        cli(["-m", model, "--ocr", image], text, q)
        if LINE_CONTROL:
            cli(["-m", model, "--ocr", image], text, q + "-order", CRISPEMBED_TESSERACT_ARABIC_ORDER="1")
            cli(["-m", model, "--ocr", image], text, q + "-beam", CRISPEMBED_TESSERACT_RECODE_BEAM_WIDTH="8")
    return bake or conv


INCLUDE_Q40 = SHARD == "restore40"
Q4_CONTROL = SHARD == "restore4" or INCLUDE_Q40
if Q4_CONTROL:
    SHARD = "paired"
if SHARD in ("mixed", "paired"):
    REV = "9c85a16e1184ca6ed7dc38374eb61ac7340ea481"
    CASES = ["trocr-small-printed-q8_0", "qari-ocr-2b-q8_0", "granite-vision-3.3-2b-q8_0",
             "h2ovl-mississippi-2b-q8_0"]
    if Q4_CONTROL:
        CASES = [n.replace("q8_0", "q4_k") for n in CASES if not n.startswith("h2ovl")]
        if INCLUDE_Q40:
            CASES = [n for n in CASES if not n.startswith("qari")]


if SHARD == "requant":
    REV = "6ef6548d4bfc4c5b44bcf8d0aa7a80ba5fecd593"
    CASES = ["trocr-small-printed-f16", "qari-ocr-2b-f16", "granite-vision-3.3-2b-f16"]


def paired(name, scratch, variants):
    """Test decoded quality of the best stage controls on two fixed inputs."""
    import re
    import unicodedata
    from huggingface_hub import hf_hub_download
    from rapidfuzz.distance import Levenshtein
    folder = Path("tests/regression/images")
    receipt = next(r for r in json.loads((folder / "cc0/ground_truth.json").read_bytes())["records"]
                   if r["file"] == "commons_example_receipt.png")
    cases = {"fox.png": "The quick brown fox jumps over the lazy dog. 12345",
             "cc0/" + receipt["file"]: receipt["text"]}
    if name.startswith("qari"):
        cases = {"cc0/arabic_printed_line.png": "أبجدية عربية", "fox.png": cases["fox.png"]}
    if name.startswith("trocr"):
        det = hf_hub_download("cstr/dbnet-ic15-GGUF", "dbnet-ic15-f16.gguf",
                              revision="980de5fa2523c5b8257fca82f51a5b5de13c9716", cache_dir=scratch)
    for sample, gold in cases.items():
        for label, model in variants.items():
            args = ["-m", model, "--ocr", folder / sample, "--ocr-max-tokens", "512"]
            if name.startswith("trocr"):
                args = ["--ocr-pipeline", folder / sample, "--ocr-engine", "dbnet_trocr",
                        "--ocr-det", det, "--ocr-rec", model, "--json"]
            try:
                r = sp.run(["build/crispembed", *args, "-t", "4"], text=True, capture_output=True,
                           errors="replace", timeout=600)
                code, text = r.returncode, r.stdout.strip()
                if "--json" in args and text:
                    text = json.loads(text)["full_text"]
                if name.startswith("granite"):
                    text = re.sub(r"</?doc>", "", text)
            except sp.TimeoutExpired:
                code, text = 124, ""
            truth, text = (" ".join(unicodedata.normalize("NFC", t).split()) for t in (gold, text))
            row = dict(variant=label + "/" + sample, text=text, truth=truth, rc=code,
                       distance=Levenshtein.distance(truth, text))
            with (OUT / (name + ".jsonl")).open("a") as f:
                print(json.dumps(row), file=f)


def mixed(name, scratch):
    """Replace selected quantized matrices with the corresponding original F16 weights."""
    import gguf
    import re
    from huggingface_hub import hf_hub_download
    p = PROBES[name]
    params = dict(repo_id=p["repo"], revision=p["revision"], cache_dir=scratch)
    base = hf_hub_download(filename=p["file"], **params)
    quant = "q4_k" if Q4_CONTROL else "q8_0"
    full = hf_hub_download(filename=p["file"].replace(quant, "f16"), **params)
    ref = hf_hub_download(filename=p["reference"], **params)
    source = {t.name: t for t in gguf.GGUFReader(full).tensors}
    reader = gguf.GGUFReader(base)
    output = Path(scratch) / "mixed.gguf"
    patterns = {
        "trocr": {"position": r"enc\.embeddings", "attention": r"enc\..*attention",
                  "early": r"enc\.encoder\.layer\.[0-5]\.", "all-vision": r"enc\."},
        "qari": {"attn": r"v\..*attn", "ffn": r"v\..*ffn", "late": r"v\.blk\.(2[4-9]|3[01])\.",
                 "last": r"v\.blk\.31\.", "all-vision": r"v\."},
        "granite": {"attn": r"vis\..*attn", "ffn": r"vis\..*ffn", "late": r"vis\.layer\.2[0-6]\.",
                    "all-vision": r"vis\.", "all-image": r"(?!llm\.)"},
        "h2ovl": {"head": r"l\.lm_head", "embed": r"l\.embed_tokens", "first": r"l\.blk\.[0-3]\.",
                  "attention": r"l\..*attn"},
    }
    settings = next(v for k, v in patterns.items() if name.startswith(k))
    summary = {}
    types = ("Q8_0", "Q4_K", "Q6_K", "Q5_K") if Q4_CONTROL else ("Q8_0",)
    if INCLUDE_Q40:
        types += ("Q4_0",)
    for label, pattern in settings.items():
        if INCLUDE_Q40 and label == "all-image":
            pass
        elif SHARD == "paired" and label != ("attention" if name.startswith("h2ovl") else "all-vision"):
            continue
        writer = gguf.GGUFWriter(output, arch=reader.fields["general.architecture"].contents())
        for field in reader.fields.values():
            if field.name.startswith("GGUF.") or field.name == "general.architecture":
                continue
            kind = field.types[0]
            sub = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
            writer.add_key_value(field.name, field.contents(), kind, sub_type=sub)
        replaced = []
        for t in reader.tensors:
            if re.match(pattern, t.name) and t.tensor_type.name in types:
                replaced.append(t.name)
                assert (source[t.name].shape == t.shape).all()
                t = source[t.name]
                assert t.tensor_type.name in ("F16", "F32")
            writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        if not replaced:
            continue
        cmd = ["build/" + p["target"], output, ref]
        if name.startswith("trocr"):
            os.environ["MATH_OCR_DIFF_REF"] = ref
            enc = next(x for x in gguf.GGUFReader(ref).tensors if x.name == "enc_output")
            cmd[-1] = str(Path(scratch) / "encoder.bin")
            enc.data.astype("float32").tofile(cmd[-1])
        with (OUT / f"{name}-{label}.log").open("w") as log:
            rc = sp.call(cmd, stdout=log, stderr=sp.STDOUT)
        summary[label] = dict(tensors=replaced, rc=rc, bytes_added=output.stat().st_size - Path(base).stat().st_size)
        (OUT / (name + ".json")).write_text(json.dumps(summary))
        if SHARD == "paired":
            variants = {label: output} if label == "all-image" else {quant[:2]: base, label: output, "f16": full}
            paired(name, scratch, variants)
    return int(not summary)


def requant(name, scratch):
    """Rebuild from the high-precision source, recording the actual tensor mix."""
    import gguf
    import hashlib
    from huggingface_hub import hf_hub_download
    p = PROBES[name]
    def fetch(file):
        return hf_hub_download(p["repo"], file, revision=p["revision"], cache_dir=scratch)
    full, ref = fetch(p["file"]), fetch(p["reference"])
    recipes = {"current": [], "protected": ["enc.*"] if name.startswith("trocr") else
               (["v.*"] if name.startswith("qari") else ["vis.*", "proj.*"])}
    if name.startswith("trocr"):
        os.environ["MATH_OCR_DIFF_REF"] = ref
        enc = next(x for x in gguf.GGUFReader(ref).tensors if x.name == "enc_output")
        ref = Path(scratch) / "encoder.bin"
        enc.data.astype("float32").tofile(ref)
    for label, groups in recipes.items():
        file = Path(scratch) / (label + ".gguf")
        rules = [arg for group in groups for arg in ("--tensor-type", group + "=f16")]
        sp.check_call(["build/crispembed-quantize", full, file, "q4_k", *rules])
        prefix = OUT / (name + "-" + label)
        types = {x.name: x.tensor_type.name for x in gguf.GGUFReader(file).tensors}
        with file.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        with (OUT / (prefix.name + ".log")).open("w") as log:
            rc = sp.call(["build/" + p["target"], file, ref], stdout=log, stderr=sp.STDOUT)
        inventory = {key: dict(collections.Counter(v for k, v in types.items() if k.startswith(key)))
                     for key in ("enc.", "vis.", "proj.", "v.", "llm.", "dec.", "l.")
                     if any(k.startswith(key) for k in types)}
        (OUT / (prefix.name + ".recipe.json")).write_text(json.dumps(dict(
            sha256=digest, size=file.stat().st_size, types=inventory, rules=rules, diff_rc=rc)))
        paired(name, scratch, {label: file})
        file.unlink()
    return 0


def worker(name, scratch):
    if SHARD == "requant":
        return requant(name, scratch)
    if SHARD in ("mixed", "paired"):
        return mixed(name, scratch)
    if SHARD == "aliases" and name in ALIASES:
        return alias_probe(name, scratch)
    if FAST and name.startswith("pix2struct"):
        return alias_probe(name, scratch)
    if SHARD == "lines" and (not FAST or name in LINES) and not name.startswith("teleocr-"):
        if name in PROBES:
            os.environ["CRISPEMBED_PPOCRV6_DET_GRAPH_COMPARE"] = "1"
            return precision(name, scratch)
        return line_cases(name, scratch)
    if name in ACCEPTED:
        load_flags = {"qwen-research": "CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE",
                      "lfm1.0": "CRISPEMBED_ACCEPT_LFM_LICENSE",
                      "oxr": "CRISPEMBED_ACCEPT_OXR_LICENSE",
                      "tongyi-qianwen-research": "CRISPEMBED_ACCEPT_TONGYI_QIANWEN_LICENSE",
                      "cc-by-nc-4.0": "CRISPEMBED_ACCEPT_CC_BY_NC_LICENSE",
                      "cc-by-nc-sa-3.0": "CRISPEMBED_ACCEPT_CC_BY_NC_LICENSE"}
        os.environ[load_flags[ACCEPTED[name]]] = "1"
    if SHARD == "extended" or RECODED:
        return alias_probe(name, scratch)
    if SHARD == "pages":
        return pages(name, scratch)
    if name in PROBES:
        return precision(name, scratch)
    import gguf
    sys.path.insert(0, str(ROOT / "tests/regression"))
    import run_one as runner
    manifest = runner.load_manifest(runner.DEFAULT_MANIFEST)
    if name == "jina-ocr-v1":
        manifest["models"].append(dict(name=name, sample="tests/regression/images/fox.png",
            gguf=dict(repo="cstr/jina-ocr-v1-GGUF", file="jina-ocr-v1-q8_0.gguf",
                      revision="b27a3836fdab18dd3f1c51e1d41a5038b406a000"),
            expected_text="The quick brown fox jumps over the lazy dog. 12345"))
    entry = runner.find_model(manifest, name)
    data = {"entry": entry, "revision": REV}
    path = OUT / (name + ".json")

    def save():
        path.write_text(json.dumps(data, indent=1))

    download, ocr, diff = runner.hf_download, runner.run_ocr, runner.run_diff

    def audit(repo, file, *args, **kw):
        model = download(repo, file, *args, **kw)
        if model and file == entry["gguf"]["file"]:
            reader = gguf.GGUFReader(str(model))
            types = {x.name: x.tensor_type.name for x in reader.tensors}
            data["types"] = dict(collections.Counter(types.values()))
            (OUT / (name + ".types.json")).write_text(json.dumps(types))
            save()
        return model

    def decode(*args, **kw):
        text = ocr(*args, **kw)
        data["text"] = text
        if hasattr(runner, "transcript"):
            text = runner.transcript(entry, text)
        expected = entry.get("expected_text")
        if expected is not None:
            data["cer"] = runner.char_error_rate(expected, text)
        save()
        return text

    def compare(*args, **kw):
        run = sp.run

        def record(*a, **k):
            proc = run(*a, **k)
            data["raw_diff"] = proc.stdout + "\n" + proc.stderr[-12000:]
            data["exit"] = proc.returncode
            save()
            return proc

        sp.run = record
        try:
            data["stages"] = diff(*args, **kw)
            save()
            return data["stages"]
        finally:
            sp.run = run

    runner.hf_download, runner.run_ocr, runner.run_diff = audit, decode, compare
    save()
    return runner.regression_for(name, manifest, Path(scratch), False)


def main():
    run = sp.check_call
    run(["git", "init", "-q", str(ROOT)])
    os.chdir(ROOT)
    run(["git", "fetch", "--depth=1", "https://github.com/CrispStrobe/CrispEmbed.git", REV])
    run(["git", "checkout", "-q", "FETCH_HEAD"])
    sys.path.insert(0, str(ROOT))
    import kaggle_harness as h
    h.init_progress()
    with h.build_heartbeat("prepare"):
        run(["git", "submodule", "update", "--init", "--depth=1", "ggml"])
        run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub==0.36.0",
             "gguf==0.17.1", "rapidfuzz==3.14.3"])
        h.install_build_toolchain()
        if REPAIRED:
            run(["apt-get", "install", "-y", "fonts-dejavu-core"])
        if SHARD == "lines":
            run(["apt-get", "install", "-y", "fontconfig", "fonts-noto-core", "fonts-noto-cjk", "tesseract-ocr"])
    entries = json.loads(Path("tests/regression/manifest.json").read_bytes())["models"]
    targets = {x["diff"]["binary"] for x in entries if x["name"] in CASES and x.get("diff")}
    if SHARD == "requant":
        targets = {PROBES[x]["target"] for x in CASES} | {"crispembed-quantize"}
    elif SHARD in ("precision", "mixed", "paired"):
        targets = {PROBES[x]["target"] for x in CASES}
    elif SHARD == "extended":
        targets = {"test-surya-det", "test-pplcnet-orientation", "test-oxr-dfine-diff"}
    elif SHARD == "pages":
        targets = {"crispembed-quantize"} if PANEL_MODE.startswith("gridmix") else set()
    elif SHARD == "lines":
        targets.update({"test-tesseract-lstm-diff", "test-ppocrv6-det-diff"})
    elif SHARD == "recheck":
        targets.update(PROBES[n]["target"] for n in CASES if n in PROBES)
    else:
        assert set(CASES) <= {x["name"] for x in entries} | set(ALIASES)
    with h.build_heartbeat("build"):
        run(["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release",
             "-DGGML_CUDA=OFF", "-DGGML_VULKAN=OFF", *h.cache_and_link_flags()])
        run(["cmake", "--build", "build", "-j", str(min(4, len(os.sched_getaffinity(0)))),
             "--target", "crispembed-cli", *sorted(targets)])
    os.environ["LD_LIBRARY_PATH"] = str(ROOT / "build")
    for name in CASES:
        start = time.monotonic()
        h.step(name)
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, h.build_heartbeat(name):
            with (OUT / (name + ".log")).open("w") as log:
                proc = sp.Popen([sys.executable, str(SCRIPT), name, tmp],
                                stdout=log, stderr=sp.STDOUT, start_new_session=True)
                try:
                    code = proc.wait(timeout=6600 if SHARD in ("pages", "paired", "requant") else 1200)
                except sp.TimeoutExpired:
                    os.killpg(proc.pid, 9)
                    proc.wait()
                    code = 124
            row = dict(name=name, code=code, seconds=round(time.monotonic()-start, 2))
            print(row, flush=True)
            with (OUT / "index.jsonl").open("a") as summary:
                print(json.dumps(row), file=summary)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] in CASES:
        raise SystemExit(worker(*sys.argv[1:]))
    main()
