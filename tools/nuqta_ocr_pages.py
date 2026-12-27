#!/usr/bin/env python3
"""Score the four frozen PDFium pages and audit their paired Nuqta CPU reports."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import unicodedata

from nuqta_ocr_cross import inventory
from nuqta_ocr_cross_report import summarize as continuation, targets
from nuqta_ocr_dump import SOURCE, STOPS, check, digest, validate_ids
from nuqta_ocr_history import key as state_key
from nuqta_ocr_history_report import read_states
from nuqta_ocr_operator_report import read_log
from nuqta_ocr_panel import PANEL, score
from nuqta_ocr_report import summarize

PAGES = PANEL / "pages"
CASES = ("dues", "order", "room", "visit")
NUMBER = re.compile(r"[+−-]?\d+(?:[.,:/٫٬-]\d+)*")


def measure(truth, text):
    """Count complete numbers in reading order and retain literal LF boundaries."""
    ref, hyp = (unicodedata.normalize("NFC", s) for s in (truth, text))
    lines, output = ref.split("\n"), hyp.split("\n")
    return dict(text=text, exact=truth == text, **score(ref, hyp),
                numbers=NUMBER.findall(hyp), numbers_equal=NUMBER.findall(ref) == NUMBER.findall(hyp),
                numbers_by_line_equal=list(map(NUMBER.findall, lines)) == list(map(NUMBER.findall, output)),
                output_lines=len(output), exact_lines=sum(a == b for a, b in zip(lines, output)))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_job(root, anchor, control):
    hashes = {}
    for line in (root / "hashes.txt").read_text().splitlines():
        sha, name = line.split()
        if name in hashes:
            raise ValueError(f"Duplicate hash for {name}")
        hashes[name] = sha
    # Rebuilt executables may differ between temporary build directories.
    # Record their actual hashes and require the pinned tool sources and GGUFs.
    binaries = {name: hashes.pop(name) for name in ("build/test-nuqta-ocr-diff", "build/crispembed-quantize")}
    if any(not re.fullmatch("[0-9a-f]{64}", sha) for sha in binaries.values()):
        raise ValueError("Invalid binary hashes")
    expected = {name: sha for name, sha in anchor["hashes"].items() if name.startswith(("tests/", "tools/"))}
    if control:
        expected["f32.gguf"] = read(PANEL / "cross.json")["hashes"]["f32.gguf"]
    else:
        if read(root / "only.json") != anchor["overrides"]["only"]:
            raise ValueError("Wrong projection or storage change")
        for model in ("f16.gguf", "first.gguf", "only.gguf"):
            expected[model] = anchor["hashes"][model]
    if hashes != expected:
        raise ValueError(f"Different probe or weights in {root}")
    return binaries


def check_order(folder, variants):
    """Match the ordered runner side log, independent of the per-variant file names."""
    summaries = [line for line in (folder / "check.log").read_text().splitlines() if line.startswith("METRICS ")]
    observed = []
    for tag in variants:
        metrics, = (line for line in (folder / (tag + ".diff")).read_text().splitlines()
                    if line.startswith("METRICS "))
        observed.append(metrics)
    if observed != summaries or len(set(observed)) != len(variants):
        raise ValueError(f"Unverified variant order for {folder}")


def native(directory, variant, capture, tokenizer, truth):
    log = directory / (variant + ".diff")
    ids = capture["f32"]["ids"]
    run = summarize(log, ids, "f32" if variant == "f32" else "q4_k")
    predicted = run["different_ids"] or ids
    text = tokenizer.decode(predicted)
    tokens, steps = capture["prompt_tokens"], len(ids)
    if run["native"] != dict(prompt_tokens=tokens, decoded=text):
        raise ValueError("Native prompt or decoded text mismatch")

    # Bind the worker's raw-state checks to the exact decision history and diff log.
    report = directory / (variant + ".json")
    replay = read(report)
    base = replay["baseline"]
    cross = read(directory / "cross.json")
    history = read(directory / "history.json")
    dims = inventory(tokens, steps)
    shapes = {k: dims[t] for k, t in targets(tokens, steps).items()}
    rows = read_log(log, shapes, label="CROSS", summary_name="CROSSED")
    states = read_states(log, steps)
    results = replay["results"]
    if (history["reference"] != capture["artifacts"]["official-delta.gguf"]
            or history["sha256"] != cross["history"] or base["history_sha256"] != cross["history"]
            or replay["reference"] != cross["sha256"] or base["log_sha256"] != run["log_sha256"]
            or base["text"] != text or base["history_comparisons"] != len(states)
            or base["min_score_cos"] != run["worst_score"]["global_cos"]
            or list(rows) != list(results) or len(rows) != replay["comparisons"]
            or replay["continuation"] != continuation(results, steps)):
        raise ValueError(f"Unpaired history or replay for {log}")
    for key, fields in rows.items():
        row = results[key]
        if (row["passed"] != bool(int(fields[-1])) or row["max_abs"] != float(fields[3])
                or row["rms"] != float(fields[5])):
            raise ValueError(f"Inconsistent cross replay at {key}")
    for i in range(steps):
        if rows[f"cross.{i}." + ("nnn" if i else "noo")] != states[state_key(i, 1)]:
            raise ValueError(f"Layer 1 replay differs from decoder at decision {i}")
    state = replay["continuation"]["nnn"]
    if state["negative"] != base["layers"]["1"]["negative_rows"]:
        raise ValueError("Layer 1 replay and decoder disagree")
    return dict(**measure(truth, text), ids=predicted, report_sha256=digest(report),
                layer1_negative=state["negative"], layer1_rows=state["rows"],
                layer1_rms=math.sqrt(sum(results[f"cross.{i}.nnn"]["rms"] ** 2
                                         for i in range(1, steps)) / (steps - 1)),
                **{k: run[k] for k in ("comparisons", "log_sha256", "first_failure", "strict_failures",
                                       "calibrated_failures", "first_difference", "greedy_ids_equal",
                                       "lowest_intermediate_row", "worst_score", "max_score_abs",
                                       "logit_gate_this_case", "seconds", "peak_kib")})


def projection(first, only):
    """Check that the earliest changed DIFF statistics are at layer 0 output."""
    def rows(path):
        return [line.split()[1:] for line in path.read_text().splitlines() if line.startswith("DIFF ")]

    a, b = rows(first), rows(only)
    if [row[:2] for row in a] != [row[:2] for row in b]:
        raise ValueError("Unpaired decoder stages")
    index = next((i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]), None)
    if index is None or a[index][0] != "prefill.decoder.layer.0":
        raise ValueError("Unexpected first projection difference")
    for key in ("prefill.cache.0.conv_states", "prefill.cache.0.recurrent_states"):
        before, = [row for row in a if row[0] == key]
        if before not in b:
            raise ValueError("Layer 0 input cache changed")
    return dict(equal_prefix=index, stage=a[index][0],
                first_rms=float(a[index][6]), only_rms=float(b[index][6]))


def aggregate(cases, variant):
    if set(cases) != set(CASES):
        raise ValueError("Incomplete PDF set")
    runs = [case["runs"][variant] for case in cases.values()]
    totals = {k: sum(run[k] for run in runs) for k in ("exact", "nfc_characters", "edits", "exact_lines",
                                                        "numbers_equal", "numbers_by_line_equal")}
    totals["cer"] = totals["edits"] / totals["nfc_characters"]
    if variant in ("first", "only", "f32"):
        for k in ("comparisons", "strict_failures", "calibrated_failures", "greedy_ids_equal",
                  "layer1_negative", "layer1_rows"):
            totals[k] = sum(run[k] for run in runs)
        totals.update(min_score_cos=min(run["worst_score"]["global_cos"] for run in runs),
                      peak_kib=max(run["peak_kib"] for run in runs))
    return totals


def line_runs(path, case, capture, tokenizer, page):
    """Check original behavior and strip pixels before scoring either intervention."""
    from nuqta_ocr_lines import EXPLICIT, bands
    from PIL import Image

    record = read(path)
    base, explicit = record["baseline"], record["explicit"]
    if (record["script"] != digest(Path(__file__).with_name("nuqta_ocr_lines.py"))
            or record["revision"] != capture["revision"] or record["upstream"] != capture["upstream"]
            or record["image"] != case["image_sha256"] or record["explicit_prompt"] != EXPLICIT
            or base["prompt_tokens"] != capture["prompt_tokens"]
            or any(base[k] != capture["bf16"][k] for k in ("ids", "text"))):
        raise ValueError(f"Unmatched BF16 line control in {path}")

    def verify(image, run):
        ids = run["ids"]
        validate_ids(ids, len(ids))
        if (len(ids) > 96 or tokenizer.decode(ids) != run["text"]
                or list(image.size) != run["size"] or sha256(image.tobytes()).hexdigest() != run["rgb_sha256"]):
            raise ValueError(f"Invalid source decode or pixels in {path}")

    lines = record["lines"]
    with Image.open(page) as image:
        verify(image, base)
        verify(image, explicit)
        spans = bands(image)
        if record["intervals"] != list(map(list, spans)):
            raise ValueError("Unexpected line boundaries")
        for (start, end), line in zip(spans, lines, strict=True):
            verify(image.crop((0, start, image.width, end)), line)

    return dict(explicit=dict(**measure(case["text"], explicit["text"]), seconds=explicit["seconds"],
                              ids=explicit["ids"], prompt_tokens=explicit["prompt_tokens"]),
                strips=dict(**measure(case["text"], "\n".join(line["text"] for line in lines)),
                            seconds=round(sum(line["seconds"] for line in lines), 3),
                            intervals=record["intervals"], lines=lines,
                            control_seconds=base["seconds"], report_sha256=digest(path)))


def reader_runs(path, case, capture, runs, weights):
    """The standalone reader must reproduce the whole-page run without any reference."""
    original = runs["first"]
    strips = runs["strips"]
    record = read(path)
    page = record["page"]
    if (record["image"] != case["image_sha256"] or record["weights"] != weights
            or record["reader"] != digest(Path(__file__).with_name("nuqta_ocr_line_reader.py"))
            or record["splitter"] != digest(Path(__file__).with_name("nuqta_ocr_lines.py"))
            or not re.fullmatch("[0-9a-f]{64}", record["probe"])
            or page["prompt_tokens"] != capture["prompt_tokens"] or page["text"] != original["text"]
            or page["generated"] != len(original["ids"]) or page["stop"] != original["ids"][-1]):
        raise ValueError(f"Different standalone page, model or script in {path}")
    lines = record["lines"]
    for row, source, interval in zip(lines, strips["lines"], strips["intervals"], strict=True):
        if (row["interval"] != interval or row["rgb_sha256"] != source["rgb_sha256"]
                or row["prompt_tokens"] != source["prompt_tokens"] or row["stop"] not in STOPS
                or not 1 <= row["generated"] <= 256 or not row["text"]):
            raise ValueError(f"Different strip or incomplete read in {path}")
    return dict(**measure(case["text"], "\n".join(line["text"] for line in lines)),
                page_seconds=page["seconds"], seconds=round(sum(line["seconds"] for line in lines), 3),
                probe=record["probe"], report_sha256=digest(path), lines=lines)


def report(slips, cards, control, model, lines=None, readers=None):
    import tokenizers
    from PIL import Image

    if readers and not lines:
        raise ValueError("Provide the original line controls for matched pixels")
    anchor = read(PANEL / "output-projection.json")
    profile = read(PANEL / "invoice-capture.json")
    if tokenizers.__version__ != anchor["versions"]["tokenizers"]:
        raise ValueError("Wrong tokenizer version")
    check(model, {"tokenizer.json": SOURCE["tokenizer.json"]})
    tokenizer = tokenizers.Tokenizer.from_file(str(model / "tokenizer.json"))
    binaries = {name: check_job(root, anchor, name == "control")
                for name, root in (("slips", slips), ("cards", cards), ("control", control))}
    cases = {}
    fixtures = read(PAGES / "truth.json")["pages"]
    if set(fixtures) != set(CASES):
        raise ValueError("Wrong page selection")
    for name in CASES:
        case = fixtures[name]
        truth = case["text"]
        check(PAGES, {name + ".png": case["image_sha256"], name + ".pdf": case["pdf_sha256"]})
        with Image.open(PAGES / (name + ".png")) as image:
            if list(image.size) != case["size"] or sha256(image.convert("RGB").tobytes()).hexdigest() != case["rgb_sha256"]:
                raise ValueError("Different PDF raster")
        folder = (slips if name in ("dues", "order") else cards) / name
        hashes = {f: digest(folder / f) for f in ("capture.json", "reference.json", "taps.json",
                                                  "cross.json", "history.json")}
        check(control / name, hashes)
        check_order(folder, ("first", "only"))
        check_order(control / name, ("f32",))
        capture = read(folder / "capture.json")
        keys = ("source", "revision", "upstream", "source_hashes", "upstream_hashes",
                "threads", "stops", "enable_thinking", "rendered_prompt")
        if (any(capture[k] != profile[k] for k in keys) or capture["versions"] != anchor["versions"]
                or capture["max_new_tokens"] != 96 or capture["artifacts"]["reference.json"] != hashes["reference.json"]
                or any(capture[k] != case[k] for k in ("image_sha256", "size", "rgb_sha256"))):
            raise ValueError(f"Different capture for {name}")
        runs = {}
        for tag in ("bf16", "f32"):
            original = capture[tag]
            ids = original["ids"]
            validate_ids(ids, len(ids))
            if len(ids) > 96 or tokenizer.decode(ids) != original["text"]:
                raise ValueError(f"Invalid original decode for {name}")
            runs["source_" + tag] = dict(ids=ids, **measure(truth, original["text"]))
        for tag in ("f32", "first", "only"):
            runs[tag] = native(control / name if tag == "f32" else folder, tag, capture, tokenizer, truth)
        if lines:
            runs.update(line_runs(lines / (name + ".json"), case, capture, tokenizer, PAGES / (name + ".png")))
        if readers:
            root = readers[0] if name in ("dues", "order") else readers[1]
            runs["first_strips"] = reader_runs(root / name / (name + ".json"), case, capture, runs,
                                               anchor["hashes"]["first.gguf"])
        change = projection(folder / "first.diff", folder / "only.diff")
        cases[name] = dict(hashes=hashes, grid=capture["grid"], prompt_tokens=capture["prompt_tokens"],
                           projection=change,
                           stages=capture["npz_stages"], reference=capture["artifacts"]["official-delta.gguf"],
                           runs=runs)
    return dict(truth_sha256=digest(PAGES / "truth.json"), binaries=binaries,
                totals={tag: aggregate(cases, tag) for tag in cases["dues"]["runs"]},
                cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("slips", "cards", "control", "model"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--lines", type=Path, help="additional BF16 source-only line controls")
    parser.add_argument("--readers", nargs=2, type=Path, help="standalone slip and card result roots")
    opt = parser.parse_args()
    print(json.dumps(report(**vars(opt)), indent=2, ensure_ascii=False, allow_nan=False))
