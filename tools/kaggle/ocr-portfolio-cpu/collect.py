"""Reduce hosted stdout to named scores. Supply one directory per downloaded shard."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re


def stages(log):
    """Keep the worst repeated comparison, and record absent data independently."""
    taps = {}
    pending = ""
    # stderr can interrupt a buffered stdout verdict in a combined job log.
    log = re.sub(r"crispembed_diff: loaded \d+ tensors from [^\n]*\n", "", log)
    for line in log.splitlines():
        if " FAIL diff " in line:
            continue
        anchor = re.search(r"C\+\+ stage: (\S+)", line)
        if anchor:
            pending = anchor[1]
        match = re.search(r"\bcos(?:_min)?=([^\s,]+)", line)
        if not match:
            continue
        label = line[:match.start()].strip()
        label = re.sub(r"^(?:\[[^\]]+\]\s*|diff )", "", label)
        label = re.sub(r"\s+(?:n=\d+|\(\d+x[\dx]+\))$", "", label).rstrip(":") or pending
        if not re.fullmatch(r"[a-zA-Z0-9._:/-]+", label) or "/" in label:
            continue
        pending = ""
        if not label or label.startswith(("row ", "token ")):
            continue
        verdict = re.search(r"\b(PASS|FAIL|SKIP)\b", line)
        if not verdict:
            continue
        metrics = {}
        for key, value in re.findall(r"(cos(?:_min|_glob(?:al)?|_mean)?|max_abs|mean_abs|rms|\|mine\||\|ref\|)=([-+.\deE]+)", line):
            metrics[key] = float(value)
        missing = metrics.get("|mine|") == metrics.get("|ref|") == 0 and verdict[1] == "FAIL"
        score = float(match[1])
        valid = math.isfinite(score) and not missing and verdict[1] != "SKIP"
        item = {"status": verdict[1] if valid else "unavailable",
                "cos": score if valid else None}
        if valid:
            item.update({k: v for k, v in metrics.items() if not k.startswith("cos") and math.isfinite(v)})
        prior = taps.get(label)
        if not prior or prior["cos"] is not None and (not valid or score < prior["cos"]):
            taps[label] = item
    return taps


def describe(log):
    taps = stages(log)
    counts = dict(Counter(t["status"] for t in taps.values()))
    first = next((name for name, row in taps.items() if row["status"] == "FAIL"), None)
    return dict(counts=counts, first_failure=first, stages=taps)


def fox(alias, text):
    """Keep structural payload differences separate from visible fox text."""
    truth = "The quick brown fox jumps over the lazy dog. 12345"
    raw = " ".join(text.split())
    if alias.startswith("unlimited-ocr2"):
        text = re.sub(r"^<PAGE><BLOCK>text\[\d+, \d+, \d+, \d+\]<FORK>", "", text)
    if alias.startswith("granite-vision"):
        text = re.sub(r"</?doc>", "", text)
    return dict(raw_exact=raw == truth, fox_exact=" ".join(text.split()) == truth,
                token_id_fallback=bool(re.fullmatch(r"\d+(,\d+){5,}", raw)),
                has_digits="12345" in text)


def controls(folder):
    results = {}
    metadata = {}
    for path in folder.glob("*.json"):
        data = json.loads(path.read_bytes())
        if not isinstance(data, dict):
            continue
        if path.name.endswith(".recipe.json"):
            metadata[path.name.removesuffix(".recipe.json")] = {
                key: data[key] for key in ("sha256", "size", "types", "rules", "diff_rc")}
        elif path.name == "native.json":
            gold = json.loads((folder / "python.json").read_bytes())
            for name, run in data.items():
                tokens = run["tokens"]
                expected = gold["generated"]
                d = next((i for i, pair in enumerate(zip(tokens, expected)) if pair[0] != pair[1]),
                         None if len(tokens) == len(expected) else min(len(tokens), len(expected)))
                metadata[name] = dict(exact=tokens == expected, first_token_difference=d,
                                      token_count=len(tokens), reference_count=len(expected),
                                      source=gold["source"], weights=gold["weights"])
                recipe = folder / (name + ".types.json")
                if recipe.is_file():
                    types = json.loads(recipe.read_bytes())
                    if all(key in types for key in ("base", "flags", "storage")):
                        metadata[name]["recipe"] = {key: types[key] for key in ("base", "flags", "storage")}
                for key in ("rc", "bytes", "eos", "prompt_match", "taps", "promoted", "cli_rc", "cli_exact"):
                    if key in run:
                        metadata[name][key] = run[key]
        elif "results" in data and "tensors" in data:
            for name, run in data["results"].items():
                metadata[name] = dict(source=data["source"], weights=data["weights"],
                                      bytes=run["size"], exact=run["exact_manifest"])
        elif path.stem.endswith(("-q8_0", "-q4_k")):
            for name, run in data.items():
                metadata[path.stem + "-" + name] = dict(bytes_added=run["bytes_added"],
                                                        promoted=run["tensors"], rc=run["rc"])
    for path in sorted(folder.glob("*.log")):
        log = path.read_text(encoding="utf-8", errors="replace")
        row = describe(log)
        if not row["stages"] and path.stem not in metadata:
            continue
        row.update(metadata.get(path.stem, {}))
        results[path.stem] = row
        for line in log.splitlines():
            if "argmax logits" in line:
                match = re.search(r"(\d+)/(\d+)", line)
                if match:
                    row["argmax"] = match[0]
    return results


def easyocr(folder):
    report = json.loads((folder / "report.json").read_bytes())
    return dict(model=report.get("model", "english_g2"), source=report["source"],
                lines={k: v for k, v in report["verdict"].items() if k.startswith("lines.")},
                pages={name: {arm: dict(rc=run["rc"], regions=run["json"].get("n_regions"),
                                       cer=run.get("cer")) for arm, run in variants.items()}
                       for name, variants in report["page"].items()})


def samples(folder):
    from rapidfuzz.distance import Levenshtein
    results = {}
    for path in sorted(folder.glob("*.jsonl")):
        if path.name == "index.jsonl":
            continue
        for line in path.read_bytes().splitlines():
            r = json.loads(line)
            if "truth" not in r:
                if "page" in r:
                    if r["page"] in results.get(path.stem, {}):
                        raise ValueError(f"duplicate page {path.stem}/{r['page']}")
                    page = {
                        k: v for k, v in r.items() if k not in ("error", "page", "model")}
                    log = folder / f"{path.stem}-{Path(r['page']).name}.log"
                    if log.is_file():
                        transcript = log.read_text(encoding="utf-8").partition("\n---\n")[0]
                        if len(transcript) != r["length"]:
                            raise ValueError(f"mismatched transcript for {log.name}")
                        words = transcript.split()
                        if len(words) >= 3:
                            page["opening_trigram_count"] = sum(
                                words[i:i+3] == words[:3] for i in range(len(words) - 2))
                        packed = re.search(r"granite_ocr-bench\] grid=(\d+)x(\d+) packed=(\d+)",
                                           log.read_text(encoding="utf-8"))
                        if packed:
                            page["grid"] = [int(packed[1]), int(packed[2])]
                            page["packed"] = int(packed[3])
                    results.setdefault(path.stem, {})[r["page"]] = page
                continue
            text = r["text"]
            truth = r["truth"]
            if path.stem.startswith(("dbnet_", "parseq")):
                text = re.sub(r"^regions=\d+\s+mean_conf=\S+[^\n]*(?:\n|$)", "", text)
                text, truth = (" ".join(v.split()) for v in (text, truth))
            key = r["variant"]
            if key in results.get(path.stem, {}):
                raise ValueError(f"duplicate case {path.stem}/{key}")
            row = dict(rc=r["rc"], length=len(text), gold=len(truth),
                       edits=Levenshtein.distance(truth, text) if not r["rc"] and text else None)
            log = folder / f"{path.stem}-{key}.log"
            if log.exists():
                text_log = log.read_text(encoding="utf-8", errors="replace")
                row.update(describe(text_log))
                spec = re.search(r"tesseract_lstm: loaded (\[.*?\])", text_log)
                if spec:
                    row["network"] = spec[1]
                row["decode_mismatch"] = "decoded output mismatch" in text_log
            results.setdefault(path.stem, {})[key] = row
    return results


def summarize(directory):
    records = {}
    for line in (directory / "index.jsonl").read_text().splitlines():
        row = json.loads(line)
        name = row.pop("name")
        if name in records:
            raise ValueError(f"duplicate case {name}")
        log = (directory / (name + ".log")).read_text(encoding="utf-8", errors="replace")
        meta = directory / (name + ".json")
        if meta.exists():
            result = json.loads(meta.read_bytes())
            log += "\n" + result.get("raw_diff", "")
            if "entry" in result:
                entry = result["entry"]
                row["model"] = entry["gguf"]["file"]
                row["has_expected"] = entry.get("expected_text") is not None
                if entry.get("diff"):
                    row["diff_configured"] = True
            if "text" in result:
                row["output_length"] = len(result["text"])
                if result.get("sample", "").endswith("/fox.png") and result.get("alias"):
                    row.update(fox(result["alias"], result["text"]))
                elif result.get("sample") == "german-line.png":
                    row["line_exact"] = result["text"] == "Grüße aus München 123"
                elif result.get("alias") == "qari-ocr":
                    row["line_exact"] = result["text"] == "أبجدية عربية"
            for key in ["cer", "sample", "revision", "exit"]:
                if key in result:
                    row[key] = result[key]
        path = directory / (name + ".types.json")
        if path.exists():
            types = json.loads(path.read_bytes())
            row["storage"] = dict(Counter(types.values()))
            groups = {}
            for key, dtype in types.items():
                prefix = key.partition(".")[0]
                if prefix in {"v", "vis", "enc", "proj", "vit", "qe"}:
                    groups.setdefault(prefix, Counter())[dtype] += 1
            if groups:
                row["storage_by_prefix"] = groups
            row["selected"] = {k: v for k, v in types.items() if
                               re.search(r"(?:head|patch_embed|proj\.linear_\d|merger\.fc\d|embed_tokens|llm\.embed|output)\.weight$", k)}
        if "requires acceptance" in log or "restricted licence" in log:
            row["blocked"] = "license"
        if "SKIP diff-harness" in log:
            row["blocked"] = "reference"
        if "TypeError: string indices" in log:
            row["blocked"] = "detector schema"
        if "IncompleteRead" in log and row["code"]:
            row["blocked"] = "incomplete download"
        if "GGML_ASSERT(" in log and row["code"]:
            row["blocked"] = "GGML assertion"
        if row["code"] == 124:
            row["blocked"] = "timeout"
        if row.get("token_id_fallback"):
            row["blocked"] = "raw IDs"
        if "needs --ocr-rec FILE, an empty custom prompt, and all three gates" in log:
            row["blocked"] = "missing engine gate"
        if "installed HF EOS runtime proof absent" in log:
            row["blocked"] = "missing EOS proof"
        if name.startswith("pix2struct"):
            row["decode_controls"] = {
                mode + "-graph" + arm: int(rc)
                for mode, arm, rc in re.findall(r"^(RGBA?|L) ([01]) (-?\d+) ", log, re.M)}
        if "No vision tensors" in log and "LLM decoder test" not in log:
            row["blocked"] = "unsupported reference"
        row.update(describe(log))
        records[name] = row
    return records


def internvl(folder):
    """Keep distinct source taps, numerical errors and complete token comparisons."""
    data = json.loads((folder / "internvl2-fresh-compare.json").read_bytes())
    if data["status"] != "complete" or not data["cases"]:
        raise ValueError("Incomplete upstream comparison")
    result = {k: data[k] for k in ("source_commit", "upstream", "gguf_repository", "gguf_revision")}
    cases = result["cases"] = {}
    for name, case in data["cases"].items():
        upstream = case["upstream"]
        expected = set(upstream["stage_shapes"])
        if not {"llm_logits", "llm_output_norm", "image_embeds"} <= expected:
            raise ValueError(f"Missing upstream tensors for {name}")
        source = {k: upstream[k] for k in ("n_tiles", "n_image_tokens", "prompt_sha256", "completion_sha256",
                                          "reference_gguf_sha256", "packages", "completion_ids")}
        variants = {}
        cases[name] = dict(image_sha256=case["image_sha256"], source=source, variants=variants)
        if not case["variants"]:
            raise ValueError(f"No native runs for {name}")
        for label, run in case["variants"].items():
            native = run["native"]
            if not native["generate_ok"] or native["n_tiles"] != source["n_tiles"]:
                raise ValueError(f"Invalid decode for {name}/{label}")
            taps = run["stages"]
            stages = {s["name"]: {k: v for k, v in s.items() if k != "name"} for s in taps}
            if len(stages) != len(taps) or set(stages) != expected:
                raise ValueError(f"Stage mismatch for {name}/{label}: {expected ^ set(stages)}")
            variants[label] = dict(sha256=run["gguf"]["sha256"], stages=stages,
                                   passed=sum(s["pass_cos_0999"] for s in taps),
                                   eos=native["generate_eos"], capped=native["generate_capped"],
                                   ids=native["generate_ids"], exact=native["generate_ids"] == source["completion_ids"],
                                   first_difference=run["decoded_comparison"]["first_differing_index"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    modes = {"controls": controls, "samples": samples, "summarize": summarize, "easyocr": easyocr,
             "internvl": internvl}
    parser.add_argument("--mode", choices=modes, default="summarize")
    args = parser.parse_args()
    reduce = modes[args.mode]
    args.output.write_text(json.dumps(reduce(args.folder), indent=1, allow_nan=False) + "\n")
