"""Fit two matched Arabic POS heads and calibrate contextual and lexical repairs."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import subprocess

import gguf
import numpy as np
import torch
from torch.nn import functional as F

import arabic_chainbank_pos as chainbank
import arabic_contrast_frames as frames
import arabic_context_prior as context
import arabic_dual_pos as dual
import arabic_split_choice as splitters
from arabic_morph_pos import EXPECTED
from arabic_name_candidates import modern_pos
from arabic_passage_audit import SHA, SOURCE, source_rows
from cheikho_clitic_projection import conjunction
from compact_gguf import model_from_gguf
from eval_spans import Sentence
from paired_pos import compare
from prepare_ud import MANIFEST, POS
from report_refinement import V3, check, digest, read
from tafsir_encoder_fit import packed
from train_pos import SPECIAL
from train_split import load as load_split
from transfer_pos import SOURCES, inputs, normalize, overlaps


SEALED = Path("ar.contrast-pos-fit.json")
SCORES = Path("ar.contrast-pos-scores.json")
SPLITTER = Path("ar.split.pt")
SEEDS = (310901, 310902)
STEPS = 160
OUTPUT = Path("contrast-ar")
ALLOWED = frozenset(("ADJ", "NOUN", "VERB"))
CLASSIFIER = ("pos.upos_clf.weight", "pos.upos_clf.bias")
CUTS = {"contrast": ((0.15, 0), (0.25, 0), (0.4, 0), (0.6, 0), (0.25, 1), (0.4, 1), (0.6, 1)),
        "lexicon": tuple((floor, votes) for floor in (0.5, 0.7, 0.85) for votes in (1, 2, 3))}


def sources():
    groups = defaultdict(list)
    roots = defaultdict(set)
    for part, family, forms, tags in frames.rows():
        check(part in ("train", "dev") and len(forms) == len(tags), "invalid authored sentence")
        for word, tag in zip(forms, tags, strict=True):
            if tag:
                check(tag in ALLOWED, "unsupported authored label")
                if part == "train":
                    roots[chainbank.bare(word)].add(tag)
        groups[part].append(Sentence(forms, tags, None, None, family))
    signatures = {tuple(map(normalize, row.forms)) for row in groups["dev"]}
    check(not any(tuple(map(normalize, row.forms)) in signatures for row in groups["train"]),
          "authored training and development share a sentence")
    return groups, {word for word, labels in roots.items() if len(labels) >= 2}


@torch.no_grad()
def cache(model, rows, vocab, expand, device):
    features, targets = [], []
    captured = []
    with model.upos_clf.register_forward_pre_hook(lambda module, args: captured.append(args[0])):
        for x, y in packed(((row.forms, row.tags) for row in rows), vocab, expand, device):
            model(*x)
            valid = y >= len(SPECIAL)
            features.append(captured.pop()[valid])
            targets.append(y[valid] - len(SPECIAL))
    return torch.cat(features), torch.cat(targets)


def replay_sample(reserved):
    skip = {tuple(map(normalize, row.forms)) for row in reserved}
    selected = defaultdict(list)
    for index, line in enumerate(splitters.TRAINING.open(encoding="utf-8")):
        part, work, forms, _, _, tags, *_ = json.loads(line)
        if part == "train" and tuple(map(normalize, forms)) not in skip:
            register = "modern" if work == "iahlt-ar" else "literary"
            selected[register].append((hashlib.sha256(f"ar-contrast-replay:{index}".encode()).digest(), line))
    result = []
    for register, records in selected.items():
        for _, line in sorted(records)[:900]:
            _, work, forms, _, _, tags, *_ = json.loads(line)
            result.append(Sentence(forms, tags, None, None, work))
    return result


def train_head(frozen, replay, authored, seed, use_authored, vocab):
    rng = torch.Generator(device=replay[0].device).manual_seed(seed)
    weight = frozen.weight.detach()
    bias = frozen.bias.detach()
    shift_w = torch.zeros_like(weight, requires_grad=True)
    shift_b = torch.zeros_like(bias, requires_grad=True)
    editable = torch.tensor([label in ALLOWED for label in vocab["upos"]], device=weight.device)
    optimizer = torch.optim.AdamW((shift_w, shift_b), lr=0.001, weight_decay=0)
    xr, yr = replay
    xs, ys = authored
    with torch.no_grad():
        teacher = F.softmax(frozen(xr)[:, len(SPECIAL):] / 2, dim=-1)

    def logits(x):
        return F.linear(x, weight + shift_w * editable[:, None], bias + shift_b * editable)[:, len(SPECIAL):]

    for _ in range(STEPS):
        ri = torch.randint(len(xr), (192,), device=xr.device, generator=rng)
        si = torch.randint(len(xs), (96,), device=xs.device, generator=rng)
        output = logits(xr[ri])
        retained = 4 * F.kl_div(F.log_softmax(output / 2, dim=-1), teacher[ri], reduction="batchmean")
        loss = F.cross_entropy(output, yr[ri]) + 3 * retained
        if use_authored:
            loss += 0.45 * F.cross_entropy(logits(xs[si]), ys[si])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return (weight + shift_w.detach() * editable[:, None],
            bias + shift_b.detach() * editable)


def head_file(target, head):
    source = gguf.GGUFReader(splitters.MODELS["released"])
    writer = gguf.GGUFWriter(target, "crisp_nlp_v3")
    for name, field in source.fields.items():
        if not name.startswith("GGUF.") and name != "general.architecture":
            writer.add_key_value(name, field.contents(), *field.types)
    changed = {key: value.cpu().numpy() for key, value in zip(CLASSIFIER, head, strict=True)}
    for tensor in source.tensors:
        if tensor.name in changed:
            writer.add_tensor(tensor.name, changed[tensor.name])
        else:
            writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def source_tensors():
    return {t.name: t for t in gguf.GGUFReader(splitters.MODELS["released"]).tensors}


def quantize(source, target, recipe, frozen):
    overrides = {name: tensor.tensor_type.name.lower() for name, tensor in frozen.items() if len(tensor.shape) == 2}
    overrides[CLASSIFIER[0]] = recipe
    subprocess.run(["build/crispembed-quantize", source, target, "q8_0",
                    *(v for name, mode in overrides.items() for v in ("--tensor-type", f"{name}={mode}"))],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    found = {t.name: t for t in gguf.GGUFReader(target).tensors}
    check(found.keys() == frozen.keys(), "tensor names changed")
    for name, tensor in found.items():
        original = frozen[name]
        check(np.array_equal(original.shape, tensor.shape), f"shape changed for {name}")
        if name not in CLASSIFIER:
            check(original.tensor_type == tensor.tensor_type and np.array_equal(
                original.data.view(np.uint8), tensor.data.view(np.uint8)), f"frozen tensor changed for {name}")
    check(found[CLASSIFIER[0]].tensor_type.name.lower() == recipe, "classifier precision override failed")


def precision(rows, source, versions, columns):
    texts = [" ".join(row.forms) for row in rows]
    payload = "\n".join(texts) + "\n"
    raw = subprocess.check_output([splitters.BINARY, source, "ar", "--logits"], input=payload, encoding="utf-8")
    values = [np.fromstring(line, sep=" ", dtype=np.float32).reshape(-1, len(columns) + 4)
              for line in raw.splitlines()]
    check(len(values) == len(rows) and all(len(row.forms) == len(logits)
                                          for row, logits in zip(rows, values, strict=True)), "invalid precision inputs")
    reference = OUTPUT / "precision-reference.gguf"
    writer = gguf.GGUFWriter(reference, "crisp_nlp_v3")
    for i, logits in enumerate(values):
        writer.add_tensor(f"{i}.upos", logits)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    try:
        original = np.concatenate(values)[:, 4:]
        report = {}
        for name, path in versions.items():
            scores, _, _ = splitters.infer(path, texts, len(columns) + 4, False)
            raw_diff = subprocess.check_output(["build/crispembed-diff-arabic", path, reference, "ar", "--upos"],
                                               input=payload, encoding="utf-8").splitlines()
            check(len(raw_diff) == len(rows), "missing native logit diff")
            differences = np.asarray([list(map(float, line.split()[2:4])) for line in raw_diff])
            report[name] = dict(tokens=len(scores), changed=int(np.count_nonzero(scores.argmax(1) != original.argmax(1))),
                                max_abs=float(differences[:, 1].max()), min_cos=float(differences[:, 0].min()),
                                sha256=digest(path), bytes=path.stat().st_size)
        return report
    finally:
        reference.unlink()


def train(groups, guard, columns, device):
    vocab, model = model_from_gguf(gguf.GGUFReader(splitters.MODELS["released"]))
    model.to(device).eval()
    expand = load_split(SPLITTER)
    replay_rows = replay_sample(guard)
    replay = cache(model, replay_rows, vocab, expand, device)
    authored = cache(model, groups["train"], vocab, expand, device)
    dev = cache(model, groups["dev"], vocab, expand, device)
    frozen = source_tensors()
    output = {}
    print("cached targets", len(replay[1]), len(authored[1]), len(dev[1]), flush=True)
    for seed in SEEDS:
        for arm in ("replay", "contrast"):
            head = train_head(model.upos_clf, replay, authored, seed, arm == "contrast", vocab)
            result = F.linear(dev[0], *head)[:, len(SPECIAL):].argmax(1)
            path = OUTPUT / f"{seed}-{arm}-f32.gguf"
            head_file(path, head)
            variants = {recipe: OUTPUT / f"{seed}-{arm}-{recipe}.gguf" for recipe in ("f16", "q8_0")}
            for recipe, target in variants.items():
                quantize(path, target, recipe, frozen)
            stats = precision(groups["dev"][:72], path, variants, columns)
            recipe = min(stats, key=lambda mode: (stats[mode]["changed"], stats[mode]["max_abs"]))
            output[f"{seed}-{arm}"] = dict(path=str(variants[recipe]), device=device, precision=stats,
                                          recipe=recipe, authored_correct=int((result == dev[1]).sum()),
                                          authored_tokens=len(result), sha256=digest(variants[recipe]))
            print(seed, arm, output[f"{seed}-{arm}"], flush=True)
    return output


def infer(path, prior, cols, raw):
    texts = [row.text if raw else " ".join(row.forms) for row in prior.native.rows]
    scores, spans, tags = splitters.infer(path, texts, len(cols) + 4, raw)
    check(spans == prior.native.split.positions, "native boundaries changed")
    predicted = cols[scores.argmax(1)]
    check(not raw or np.array_equal(predicted, tags), "inference and logits differ")
    return scores, predicted


def panels(load, rows, cols, models, targets, lexicon, *, raw=False):
    prior = load(rows, {}, raw)["context"]
    scores, original = infer(splitters.MODELS["released"], prior, cols, raw)
    check(np.array_equal(original, prior.first), "archived release changed")
    paths = [Path(models[f"{seed}-contrast"]["path"]) for seed in SEEDS]
    heads = [infer(path, prior, cols, raw) for path in paths]
    (first_scores, target), (other_scores, second) = heads
    predicted = target != prior.base
    if raw:
        surface = []
        for row, spans in zip(prior.native.rows, prior.native.split.positions, strict=True):
            encoded = row.text.encode()
            surface.extend(chainbank.bare(encoded[a:b].decode()) for a, b in spans)
    else:
        surface = [chainbank.bare(form) for row in prior.native.rows for form in row.forms]
    choose = predicted & (target == second) & np.isin(prior.base, list(ALLOWED)) & np.isin(target, list(ALLOWED))
    choose &= np.asarray([word in targets for word in surface])
    margins = np.minimum(splitters.margin(first_scores), splitters.margin(other_scores))
    candidates = (prior.native.split.tags["ordinary"], prior.native.split.tags["affix"],
                  *[prior.native.residual.native[name] for name in ("strict", "cautious", "contextual")])
    supported = np.count_nonzero([alt == target for alt in candidates], axis=0)
    contrast = replace(prior, target=target, family=np.where(choose, "contrast", ""), reliability=margins, votes=supported)
    lex_tags = np.asarray([next(iter(tags)) if len(tags := lexicon.get(word, ())) == 1 else "" for word in surface])
    indexes = {tag: i for i, tag in enumerate(cols)}
    ranked = np.argsort(-scores, axis=1, kind="stable")[:, 1:3]
    selected = np.asarray([indexes.get(tag, 0) for tag in lex_tags])
    breaks = scores.max(axis=1) - scores[np.arange(len(scores)), selected]
    near = np.any(ranked == selected[:, None], axis=1)
    reliable = (prior.base == "X") & np.isin(lex_tags, list(ALLOWED)) & near
    votes = np.count_nonzero([alt == lex_tags for alt in candidates], axis=0)
    known = replace(prior, target=lex_tags, family=np.where(reliable, "lexicon", ""),
                    reliability=np.exp(-breaks), votes=votes)
    return {"contrast": contrast, "lexicon": known}


def proposals(panel, family, floor, votes):
    protected = ("PROPN", "PUNCT", "SYM") if family == "lexicon" else dual.PROTECTED
    return ((panel.family == family) & (panel.reliability >= floor) & (panel.votes >= votes)
            & (panel.base == panel.first) & (panel.target != panel.base) & ~np.isin(panel.base, protected))


def calibrate(load, columns, groups, targets, lexicon, pins, device):
    literary, screen = dual.lit_panels()
    literary["modern-replay"] = dual.modern_panel()
    model_receipts = train(groups, literary["modern-replay"], columns, device)
    rows = {name: sorted(lines, key=lambda line: hashlib.sha256(" ".join(line.forms).encode()).digest())[:900]
            for name, lines in literary.items()}
    curves = {family: {} for family in CUTS}
    for name, lines in rows.items():
        views = panels(load, lines, columns, model_receipts, targets, lexicon)
        for family, options in CUTS.items():
            panel = views[family]
            truth = panel.native.split.gold
            trial = []
            for floor, votes in options:
                chosen = proposals(panel, family, floor, votes) & np.isin(truth, POS)
                fixed = int(np.count_nonzero(chosen & (panel.target == truth)))
                broken = int(np.count_nonzero(chosen & (panel.base == truth)))
                trial.append(dict(floor=floor, votes=votes, fixed=fixed, broken=broken, gain=fixed-broken))
            curves[family][name] = trial
        print("calibrated", name, flush=True)
    gates = {}
    for family, trials in curves.items():
        eligible = [trial for trial in zip(*trials.values(), strict=True)
                    if min(row["gain"] for row in trial) >= 0 and sum(row["gain"] for row in trial) > 0]
        best = max(eligible, key=lambda trial: (sum(x["gain"] for x in trial), -sum(x["broken"] for x in trial),
                                               trial[0]["floor"], trial[0]["votes"]), default=None)
        gates[family] = {key: best[0][key] for key in ("floor", "votes")} if best else None
    fit = dict(inputs=pins, models=model_receipts, gates=gates, curves=curves, literary_overlap=screen,
               authored_rows={part: len(rows) for part, rows in groups.items()}, edited_roots=sorted(targets),
               lexical_keys=len(lexicon), updates=STEPS, seeds=SEEDS)
    SEALED.write_text(json.dumps(fit, ensure_ascii=False, indent=2) + "\n")
    print("sealed", digest(SEALED), gates, flush=True)


def surface(panel, excluded=(), *, normalizer=str):
    offsets = panel.native.split.positions
    references = splitters.split(panel.native.split.gold, offsets)
    baseline = splitters.split(panel.base, offsets)
    candidate = splitters.split(panel.target, offsets)
    keep = [i for i in range(len(references)) if i not in excluded]
    return compare([[t if t in POS or t == "CONJ" else None for t in references[i]] for i in keep],
                   [[normalizer(t) for t in baseline[i]] for i in keep],
                   [[normalizer(t) for t in candidate[i]] for i in keep])


def raw_f1(panel):
    report = {}
    for name, guesses in (("earlier", panel.base), ("candidate", panel.target)):
        counts = Counter()
        for row, spans, tags in zip(panel.native.rows, panel.native.split.positions,
                                   splitters.split(guesses, panel.native.split.positions), strict=True):
            refs = {(a, b, t) for (a, b), t in zip(row.spans, row.tags, strict=True) if t is not None}
            masked = [span for span, tag in zip(row.spans, row.tags, strict=True) if tag is None]
            output = {(a, b, t) for (a, b), t in zip(spans, tags, strict=True)
                      if not any(start <= a < b <= end for start, end in masked)}
            counts.update(correct=len(output & refs), gold=len(refs), predicted=len(output))
        report[name] = dict(counts, f1=2 * counts["correct"] / (counts["gold"] + counts["predicted"]))
    return report


def evaluate(load, columns, groups, targets, lexicon, previous, pins, seal, archive):
    check(digest(SEALED) == seal, "contrastive fit changed after sealing")
    fit = read(SEALED)
    check(fit["inputs"] == pins, "contrastive fit inputs changed")
    for record in fit["models"].values():
        check(digest(Path(record["path"])) == record["sha256"], "learned head changed after sealing")
    gates = fit["gates"]

    def capture(rows, raw=False):
        choices = panels(load, rows, columns, fit["models"], targets, lexicon, raw=raw)
        core = choices["contrast"]
        tags = core.base.copy()
        for kind, gate in gates.items():
            if gate is not None:
                panel = choices[kind]
                use = proposals(panel, kind, **gate)
                tags[use] = panel.target[use]
        return replace(core, target=tags)

    report = dict(seal=seal, treebanks={}, al_ansari={})
    manifest = read(MANIFEST) | read(SOURCES)
    for name in EXPECTED:
        pin = {"splits": {"test": manifest[name]["splits"]["test"]}}
        rows, _ = inputs(pin, Path("data"))
        for row in rows:
            row.tags = [t if t in POS else None for t in row.tags]
        panel = capture(rows)
        full = surface(panel)
        excluded, coverage = splitters.screen(rows, {"train", "dev"})
        blind = surface(panel, excluded)
        new_overlap = overlaps((row.forms for row in rows),
                               (json.dumps(["train", None, row.forms]) for pool in groups.values() for row in pool))
        clean = surface(panel, excluded | new_overlap["sentence"] | new_overlap["phrase"])
        raw = raw_f1(capture(rows, raw=True))
        old = previous["treebanks"][name]
        for actual, ref in ((full, old["all"]), (blind, old["screened"])):
            check((actual["baseline_correct"], actual["tokens"]) == (ref["candidate_correct"], ref["tokens"]),
                  "lexical control changed")
        check(raw["earlier"] == old["raw"]["candidate"], "earlier raw control changed")
        report["treebanks"][name] = dict(pins=pin, overlap=coverage, all=full, screened=blind, raw=raw,
                                         authored_overlap={key: len(found) for key, found in new_overlap.items()},
                                         jointly_screened=clean)
        print(name, full["baseline_correct"], full["candidate_correct"], raw["candidate"]["f1"], flush=True)
    check(digest(archive) == SHA, "wrong independent passage archive")
    rows, _ = source_rows(archive)
    excluded, counts = splitters.screen(rows, {"train", "dev"})
    report["al_ansari"].update(source=SOURCE, sha256=SHA, overlap=counts)
    for genre in ("classical", "modern"):
        sample = [row for i, row in enumerate(rows)
                  if i not in excluded and (row.work.startswith("CB-") == (genre == "classical"))]
        report["al_ansari"][genre] = surface(capture(sample, raw=True), normalizer=conjunction)
    rows, provenance = modern_pos()
    excluded, overlap = splitters.screen(rows, {"train", "dev"})
    report["reviewed_iahlt"] = dict(coverage=provenance, overlap=overlap,
                                   screened=surface(capture(rows), excluded))
    report["both_treebanks_improved"] = all(
        panel[key]["delta_points"] > 0 for panel in report["treebanks"].values()
        for key in ("all", "screened", "jointly_screened"))
    SCORES.write_text(json.dumps(report, indent=2) + "\n")
    print("simultaneous supplied-token gain", report["both_treebanks_improved"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--evaluate-seal")
    parser.add_argument("--audit-archive", type=Path)
    args = parser.parse_args()
    if bool(args.evaluate_seal) != bool(args.audit_archive):
        parser.error("verification needs the sealed fit and pinned evaluation archive")
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    OUTPUT.mkdir(exist_ok=True)
    check(digest(SPLITTER) == read(V3.parent / "distilled/distillation.json")["ar"]["splitter"],
          "wrong training splitter")
    load, previous, pins = context.initialize()
    columns = splitters.vocabulary()
    groups, targets = sources()
    lexicon = chainbank.load()
    pins.update(splitter=digest(SPLITTER), frames=digest(Path(frames.__file__)), chainbank=chainbank.SHA256,
                chainbank_reader=digest(Path(chainbank.__file__)), scorer=digest(Path(__file__)))
    if args.evaluate_seal:
        evaluate(load, columns, groups, targets, lexicon, previous, pins, args.evaluate_seal, args.audit_archive)
    else:
        calibrate(load, columns, groups, targets, lexicon, pins, args.device)


if __name__ == "__main__":
    main()
