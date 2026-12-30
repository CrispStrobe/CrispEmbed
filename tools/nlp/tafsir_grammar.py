"""Test explicit Tafsir Center grammar supervision against matched stem training."""

import argparse
from collections import Counter, defaultdict
import copy
import json
from pathlib import Path
import random
import re
import subprocess
import unicodedata

import gguf
import numpy as np
import torch
from torch.nn import functional as F

from arabic_morph_pos import EXPECTED
from augment_ar import plain
from compact_gguf import model_from_gguf
from eval_spans import evaluate as evaluate_spans, metrics, total
from pos_parity import compact_reference, compare as compare_logits
from report_refinement import V3, check, digest, read
from sequence_pos import ROOT
from tafsir_encoder_fit import ARMS, modern_dev, observed, packed
from tafsir_pos_audit import ALIGNED_SHA, HEAD, NOMINAL, VERBAL, coarse_gold, paired_by_surah
from tafsir_pos_check import evaluate
from train_pos import SPECIAL
from train_split import load
from transfer_pos import SOURCES, inputs, keys, normalize
from prepare_ud import MANIFEST, POS
from paired_pos import compare


PARENT = Path("baseline/ar-tafsir-encoder.gguf")
GENERAL = Path("baseline/ar.gguf")
SOURCE = Path("ar.soft.jsonl")
SPLITTER = Path("ar.split.pt")
SYNTAX = Path("ar_v2_md-f32.gguf")
SEALED = Path("ar.tafsir-grammar-fit.json")
OUT = Path("tafsir-grammar")
SEEDS = (301230, 301231)
STEPS = 384
COARSE = ("nominal", "finite-verb")
GROUPS = {
    "nominal": NOMINAL,
    "finite-verb": VERBAL,
    "preposition": {"ADP"},
    "coordinator": {"CCONJ"},
    "explicit-particle": {"PART"},
    "pronominal": {"PRON", "DET"},
}
PARTICLE = {
    "preposition": r"حرف جر مبني(?: |$)",
    "coordinator": r"حرف عطف مبني(?: |$)",
    "explicit-particle": r"حرف (?:نفي|نهي|استفهام|تحقيق|تنبيه)(?: |$)",
}
PRONOMINAL = r"(?:ضمير (?:منفصل|فصل)|اسم (?:موصول|إشارة)) مبني(?: |$)"
ANCHOR = re.compile(r"\{([^{}]+)\}:")
CITATION = re.compile(r"^﴿([^﴿﴾]+)﴾\s*")
PRECISION = (
    "pos.trans.weight", "pos.chars.weight", "pos.l0_0.weight", "pos.l0_1.weight",
    "pos.gate0.weight", "pos.highway0.weight", "pos.l1_0.weight", "pos.l1_1.weight",
    "pos.gate1.weight", "pos.highway1.weight", "pos.upos_hid.weight", "pos.upos_clf.weight",
    "arc.weight",
)


def unmarked(text):
    return "".join(c for c in unicodedata.normalize("NFC", text)
                   if not unicodedata.category(c).startswith("M"))


def key(text):
    return normalize(text).replace("ٱ", "ا")


def grammar_label(word):
    legacy = coarse_gold(word["morphology"])
    if legacy:
        return legacy
    morph = unmarked(word["morphology"])
    labels = list(HEAD.finditer(morph))
    focus = ANCHOR.match(morph)
    if len(labels) != 1 or not focus:
        return None
    spelling = key(word["form"])
    # The morphology anchor can name a stem inside a written token. New labels
    # require the whole written spelling, without removing clitics.
    if not spelling or key(focus[1]) != spelling:
        return None
    syntax = unmarked(word["syntax"]).strip()
    cited = CITATION.match(syntax)
    if cited:
        if key(cited[1]) != spelling:
            return None
        syntax = syntax[cited.end():]
    # The first clause describes this expression. Later clauses often refer
    # to attached prefixes, suffixes or other words in the verse.
    head = re.split(r"[،.؛]", syntax, maxsplit=1)[0].strip()
    if re.search(r"(?:^|\s)(?:أو|ويجوز|وقيل)(?:\s|$)", head):
        return None
    kind = labels[0][1].strip()
    if kind == "اسم مبني" and re.match(PRONOMINAL, head):
        return "pronominal"
    if kind == "حرف مبني":
        for tag, pattern in PARTICLE.items():
            if re.match(pattern, head):
                return tag
    return None


def load_verses(aligned, *, test=False):
    panels = {name: [] for name in (("test",) if test else ("fit", "dev"))}
    reserved = set()
    with aligned.open(encoding="utf-8") as lines:
        for line in lines:
            entry = json.loads(line)
            surah = int(entry["ref"].split(".")[0])
            part = {0: "test", 1: "dev"}.get(surah % 5, "fit")
            forms = [w["form"] for w in entry["words"]]
            if part != "fit":
                reserved.update(keys(forms))
            if part in panels:
                gold = [grammar_label(w) for w in entry["words"]]
                panels[part].append((surah, forms, gold))
    if test:
        return panels["test"]
    fit, removed = [], 0
    fingerprints = set(reserved)
    for surah, forms, tags in panels["fit"]:
        shared = set(keys(forms))
        if not shared.isdisjoint(fingerprints):
            removed += 1
        elif any(t in COARSE for t in tags):
            fit.append((surah, forms, tags))
            fingerprints.update(shared)
    return fit, panels["dev"], reserved, removed


def pins(aligned):
    manifest = read(ROOT / "examples/wasm-nlp/variants.json")
    official = read(ROOT / "examples/wasm-nlp/models.json")["ar"]
    distillation = read(V3.parent / "distilled/distillation.json")["ar"]
    parent = gguf.GGUFReader(PARENT)
    expected = {
        str(PARENT): manifest["ar-tafsir-encoder"]["sha256"],
        str(GENERAL): official["sha256"],
        str(SOURCE): distillation["input"],
        str(SPLITTER): distillation["splitter"],
        str(SYNTAX): parent.fields["base.sha256"].contents(),
        str(aligned): ALIGNED_SHA,
    }
    for file, pin in expected.items():
        check(digest(Path(file)) == pin, f"wrong source file {file}")
    return expected


def views(rows, vocab, expand, device):
    return {
        label: packed([([conversion(w) for w in forms], tags) for _, forms, tags in rows],
                      vocab, expand, device)
        for label, conversion in (("pointed", lambda word: word), ("without-vowels", plain))
    }


def count_labels(rows):
    return dict(Counter(tag for _, _, tags in rows for tag in tags if tag))


@torch.no_grad()
def development(model, panels, classes):
    report = {}
    for mode, batches in panels.items():
        counts = defaultdict(Counter)
        for x, y in batches:
            logits, target = observed(model, x, y)
            guess = logits.argmax(1)
            if mode == "modern":
                counts["upos"].update(correct=int((guess == target).sum()), tokens=target.numel())
                continue
            correct = classes[target, guess]
            for i, label in enumerate(GROUPS):
                member = target == i
                counts[label].update(tokens=int(member.sum()), correct=int((member & correct).sum()))
        report[mode] = {k: dict(v) for k, v in counts.items()}
    return report


def loss_for(loss, mask):
    return (loss * mask).sum() / mask.sum().clamp_min(1)


def fit_one(arm, frozen, vocab, replay, knowledge, stems, schedule, dev, classes, metadata):
    student = copy.deepcopy(frozen)
    for module in student.modules():
        if isinstance(module, torch.nn.LSTM):
            module.train()
    head, encoder = [], []
    for name, p in student.named_parameters():
        enabled = name.startswith(ARMS["encoder"])
        p.requires_grad_(enabled)
        if enabled:
            (head if name.startswith("upos_clf.") else encoder).append(p)
    opt = torch.optim.AdamW([{"params": head, "lr": 0.0007},
                             {"params": encoder, "lr": 0.00015}])
    history = [{"step": 0, "development": development(student, dev, classes)}]
    for step, (i, j) in enumerate(schedule, 1):
        opt.zero_grad(set_to_none=True)
        logits, targets = observed(student, *replay[i])
        logits_grammar, gold_grammar = observed(student, *stems[j])
        allowed = logits_grammar.masked_fill(~classes[gold_grammar], -torch.inf)
        per_word = logits_grammar.logsumexp(1) - allowed.logsumexp(1)
        legacy = gold_grammar < len(COARSE)
        anchor = 4 * F.kl_div(F.log_softmax(logits / 2, dim=-1),
                              knowledge[i], reduction="batchmean")
        loss = F.cross_entropy(logits, targets) + anchor + 0.5 * loss_for(per_word, legacy)
        if arm == "grammar":
            loss += 0.35 * loss_for(per_word, ~legacy)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head + encoder, 3.0, error_if_nonfinite=True)
        opt.step()
        if step % 128 == 0:
            progress = development(student, dev, classes)
            history.append(dict(step=step, development=progress))
            print(metadata["seed"], arm, step, {
                mode: sum(c["correct"] for c in values.values()) for mode, values in progress.items()
            }, flush=True)
    folder = OUT / str(metadata["seed"]) / arm
    folder.mkdir(parents=True)
    path = folder / "final.pt"
    torch.save(dict(lang="ar", vocab=vocab, source=ALIGNED_SHA, parent=digest(PARENT), model={
        k: t.detach().cpu() for k, t in student.state_dict().items()
    }), path)
    result = dict(metadata, arm=arm, checkpoint=digest(path), history=history)
    (folder / "training.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def same_payload(a, b):
    return (a.tensor_type == b.tensor_type and np.array_equal(a.shape, b.shape)
            and np.array_equal(a.data.view(np.uint8), b.data.view(np.uint8)))


def precision_panel(held_dev):
    words = [forms for _, forms, _ in random.Random(301230).sample(held_dev, 48)]
    return {"pointed": words, "without-vowels": [[plain(w) for w in forms] for forms in words]}


def precision_logits(checkpoint, models, panels):
    results = {}
    for mode, words in panels.items():
        reference, _ = compact_reference(checkpoint, words, SPLITTER)
        payload = "".join(" ".join(row) + "\n" for row in words)
        results[mode] = {
            name: compare_logits(Path("build/eval-crisp-ar"), model, "ar", payload, reference)
            for name, model in models.items()
        }
    return results


def emit_mixed(folder, precision_views, *, extra_precision=()):
    full, mixed, details = (folder / name for name in ("ar-f32.gguf", "ar-mixed.gguf", "parity.json"))
    checkpoint = folder / "final.pt"
    subprocess.run(
        ["python", "tools/nlp/export_v3.py", "ar", SYNTAX, full,
         "--compact", checkpoint, "--split", SPLITTER],
        check=True,
    )
    retained = (*PRECISION, *extra_precision)
    subprocess.run(
        ["build/crispembed-quantize", full, mixed, "q8_0",
         *(item for name in retained for item in ("--tensor-type", f"{name}=f16"))],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
    )
    parent = {tensor.name: tensor for tensor in gguf.GGUFReader(PARENT).tensors}
    result = {tensor.name: tensor for tensor in gguf.GGUFReader(mixed).tensors}
    check(parent.keys() == result.keys(), "tensor names changed")
    frozen = [name for name in result if not name.startswith("pos.") or name == "pos.word.weight"]
    for name in frozen:
        check(same_payload(parent[name], result[name]), f"changed frozen tensor {name}")
    check(all(result[name].tensor_type == gguf.GGMLQuantizationType.F16 for name in retained),
          "precision override lost")
    subprocess.run(
        ["python", "tools/nlp/pos_parity.py", "build/eval-crisp-ar", "ar", details,
         full, mixed, "--compact", checkpoint, "--split", SPLITTER,
         "--diff", "build/crispembed-diff-arabic"],
        check=True,
    )
    info = read(details)
    return dict(model=digest(mixed), bytes=mixed.stat().st_size, precision=info["models"][str(mixed)],
                full_precision=info["models"][str(full)], frozen_tensors=frozen,
                development_precision=precision_logits(checkpoint, {"f32": full, "mixed": mixed}, precision_views))


def fit(aligned, resume=False):
    expected = pins(aligned)
    device = "cuda"
    vocab, frozen = model_from_gguf(gguf.GGUFReader(PARENT))
    frozen.to(device).eval()
    expand = load(SPLITTER)
    tags = vocab["upos"][len(SPECIAL):]
    classes = torch.tensor([[tag in options for tag in tags] for options in GROUPS.values()],
                           dtype=torch.bool, device=device)
    weak = dict(vocab, upos=[*SPECIAL, *GROUPS])
    verses, held_dev, reserved, removed = load_verses(aligned)
    inventory = {name: count_labels(rows) for name, rows in (("fit", verses), ("development", held_dev))}
    check(all(counts.get(name, 0) >= 70 for counts in inventory.values() for name in GROUPS),
          f"insufficient explicit grammar labels: {inventory}")
    print("projected source counts", inventory, flush=True)
    precision_views = precision_panel(held_dev)
    stems = [batch for group in views(verses, weak, expand, device).values() for batch in group]
    dev = views(held_dev, weak, expand, device)
    dev["modern"] = packed(modern_dev(SOURCE, reserved), vocab, expand, device)
    lines = []
    with SOURCE.open(encoding="utf-8") as stream:
        for line in stream:
            part, _, words, *_ = json.loads(line)
            if part == "train" and reserved.isdisjoint(keys(words)):
                lines.append(line)
    report = {}
    for seed in SEEDS:
        rng = random.Random(seed)
        chosen = [json.loads(line) for line in rng.sample(lines, 8000)]
        replay = packed(((r[2], r[5]) for r in chosen), vocab, expand, device)
        with torch.no_grad():
            knowledge = [F.softmax(observed(frozen, x, y)[0] / 2, dim=-1) for x, y in replay]
        schedule = [(rng.randrange(len(replay)), rng.randrange(len(stems))) for _ in range(STEPS)]
        for arm in ("control", "grammar"):
            torch.manual_seed(seed)
            metadata = dict(seed=seed, steps=STEPS, replay_batches=len(replay), quran_batches=len(stems),
                            torch=str(torch.__version__))
            folder = OUT / str(seed) / arm
            if resume and (folder / "training.json").exists():
                trained = read(folder / "training.json")
                check(all(trained[k] == v for k, v in metadata.items()) and trained["arm"] == arm
                      and digest(folder / "final.pt") == trained["checkpoint"], "invalid saved fit")
            else:
                trained = fit_one(arm, frozen, vocab, replay, knowledge, stems, schedule, dev, classes, metadata)
            report[f"{seed}-{arm}"] = dict(trained, export=emit_mixed(folder, precision_views))
    receipt = dict(inputs=expected, inventory=inventory, fit_verses=len(verses),
                   development_verses=len(held_dev), fit_overlap_removed=removed, arms=report)
    SEALED.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print("sealed", digest(SEALED), flush=True)


def category_results(rows, labels, guesses, references=None, *, scopes=None):
    if scopes is None:
        scopes = {"legacy": COARSE, "extended": tuple(GROUPS),
                  **{name: (name,) for name in GROUPS}}
    if references is None:
        references = {f"{seed}-grammar": {"vs_control": f"{seed}-control"} for seed in SEEDS}
    result = {}
    for scope, categories in scopes.items():
        gold = [["correct" if label in categories else None for label in line] for line in labels]
        projection = {
            name: [["correct" if label in categories and tag in GROUPS[label] else "incorrect"
                    for label, tag in zip(targets, predicted, strict=True)]
                   for targets, predicted in zip(labels, predictions, strict=True)]
            for name, predictions in guesses.items()
        }
        paired = {
            name: paired_by_surah(rows, gold, projection["published"], pred, set(range(len(rows))))
            for name, pred in projection.items()
        }
        for candidate, baselines in references.items():
            for label, baseline in baselines.items():
                paired[candidate][label] = paired_by_surah(
                    rows, gold, projection[baseline], projection[candidate], set(range(len(rows)))
                )
        result[scope] = paired
    return result


def q8_audit(folder, panels):
    full, q8 = folder / "ar-f32.gguf", folder / "ar-q8.gguf"
    checkpoint = folder / "final.pt"
    full_reader = gguf.GGUFReader(full)
    check(full_reader.fields["pos.sha256"].contents() == digest(checkpoint), "wrong F32 reference")
    subprocess.run(["build/crispembed-quantize", full, q8, "q8_0"], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    details = folder / "parity-q8.json"
    subprocess.run(
        ["python", "tools/nlp/pos_parity.py", "build/eval-crisp-ar", "ar", details, q8,
         "--compact", checkpoint, "--split", SPLITTER, "--diff", "build/crispembed-diff-arabic"],
        check=True,
    )
    return dict(model=digest(q8), bytes=q8.stat().st_size, precision=read(details)["models"][str(q8)],
                development_precision=precision_logits(checkpoint, {"q8": q8}, panels))


def scores(aligned, expected):
    check(digest(SEALED) == expected, "grammar fit changed before evaluation")
    receipt = read(SEALED)
    check(receipt["inputs"] == pins(aligned), "wrong evaluation input")
    paths = {"general": GENERAL, "published": PARENT}
    quantization = {}
    _, held_dev, _, _ = load_verses(aligned)
    panels = precision_panel(held_dev)
    for arm, result in receipt["arms"].items():
        folder = OUT / str(result["seed"]) / result["arm"]
        path = folder / "ar-mixed.gguf"
        check(digest(path) == result["export"]["model"]
              and digest(folder / "final.pt") == result["checkpoint"], "sealed weights changed")
        paths[arm] = path
        if result["arm"] == "grammar":
            quantization[arm] = q8_audit(folder, panels)
    held = load_verses(aligned, test=True)
    labels = [tags for _, _, tags in held]
    report = dict(seal=expected, inventory=count_labels(held), verses=len(held),
                  quran={}, modern={}, raw={}, quantization=quantization)
    for mode, transform in (("pointed", lambda w: w), ("without-vowels", plain)):
        rows = [(surah, [transform(w) for w in forms]) for surah, forms, _ in held]
        result = category_results(rows, labels, evaluate(paths, rows, labels))
        report["quran"][mode] = result
        print(mode, [(name, r["candidate_correct"]) for name, r in result["extended"].items()], flush=True)
    check(report["quran"]["pointed"]["legacy"]["published"]["candidate_correct"] == 7515,
          "published contextual Tafsir checkpoint did not reproduce")
    manifest = read(MANIFEST) | read(SOURCES)
    report["modern_inputs"] = {key: manifest[key]["splits"]["test"] for key in ("padt", "ar_pud")}
    for name in ("padt", "ar_pud"):
        spec = {"splits": {"test": report["modern_inputs"][name]}}
        sentences, coverage = inputs(spec, Path("data"))
        gold = [[tag if tag in POS else None for tag in s.tags] for s in sentences]
        guesses = evaluate(paths, [(0, s.forms) for s in sentences], gold)
        native = compare(gold, guesses["general"], guesses["general"], draws=1)
        check((native["candidate_correct"], native["tokens"]) == EXPECTED[name],
              "released Arabic benchmark did not reproduce")
        report["modern"][name] = {
            k: dict(compare(gold, guesses["published"], pred),
                    vs_general=compare(gold, guesses["general"], pred))
            for k, pred in guesses.items()
        }
        report["raw"][name] = {
            arm: metrics(total(evaluate_spans(Path("build/eval-crisp-ar"), model, "ar", sentences).values()),
                         total(coverage.values()))["span_pos"]
            for arm, model in paths.items()
        }
        print(name, [(k, r["candidate_correct"]) for k, r in report["modern"][name].items()],
              flush=True)
    Path("ar.tafsir-grammar-scores.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aligned", type=Path)
    parser.add_argument("--evaluate-seal")
    parser.add_argument("--resume", action="store_true", help="reuse completed, verified training endpoints")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.evaluate_seal:
        scores(args.aligned, args.evaluate_seal)
    else:
        fit(args.aligned, args.resume)


if __name__ == "__main__":
    main()
