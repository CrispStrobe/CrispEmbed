"""Check point-in-time Arabic Tafsir classifier exports against their matched control."""

import argparse
import json
from pathlib import Path
import subprocess

import gguf
import numpy as np
import torch

from augment_ar import plain
from compact_gguf import model_from_gguf
from eval_v3 import predict
from paired_pos import compare
from prepare_ud import MANIFEST, POS
from report_refinement import check, digest, read
from tafsir_pos_audit import ALIGNED_SHA, coarse_gold, coarse_prediction, paired_by_surah
from train_pos import SPECIAL
from transfer_pos import SOURCES, inputs


def candidates(root, baseline, mixed=None):
    original = gguf.GGUFReader(baseline)
    vocab, model = model_from_gguf(original)
    metadata = {}
    paths = {}
    for arm in ("matched", "tafsir"):
        folder = root / arm
        quantized = folder / "ar-q8.gguf"
        path = mixed if arm == "tafsir" and mixed else quantized
        receipt = read(folder / "fit.json")
        check(digest(baseline) == receipt["parent"] and digest(quantized) == receipt["model"]
              and digest(folder / "delta.pt") == receipt["weights"], "unexpected Arabic export")
        candidate = gguf.GGUFReader(path)
        changed = []
        retained = []
        for before, after in zip(original.tensors, candidate.tensors, strict=True):
            check(before.name == after.name and before.shape.tolist() == after.shape.tolist(),
                  "tensor layout changed")
            if before.tensor_type != after.tensor_type:
                check(path != quantized and before.name.startswith("pos.")
                      and before.name not in {"pos.word.weight", "pos.char.weight"}
                      and before.tensor_type == gguf.GGMLQuantizationType.Q8_0
                      and after.tensor_type == gguf.GGMLQuantizationType.F16,
                      "unexpected retained precision")
                retained.append(before.name)
                continue
            if not np.array_equal(before.data, after.data):
                changed.append(before.name)
                check(np.array_equal(before.data[:len(SPECIAL)], after.data[:len(SPECIAL)]),
                      "special classifier rows changed")
        allowed = {"pos.upos_clf.bias"}
        if path == quantized:
            allowed.add("pos.upos_clf.weight")
        check(set(changed) == allowed, "unexpected tensor changes")
        weights = torch.load(folder / "delta.pt", map_location="cpu", weights_only=True)
        reference = {name: tensor.clone() for name, tensor in model.state_dict().items()}
        for name in ("weight", "bias"):
            reference[f"upos_clf.{name}"][len(SPECIAL):] += weights[name]
        ref_path = folder / "reference.pt"
        torch.save(dict(vocab=vocab, model=reference), ref_path)
        details = folder / "parity.json"
        subprocess.run(["python", "tools/nlp/pos_parity.py", "build/eval-crisp-ar", "ar",
                        details, path, "--compact", ref_path, "--split", "ar.split.pt",
                        "--diff", "build/crispembed-diff-arabic"], check=True)
        parity = read(details)
        metadata[arm] = dict(receipt, changed=changed, parity=parity["models"][str(path)])
        if retained:
            metadata[arm].update(model=digest(path), q8_model=receipt["model"], retained_f16=retained)
        paths[arm] = path
    return paths, metadata


def evaluate(paths, rows, gold):
    payload = "".join(" ".join(forms) + "\n" for _, forms in rows).encode()
    return {
        name: predict(Path("build/eval-crisp-ar"), model, "ar", payload, gold)[0]
        for name, model in paths.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("aligned", "directory", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--mixed", type=Path)
    args = parser.parse_args()
    check(digest(args.aligned) == ALIGNED_SHA, "use the pinned Tafsir Center alignment")
    baseline = Path("baseline/ar.gguf")
    paths, fits = candidates(args.directory, baseline, args.mixed)
    paths["released"] = baseline
    report = {"fits": fits, "held_out": {}, "treebanks": {}}
    rows, gold = [], []
    with args.aligned.open(encoding="utf-8") as lines:
        for line in lines:
            item = json.loads(line)
            surah = int(item["ref"].split(".")[0])
            if surah % 5 == 0:
                rows.append((surah, [w["form"] for w in item["words"]]))
                gold.append([coarse_gold(w["morphology"]) for w in item["words"]])
    for name in ("pointed", "without-vowels"):
        forms = rows if name == "pointed" else [(s, [plain(w) for w in ws]) for s, ws in rows]
        result = {
            k: [[coarse_prediction(p) for p in row] for row in predictions]
            for k, predictions in evaluate(paths, forms, gold).items()
        }
        report["held_out"][name] = {
            control: paired_by_surah(rows, gold, tags, result["tafsir"], set(range(len(rows))))
            for control, tags in result.items() if control != "tafsir"
        }
        print("held-out Tafsir", name, report["held_out"][name]["matched"]["delta_points"], flush=True)
    manifest = {**read(MANIFEST), **read(SOURCES)}
    for name in ("padt", "ar_pud"):
        spec = manifest[name]
        sentences, _ = inputs({"splits": {"test": spec["splits"]["test"]}}, Path("data"))
        rows = [(0, s.forms) for s in sentences]
        gold = [[t if t in POS else None for t in s.tags] for s in sentences]
        result = evaluate(paths, rows, gold)
        report["treebanks"][name] = {
            control: compare(gold, tags, result["tafsir"])
            for control, tags in result.items() if control != "tafsir"
        }
        print(name, report["treebanks"][name]["released"]["delta_points"], flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
