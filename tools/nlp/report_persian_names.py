"""Verify the frozen GGUF tensors and score the Persian name experiments."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import gguf
import numpy as np
import torch

from component_boundaries import evaluate
from eval_v3 import predict
from paired_pos import compare as paired
from persian_names import model_from_gguf
from pos_parity import compare, panel
from prepare_ud import MANIFEST, POS, read_pinned
from report_context import baseline
from report_refinement import V3, check, digest, read
from eval_spans import dataset
from train_pos import batches
from train_split import load
from transfer_pos import SOURCES, inputs, overlaps, summarize

BINARY = Path("build/eval-crisp-ar")


def verified_tensors(before, after, row):
    check(len(before.tensors) == len(after.tensors), "tensor count changed")
    for first, last in zip(before.tensors, after.tensors, strict=True):
        check(first.name == last.name and first.tensor_type == last.tensor_type
              and first.shape.tolist() == last.shape.tolist(), "tensor table changed")
        if first.name in ("pos.upos_clf.weight", "pos.upos_clf.bias"):
            check(np.array_equal(first.data[:row], last.data[:row]) and
                  np.array_equal(first.data[row+1:], last.data[row+1:]), "extra classifier row changed")
        else:
            check(np.array_equal(first.data.view(np.uint8), last.data.view(np.uint8)),
                  f"frozen ggml tensor changed: {first.name}")
    for name in before.fields.keys() | after.fields.keys():
        if name != "pos.sha256":
            check(before.get_field(name).contents() == after.get_field(name).contents(),
                  f"metadata changed: {name}")


@torch.no_grad()
def verify(models):
    readers = {name: gguf.GGUFReader(path) for name, path in models.items()}
    expand = load(Path("fa.split.pt"))
    words, _ = panel("fa")
    rows = [expand(row) for row in words]
    payload = "\n".join(" ".join(row) for row in words) + "\n"
    results = {}
    for name, model_file in models.items():
        vocab, model = model_from_gguf(readers[name])
        model.eval()
        if name != "released":
            verified_tensors(readers["released"], readers[name], vocab["upos"].index("PROPN"))
            check(readers[name].get_field("pos.sha256").contents() == digest(Path(name) / "row.pt"),
                  "classifier provenance mismatch")
        expected = []
        for parts, reps in rows:
            x, _ = next(batches([(parts, [None] * len(parts))], vocab, "cpu"))
            expected.append(model(*x)[0, reps].numpy())
        results[name] = compare(BINARY, model_file, "fa", payload, expected)
        print(name, results[name], flush=True)
    return results


@torch.no_grad()
def verify_row_quantization(models):
    reader = gguf.GGUFReader(models["released"])
    vocab, model = model_from_gguf(reader)
    model.eval()
    noun = vocab["upos"].index("PROPN")
    expand = load(Path("fa.split.pt"))
    words, receipt = panel("fa")
    rows = [expand(row) for row in words]
    payload = "\n".join(" ".join(row) for row in words) + "\n"
    results = {}
    for name in ("control", "names"):
        row = torch.load(Path(name) / "row.pt", map_location="cpu", weights_only=True)
        check(row["parent"] == digest(models["released"]) and row["row"] == noun,
              "prequantization row provenance differs")
        model.upos_clf.weight[noun].copy_(row["weight"])
        model.upos_clf.bias[noun].copy_(row["bias"])
        expected = []
        for parts, reps in rows:
            x, _ = next(batches([(parts, [None] * len(parts))], vocab, "cpu"))
            expected.append(model(*x)[0, reps].numpy())
        result = compare(BINARY, models[name], "fa", payload, expected)
        with TemporaryDirectory() as work:
            reference = Path(work) / "reference.gguf"
            writer = gguf.GGUFWriter(str(reference), "crisp_nlp_v3")
            for i, scores in enumerate(expected):
                writer.add_tensor(f"{i}.upos", scores.copy())
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            lines = subprocess.check_output(
                ["build/crispembed-diff-arabic", models[name], reference, "fa", "--upos"],
                input=payload, encoding="utf-8").splitlines()
            check(len(lines) == len(expected), "incomplete Persian tensor comparison")
            result["diff"] = [list(map(float, line.split()[2:])) for line in lines]
        results[name] = result
        print(name, result["exact_tokens"], result["total_tokens"], flush=True)
    Path("persian-precision.json").write_text(json.dumps(
        dict(panel=receipt, statistics=results,
             diff_columns=["cosine", "max_abs", "reference_norm", "native_norm"]),
        indent=2) + "\n")


def names_score(gold, pred):
    observed = [(tag, guess) for labels, guesses in zip(gold, pred, strict=True)
                for tag, guess in zip(labels, guesses, strict=True) if tag is not None]
    correct = sum(tag == guess == "PROPN" for tag, guess in observed)
    hits = sum(tag == "PROPN" for tag, _ in observed)
    predicted = sum(guess == "PROPN" for _, guess in observed)
    return dict(correct=correct, gold=hits, predicted=predicted,
                precision=correct / predicted if predicted else None,
                recall=correct / hits if hits else None,
                f1=2 * correct / (hits + predicted) if hits else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", action="store_true")
    args = parser.parse_args()
    report = read(Path("names-training.json"))
    models = dict(released=Path("baseline/fa.gguf"),
                  **{name: Path(name) / "fa-q8.gguf" for name in report["candidates"]})
    for name, path in models.items():
        check(digest(path) == (report["released"] if name == "released" else
                              report["candidates"][name]["model"]), "GGUF checksum differs")
    torch.set_num_threads(1)
    if args.precision:
        verify_row_quantization(models)
        return
    report["precision"] = verify(models)
    report["tests"] = {}
    primary = read(MANIFEST)["perdt"]
    main, _ = dataset(read_pinned(Path("data"), primary["splits"]["test"])[".conllu"])
    secondary = read(SOURCES)["fa_seraji"]
    for key, spec, rows in (("perdt", primary, main),
                            ("fa_seraji", secondary, inputs(secondary, Path("data"))[0])):
        labels = [[t if t in POS else None for t in s.tags] for s in rows]
        payload = "".join(" ".join(s.forms) + "\n" for s in rows).encode()
        with Path("fa.soft.jsonl").open(encoding="utf-8") as lines:
            marks = overlaps((row.forms for row in rows), lines)
        excluded = marks["sentence"] | marks["phrase"]
        used = [i for i in range(len(rows)) if i not in excluded]
        scores, predictions = {}, {}
        for role, path in models.items():
            guess, _ = predict(BINARY, path, "fa", payload, labels)
            predictions[role] = guess
            scores[role] = dict(all=summarize(rows, guess, set()), screened=summarize(rows, guess, excluded),
                                proper=names_score(labels, guess), raw=evaluate(BINARY, "fa", path, rows))
            print(key, role, scores[role]["all"]["correct"], scores[role]["proper"], flush=True)
        expected = (baseline("fa")["paired"]["candidate_correct"] if key == "perdt" else
                    read(V3.parent / "transfer/transfer.json")[key]["all"]["correct"])
        check(scores["released"]["all"]["correct"] == expected, "Persian release score drift")
        result = dict(source=spec, excluded=len(excluded), scores=scores, paired={})
        for before, after in (("released", "control"), ("released", "names"), ("control", "names")):
            data = (labels, predictions[before], predictions[after])
            result["paired"][before + "_to_" + after] = dict(
                all=paired(*data), screened=paired(*[[seq[i] for i in used] for seq in data]))
        report["tests"][key] = result
    Path("persian-names.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
