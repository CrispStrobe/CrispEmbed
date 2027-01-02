"""Replay sealed compatible-training exports with fixed released written POS."""

import argparse
import json
from pathlib import Path

import arabic_compatible_training as training
import arabic_literal_selection as literal
import arabic_paired_pos as paired
import arabic_span_budget as span_budget
from eval_spans import dataset
from prepare_ud import MANIFEST, read_pinned
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES

PRIOR = V3.parent / "arabic-span-budget"


def restore(input_dir, fit, paths):
    outputs = {}
    check(fit["pins"]["trainer"] == digest(Path(training.__file__)), "training source differs from the sealed fit")
    check(fit["pins"]["models"] == {name: digest(path) for name, path in paths.items()}, "parent GGUFs changed")
    for run, record in fit["runs"].items():
        selected = record["epochs"][str(record["chosen"])]
        checkpoint = input_dir / "checkpoints" / selected["checkpoint"]
        check(digest(checkpoint) == selected["export"]["splitter"], f"{run}: checkpoint changed")
        export = training.ROOT / selected["gguf"]
        receipt = literal.replace_split(paths["released"], checkpoint, export)
        check(receipt == selected["export"], f"{run}: reconstructed GGUF differs from sealed export")
        outputs[run] = export
    return outputs


def bank(paths, exports, entry, name, rule, prior, original):
    text = read_pinned(Path("data"), entry["splits"]["test"])[".conllu"]
    rows, _ = dataset(text)
    groups = literal.ud_groups(text, rows)
    omitted, _ = literal.native.screen(rows, {"train", "dev"})
    ids, aligned, refs = zip(*[(i, row, group) for i, (row, group) in enumerate(zip(rows, groups, strict=True))
                                if row.spans is not None], strict=True)
    texts = [row.text for row in aligned]
    paired_output, _ = paired.paired(paths, texts, True)
    released = [first for first, _ in paired_output]
    reference = span_budget.routed(paired_output, texts, rule)
    scopes = dict(raw=(), raw_screened={i for i, ref_index in enumerate(ids) if ref_index in omitted})
    baseline = {scope: literal.raw_ud(aligned, refs, reference, skip) for scope, skip in scopes.items()}
    for scope in scopes:
        check(baseline[scope] == prior["panels"][scope]["routed"]["measured"], f"{name}: prior routed drift")
    result = {}
    for run, path in exports.items():
        alternate = training.decoder(path, texts, True, compatible=True)
        for ref, row in zip(released, alternate, strict=True):
            check(ref.keys() == row.keys(), "trained splitter changed tokenization")
        combined = span_budget.routed(list(zip(released, alternate, strict=True)), texts, rule)
        for ref, row in zip(released, combined, strict=True):
            check([(s, t.tag) for s, t in ref.items()] == [(s, t.tag) for s, t in row.items()],
                  "composition changed released written tags")
        result[run] = {}
        for scope, skip in scopes.items():
            direct = literal.raw_ud(aligned, refs, alternate, skip)
            check(direct == original["arms"][run][scope], f"{name}/{run}: trained scores changed")
            score = literal.raw_ud(aligned, refs, combined, skip)
            check(score["surface"] == baseline[scope]["surface"], "composition changed written span scores")
            result[run][scope] = score
        print(name, run, result[run]["raw"]["piece"]["joint_f1"], flush=True)
    return dict(baseline=baseline, arms=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("seal")
    args = parser.parse_args()
    training.ROOT.mkdir(exist_ok=True)
    fit = read(args.input / "fit.json")
    original = read(args.input / "scores.json")
    check(digest(args.input / "fit.json") == original["seal"] == args.seal, "fit seal changed")
    paths = paired.models()
    exports = restore(args.input, fit, paths)
    manifest, prior = read(MANIFEST) | read(SOURCES), read(PRIOR / "scores.json")
    rule = read(PRIOR / "fit.json")["selected"]
    check(rule == dict(direction="any", agree=False, affixes=False), "archived composition rule changed")
    treebanks = {name: bank(paths, exports, manifest[name], name, rule, prior["treebanks"][name], original["treebanks"][name])
                 for name in ("padt", "ar_pud")}
    improvements = {name: all(panel["arms"][name][scope]["piece"]["joint_f1"] > panel["baseline"][scope]["piece"]["joint_f1"]
                              for panel in treebanks.values() for scope in ("raw", "raw_screened"))
                    for name in exports}
    pins = dict(training_seal=args.seal, training_scores=digest(args.input / "scores.json"),
                scorer=digest(Path(__file__)), native=digest(literal.native.BINARY),
                baseline_scores=digest(PRIOR / "scores.json"), baseline_fit=digest(PRIOR / "fit.json"))
    report = dict(pins=pins, rule=rule, improves_clitic_f1_on_both_treebanks=improvements, treebanks=treebanks)
    (training.ROOT / "composition.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
