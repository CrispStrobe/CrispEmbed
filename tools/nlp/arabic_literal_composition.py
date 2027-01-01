"""Combine a sealed clitic selector with the archived written POS selector."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import arabic_catalog_pos as catalog
import arabic_literal_selection as literal
from eval_spans import dataset
from prepare_ud import MANIFEST, read_pinned
from report_refinement import check, digest, read
from transfer_pos import SOURCES, summarize

OUTPUT = Path("ar.literal-composition.json")


def with_tags(traces, positions, tags):
    result = []
    offset = 0
    for trace, spans in zip(traces, positions, strict=True):
        check(list(trace) == spans, "literal trace and POS selector have different byte spans")
        retagged = {}
        for span in spans:
            item = trace[span]
            tag = tags[offset]
            if item.tag == tag:
                retagged[span] = item
            else:
                pieces = list(item.components)
                representative = item.representative
                pieces[representative] = (pieces[representative][0], tag)
                retagged[span] = replace(item, tag=tag, components=pieces)
            offset += 1
        result.append(retagged)
    check(offset == len(tags), "unconsumed written POS predictions")
    return result


def compare(name, source, paths, gate, capture):
    text = read_pinned(Path("data"), source["splits"]["test"])[".conllu"]
    rows, _ = dataset(text)
    groups = literal.ud_groups(text, rows)
    omitted, coverage = literal.native.screen(rows, {"train", "dev"})
    old = read(catalog.INCUMBENT)["treebanks"][name]
    supplied = capture(rows).panel
    guesses = literal.native.split(supplied.base, supplied.native.split.positions)
    written = dict(all=summarize(rows, guesses, set()), screened=summarize(rows, guesses, omitted))
    for scope, scores in written.items():
        check((scores["correct"], scores["tokens"]) == (old[scope]["candidate_correct"], old[scope]["tokens"]),
              "archived written tags changed")

    keys, raw_rows, raw_groups = zip(*[(i, row, matrix) for i, (row, matrix) in
                                     enumerate(zip(rows, groups, strict=True)) if row.spans is not None],
                                    strict=True)
    view = capture(raw_rows, raw=True).panel
    texts = [row.text for row in raw_rows]
    outputs = literal.variants(paths, gate, texts, raw=True)
    screened = {i for i, key in enumerate(keys) if key in omitted}
    report = dict(written=written, overlap=coverage, arms={})
    for arm in (literal.RELEASED, "selected"):
        traces = with_tags(outputs[arm], view.native.split.positions, view.base)
        report["arms"][arm] = dict(raw=literal.raw_ud(raw_rows, raw_groups, traces),
                                  screened=literal.raw_ud(raw_rows, raw_groups, traces, screened))
        check(report["arms"][arm]["raw"]["surface"]["joint_f1"] == old["raw"]["candidate"]["f1"],
              "archived raw written POS changed")
    for scope in ("raw", "screened"):
        check(report["arms"][literal.RELEASED][scope]["surface"] == report["arms"]["selected"][scope]["surface"],
              "clitic choice changed written POS")
    print(name, [(arm, row["raw"]["piece"]["joint_f1"], row["screened"]["piece"]["joint_f1"])
                 for arm, row in report["arms"].items()], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seal")
    args = parser.parse_args()
    check(digest(literal.FIT) == args.seal, "clitic fit changed")
    fit = read(literal.FIT)
    paths, _ = literal.models()
    check({name: digest(path) for name, path in paths.items()} == fit["pins"]["model_sha256"],
          "clitic model set changed")
    capture, pins = catalog.restore()
    entries = read(MANIFEST) | read(SOURCES)
    report = dict(seal=args.seal, pins=pins, treebanks={
        name: compare(name, entries[name], paths, fit["gate"], capture) for name in ("padt", "ar_pud")
    })
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
