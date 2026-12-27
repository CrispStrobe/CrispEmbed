"""Evaluate unseen Arabic spellings by averaging embeddings of vocalized forms."""

import argparse
from collections import defaultdict
import copy
import json
from pathlib import Path
import shutil

import torch

from context_pos import load_parent
from refine_pos import digest
from refresh_split import choose, score
from report_refinement import check, read
from train_pos import Model

# Keep hamza, madda, names and the spelling of the base letters intact.
STRIP = str.maketrans("", "", "\u0640\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652\u0670")


def aliases(words):
    present = set(words)
    groups = defaultdict(list)
    for i, word in enumerate(words):
        bare = word.translate(STRIP)
        if bare and bare not in present:
            groups[bare].append(i)
    return dict(sorted(groups.items()))


def extend(state):
    state = copy.deepcopy(state)
    words = state["vocab"]["word"]
    table = state["model"]["word.weight"]
    check(len(words) == len(table), "word table size mismatch")
    groups = aliases(words)
    if groups:
        rows = [table[indices].mean(0) for indices in groups.values()]
        state["vocab"]["word"] = [*words, *groups]
        state["model"]["word.weight"] = torch.cat((table, torch.stack(rows)), dim=0)
    return state, len(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path, help="directory written by refresh_split.py")
    args = parser.parse_args()
    torch.set_num_threads(1)
    source, _, base, state, model = load_parent("ar")
    run = read(args.selection / "dev.json")
    split = args.selection / "split.pt"
    check(run["splitter"] == digest(split) and run["parent"] == digest(base)
          and run["input"] == digest(source), "invalid split selection")
    dev = []
    with source.open() as f:
        for line in f:
            part, _, forms, _, _, tags, *_ = json.loads(line)
            if part == "dev":
                dev.append((forms, tags))
    original = score(model, state["vocab"], dev, split)
    check(original["correct"] == run["dev"][run["selected"]], "splitter score changed")
    expanded, count = extend(state)
    trial = Model(expanded["vocab"]).cuda()
    trial.load_state_dict(expanded["model"])
    scores = [original, score(trial, expanded["vocab"], dev, split)]
    selected = choose(scores)
    out = Path("context/ar")
    out.mkdir(parents=True)
    record = dict(language="ar", input=digest(source), parent=digest(base),
                  splitter=digest(split), aliases=count, selected=selected,
                  dev=[x["correct"] for x in scores], total=original["total"])
    shutil.copyfile(split, out / "split.pt")
    if selected:
        torch.save(expanded, out / "best.pt")
        record["weights"] = digest(out / "best.pt")
    (out / "dev.json").write_text(json.dumps(record, indent=2) + "\n")
    print(record, flush=True)


if __name__ == "__main__":
    main()
