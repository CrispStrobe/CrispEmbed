"""Fit the Arabic PROPN row on matched native proper-name contexts."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import arabic_massive_names as massive
import arabic_native_pos_adapt as deploy
from eval_spans import dataset
from prepare_ud import MANIFEST, read_pinned
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES, keys

HOME = Path("ar-native-name-head")
FIT = HOME / "fit.json"
SCORES = HOME / "scores.json"
OVERLAP = HOME / "added-contexts.json"
PREVIOUS = V3.parent / "arabic-massive-names/fit.json"
ARMS = ("iahlt_name_head", "massive_name_head")
STEPS = (40, 100, 180, 240)
SCALES = (.25, .5, 1.)
SEED = 270201
LITERAL = deploy.literal
NATIVE = LITERAL.native


def infer(path, rows, columns):
    texts = [" ".join(row.forms) for row in rows]
    values, positions, _ = NATIVE.infer(path, texts, len(columns) + 4, False)
    check(list(map(len, positions)) == [len(row.forms) for row in rows], "supplied-word teacher alignment changed")
    return torch.as_tensor(values, dtype=torch.float32)


def overlap_panels(panels):
    return [row for examples, _ in panels.values() for row, _ in examples]


def fingerprints(words):
    return {hashlib.sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest() for key in keys(words)}


def selected_names(paths, columns, panels):
    i_train, _, counts, _, m_rows, supported, source, pins, _ = massive.context()
    archived = read(PREVIOUS)
    check(all(pins[key] == archived["pins"][key] for key in ("model", "replay", "files", "source"))
          and hashlib.sha256("\n".join(sorted(supported)).encode()).hexdigest() == archived["supported_forms_sha256"],
          "MASSIVE replay assets changed")
    control = massive.names.trimmed(i_train, massive.names.FIT_TOKENS)
    exclude, overlap = massive.names.screened(control, overlap_panels(panels))
    control = [row for i, row in enumerate(control) if i not in exclude]
    positive_ids = []
    for rows in (control, m_rows):
        item, eligible, _, proxy = massive.anchors(rows, counts)
        check(len(item.forms) == len(proxy), "unaligned proxy names")
        positive_ids.append(np.flatnonzero(eligible & np.equal(proxy, True)))
    iahlt_ids, m_ids = positive_ids
    check(len(m_ids) == archived["fit"]["added_per_arm"] and len(iahlt_ids) >= len(m_ids),
          "the matched proper-name budget changed")
    chosen = np.random.default_rng(SEED).choice(iahlt_ids, size=len(m_ids), replace=False)
    features, summary, signatures = {}, {}, set()
    for arm, rows, indices in zip(ARMS, (control, m_rows), (chosen, m_ids), strict=True):
        # Keep only sentences used by at least one sampled positive and remap
        # their offsets before taking the distilled encoder's written vectors.
        keep = set(map(int, indices))
        sentences, positions = [], []
        offset = used = 0
        for row in rows:
            selected = [index for index in range(len(row.forms)) if offset + index in keep]
            if selected:
                sentences.append(row)
                signatures.update(fingerprints(row.forms))
                positions.extend(used + index for index in selected)
                used += len(row.forms)
            offset += len(row.forms)
        native = deploy.activations(paths[deploy.REP], sentences, columns)
        features[arm] = native.written[positions]
        summary[arm] = dict(labels=len(positions), sentences=len(sentences), supplied_words=len(native.written))
    massive.names.save(OVERLAP, sorted(signatures))
    return features, dict(arms=summary, massive=source, iahlt_development_overlap=overlap,
                          fingerprints=len(signatures), overlap_sha256=digest(OVERLAP))


def name_accuracy(gold, labels, index):
    valid = gold == index
    return dict(correct=int((valid & (labels.argmax(1) == index)).sum()), reference=int(valid.sum()))


def log_odds(logits, proper):
    others = torch.cat((logits[:, :proper], logits[:, proper+1:]), dim=1)
    return logits[:, proper] - others.logsumexp(1)


def apply_head(head, delta, bias, row, scale):
    weights, intercept = (value.clone() for value in head)
    weights[row] += delta.detach() * scale
    intercept[row] += bias.detach() * scale
    return weights, intercept


def train(panel, gold, teacher, positives, dev, head, proper):
    weight, bias = head[0][4:], head[1][4:]
    base = log_odds(F.linear(panel.written, weight, bias), proper)
    clitic_base = log_odds(F.linear(panel.clitics, weight, bias), proper)
    extra_base = log_odds(F.linear(positives, weight, bias), proper)
    written_keep = log_odds(teacher, proper).sigmoid()
    clitic_keep = log_odds(panel.clitic_logits, proper).sigmoid()
    valid = torch.where(gold >= 0)[0]
    hard = torch.where((gold >= 0) & (gold != proper) & (base > -5.0))[0]
    check(len(hard) >= 128, "no competitive non-name replay labels")
    shift = torch.zeros_like(weight[proper], requires_grad=True)
    intercept = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.AdamW((shift, intercept), lr=.00025, weight_decay=0)
    rng = torch.Generator().manual_seed(SEED)
    records, winner, rank = {}, None, None
    for step in range(1, STEPS[-1] + 1):
        ids = torch.cat((valid[torch.randint(len(valid), (256,), generator=rng)],
                         hard[torch.randint(len(hard), (128,), generator=rng)]))
        clitic_ids = torch.randint(len(panel.clitics), (128,), generator=rng)
        source_ids = torch.randint(len(positives), (128,), generator=rng)
        written = base[ids] + panel.written[ids] @ shift + intercept
        clitic = clitic_base[clitic_ids] + panel.clitics[clitic_ids] @ shift + intercept
        extra = extra_base[source_ids] + positives[source_ids] @ shift + intercept
        supervised = F.binary_cross_entropy_with_logits(written, (gold[ids] == proper).float())
        retention = F.binary_cross_entropy_with_logits(written, written_keep[ids])
        pieces = F.binary_cross_entropy_with_logits(clitic, clitic_keep[clitic_ids])
        added = F.softplus(-extra).mean()
        optimizer.zero_grad(set_to_none=True)
        (supervised + 2.0 * retention + 2.0 * pieces + .25 * added + .01 * shift.square().sum()).backward()
        optimizer.step()
        if step not in STEPS:
            continue
        records[str(step)] = {}
        for scale in SCALES:
            updated = apply_head(head, shift, intercept, proper + 4, scale)
            with torch.no_grad():
                w, b = updated[0][4:], updated[1][4:]
                metrics = {}
                for name, (y, anchor) in dev.items():
                    written = F.linear(anchor.written, w, b)
                    pieces = F.linear(anchor.clitics, w, b)
                    metrics[name] = dict(deploy.metrics(y, written, pieces, anchor),
                                         proper_names=name_accuracy(y, written, proper))
            scores = deploy.quality(metrics)
            records[str(step)][str(scale)] = dict(folds=metrics, qualifies=scores[0])
            strength = (*scores, -scale)
            if rank is None or strength > rank:
                rank, winner = strength, (step, scale, updated)
    return winner, records, len(hard)


def model_pins(paths):
    return dict(replay=digest(NATIVE.TRAINING), native=digest(NATIVE.BINARY), scorer=digest(Path(__file__)),
                native_pos_adapt=digest(Path(deploy.__file__)), previous_name_fit=digest(PREVIOUS),
                massive_scorer=digest(Path(massive.__file__)),
                massive=digest(Path("massive-train.parquet")), iahlt={part: digest(Path(part + ".ner"))
                                                                    for part in ("train", "val")},
                splitter=digest(deploy.SPLITTER), models={name: digest(path) for name, path in paths.items()})


def fit(paths, columns):
    source = paths[deploy.REP]
    release = paths[LITERAL.RELEASED]
    panels = LITERAL.partitions()
    rows, counts = deploy.sample(panels)
    folds = {name: [row for row, _ in examples] for name, (examples, _) in panels.items()}
    reference = [row for values in folds.values() for row in values[:20]]
    parity = {name: deploy.parity(path, reference, columns) for name, path in paths.items()}
    head = deploy.load_head(source)
    f32 = deploy.FOLDER / "name-control-f32.gguf"
    deploy.write_head(source, f32, head)
    control = deploy.activations(f32, reference, columns)
    analytic = F.linear(control.written, head[0][4:], head[1][4:])
    err = float((analytic - control.written_logits).abs().max())
    check(err < .001 and torch.equal(analytic.argmax(1), control.written_logits.argmax(1)), "F32 head mismatch")
    proper = int(np.flatnonzero(columns == "PROPN")[0])
    positive, proxy = selected_names(paths, columns, panels)
    print("matched proxy contexts", proxy["arms"], "native parity", parity, flush=True)
    panel = deploy.activations(source, rows, columns)
    teacher = infer(release, rows, columns)
    gold = deploy.label_ids(rows, columns)
    dev = {}
    for name, examples in folds.items():
        anchors = deploy.activations(source, examples, columns)
        anchors = replace(anchors, written_logits=infer(release, examples, columns))
        dev[name] = (deploy.label_ids(examples, columns), anchors)
    result = dict(pins=model_pins(paths), class_index=proper, parity=parity, analytic_f32_max_abs=err,
                  f32_control=digest(f32), replay=counts, proxy=proxy, arms={})
    for arm in ARMS:
        (step, scale, fitted), records, hard = train(panel, gold, teacher, positive[arm], dev, head, proper)
        for actual, original in zip(fitted, head, strict=True):
            keep = torch.arange(len(original)) != proper + 4
            check(torch.equal(actual[keep], original[keep]), "fit changed a non-PROPN row")
        result["arms"][arm] = dict(step=step, scale=scale, checkpoints=records, hard_negatives=hard,
                                   **deploy.finish_arm(arm, reference, fitted, folds, columns, dev, source))
    massive.names.save(FIT, result)
    print("sealed", digest(FIT), flush=True)


def score_treebank(paths, source, additional):
    text = read_pinned(Path("data"), source["splits"]["test"])[".conllu"]
    rows, _ = dataset(text)
    components = LITERAL.ud_groups(text, rows)
    omitted, coverage = NATIVE.screen(rows, {"train", "dev"})
    overlap = {i for i, row in enumerate(rows) if fingerprints(row.forms) & additional}
    supplied = LITERAL.traces(paths, [" ".join(row.forms) for row in rows], False)
    aligned = [(i, row, groups) for i, (row, groups) in enumerate(zip(rows, components, strict=True))
               if row.spans is not None]
    ids, raw_rows, raw_groups = zip(*aligned, strict=True)
    raw = LITERAL.traces(paths, [row.text for row in raw_rows], True)
    panels = (("all", "raw", set()), ("screened", "raw_screened", omitted),
              ("screened_added", "raw_screened_added", omitted | overlap))
    result = dict(overlap=coverage, extra_source_overlap=len(overlap), arms={})
    for arm, traces in supplied.items():
        guesses = [[item.tag for item in trace.values()] for trace in traces]
        values = {}
        for written, clitics, skip in panels:
            values[written] = LITERAL.summarize(rows, guesses, skip)
            raw_skip = {i for i, key in enumerate(ids) if key in skip}
            values[clitics] = LITERAL.raw_ud(raw_rows, raw_groups, raw[arm], raw_skip)
        result["arms"][arm] = values
    return result


def evaluate(paths, seal):
    check(digest(FIT) == seal, "changed name head fit seal")
    fitted = read(FIT)
    check(fitted["pins"] == model_pins(paths), "changed name head inputs")
    control = deploy.FOLDER / "name-control-f32.gguf"
    check(digest(control) == fitted["f32_control"], "changed untrained F32 control")
    paths["untrained_f32"] = control
    for name, arm in fitted["arms"].items():
        recipe = arm["chosen"]
        path = deploy.FOLDER / f"{name}-{recipe}.gguf"
        check(digest(path) == arm["versions"][recipe]["sha256"], "changed exported name head")
        paths[name] = path
    report = dict(seal=seal, treebanks={})
    manifest = read(MANIFEST) | read(SOURCES)
    previous = read(deploy.PREVIOUS / "scores.json")["treebanks"]
    check(digest(OVERLAP) == fitted["proxy"]["overlap_sha256"], "changed added-source overlap pins")
    signatures = set(read(OVERLAP))
    for name in ("padt", "ar_pud"):
        tree = score_treebank(paths, manifest[name], signatures)
        for arm, prior_name in ((LITERAL.RELEASED, "released"), (deploy.REP, "distilled")):
            prior = previous[name]["arms"][prior_name]
            comparator = {scope: tree["arms"][arm][scope] for scope in prior}
            check(json.dumps(comparator, sort_keys=True) == json.dumps(prior, sort_keys=True),
                  f"{name}: frozen {arm} scores changed")
        tree["archived_pos"] = previous[name]["archived_pos"]
        report["treebanks"][name] = tree
        print(name, [(arm, row["all"]["correct"], row["raw"]["piece"]["joint_f1"])
                     for arm, row in tree["arms"].items()], flush=True)
    report["gain_over_published_written_and_clitic"] = {
        arm: all(
            tree["arms"][arm][scope]["correct"] > tree["arms"][LITERAL.RELEASED][scope]["correct"]
            and tree["arms"][arm][clitic]["piece"]["joint_f1"] > tree["arms"][LITERAL.RELEASED][clitic]["piece"]["joint_f1"]
            for tree in report["treebanks"].values() for scope, clitic in
            (("all", "raw"), ("screened", "raw_screened"), ("screened_added", "raw_screened_added"))
        ) for arm in ARMS}
    groups, _ = LITERAL.wiki.load(Path("WikiNews.pos.ref"))
    report["wikinews"] = deploy.outside(groups, paths, LITERAL.wiki.evaluate, "wikinews")
    words, _ = LITERAL.noor.load(Path("NoorGhateh_wordsxml.xml"))
    groups = [words[i:i + LITERAL.noor.CHUNK] for i in range(0, len(words), LITERAL.noor.CHUNK)]
    report["noorghateh"] = deploy.outside(groups, paths, lambda g, _, t, e: LITERAL.noor.score(g, t, e), "noorghateh")
    massive.names.save(SCORES, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-seal")
    args = parser.parse_args()
    torch.set_num_threads(1)
    HOME.mkdir(exist_ok=True)
    paths, columns = deploy.models()
    if args.evaluate_seal:
        evaluate(paths, args.evaluate_seal)
    else:
        fit(paths, columns)


if __name__ == "__main__":
    main()
