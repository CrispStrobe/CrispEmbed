"""Audit whether incompatible top splitter rules hide valid literal alternatives."""

from collections import Counter
import json
from pathlib import Path

import gguf
import numpy as np
import torch

from arabic_literal_selection import expanded, partitions
from arabic_split_choice import BINARY, MODELS, validate
from cheikho_clitic_projection import trace_rows
from report_refinement import V3, check, digest, read
from train_split import Classifier, apply, features

CHECKPOINT = Path("ar.split.pt")
OUTPUT = Path("ar.literal-validity.json")


def analyze(examples, model, rules, margin):
    texts = [" ".join(row.forms) for row, _ in examples]
    references = trace_rows(BINARY, MODELS["released"], texts, raw=False)
    counts = Counter()
    for (row, gold), trace in zip(examples, references, strict=True):
        ids = torch.tensor([features(row.forms, i) for i in range(len(row.forms))])
        logits = model(ids).numpy()
        ranks = np.argsort(-logits, axis=1, kind="stable")
        for form, truth, native, scores, ranked in zip(row.forms, gold, trace.values(), logits, ranks, strict=True):
            best, runner_up = ranked[:2]
            if len(form) > 64 or len(form.encode()) > 256:
                continue
            released = expanded(form, native)
            counts["surfaces"] += 1
            if best == 0:
                counts["identity_winner"] += 1
                continue
            if scores[best] - scores[runner_up] < margin:
                counts["low_margin_winner"] += 1
                continue
            parts, _ = apply(form, rules[best])
            if parts != [form]:
                continue
            check(released == (form,), "native applied a rule incompatible with the written token")
            counts["incompatible_winner"] += 1
            candidates = [(0, (form,))]
            for label in ranked:
                if label == 0 or label == best:
                    continue
                candidate, _ = apply(form, rules[label])
                if len(candidate) > 1 and "".join(candidate) == form:
                    candidates.append((label, tuple(candidate)))
                    if len(candidates) == 3:
                        break
            if len(candidates) == 1:
                continue
            first, second = sorted(candidates, key=lambda value: (-scores[value[0]], value[0]))[:2]
            if first[0] == 0 or scores[first[0]] - scores[second[0]] < margin:
                continue
            counts["valid_literal_alternative"] += 1
            if truth is not None:
                counts["labelled_alternative"] += 1
                counts["recovered_literal"] += first[1] == truth
                counts["lost_identity"] += released == truth
    return dict(counts)


@torch.inference_mode()
def main():
    validate()
    pin = read(V3.parent / "distilled/distillation.json")["ar"]["splitter"]
    check(digest(CHECKPOINT) == pin, "wrong released splitter checkpoint")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    rules = checkpoint["rules"]
    model = Classifier(len(rules)).eval()
    model.load_state_dict(checkpoint["model"])
    source = gguf.GGUFReader(MODELS["released"])
    tensors = {tensor.name: tensor for tensor in source.tensors}
    controls = {"split.table": model.lookup.weight, "split.head": model.output.weight,
                "split.bias": model.output.bias}
    for name, param in controls.items():
        check(np.array_equal(param.detach().numpy().reshape(-1), tensors[name].data.reshape(-1)),
              f"released splitter tensor differs for {name}")
    margin = source.fields["split.margin"].contents()
    check(abs(checkpoint["margin"] - margin) < 1e-6, "released splitter margin differs")
    report = dict(splitter=pin, checkpoint_margin=margin, model=digest(MODELS["released"]), panels={})
    for name, (examples, overlap) in partitions().items():
        report["panels"][name] = dict(overlap=overlap, counts=analyze(examples, model, rules, margin))
        print(name, report["panels"][name], flush=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
