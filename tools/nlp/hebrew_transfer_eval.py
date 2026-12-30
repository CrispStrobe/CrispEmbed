"""Score frozen historical Hebrew panels with native GGUF emissions."""

import json
from pathlib import Path
import subprocess

import gguf
import numpy as np

from eval_v3 import predict
from hebrew_clitic_eval import BINARY
from hebrew_clitic_prior import prepare
from hebrew_sequence_fit import decode
from paired_pos import compare
from report_refinement import V3, check, digest, read

DOCS = V3.parent / "hebrew-clitics"


def structured(model, transitions, payload, targets):
    vocabulary = gguf.GGUFReader(model).get_field("pos.upos").contents()[4:]
    raw = subprocess.check_output([BINARY, model, "he", "--logits"], input=payload)
    lines = raw.decode("utf-8").splitlines()
    out, local = [], []
    for line, gold in zip(lines, targets, strict=True):
        scores = np.fromstring(line, sep=" ").reshape(len(gold), len(vocabulary) + 4)
        scores = scores[:, 4:]
        check(np.isfinite(scores).all(), "non-finite native CRF emission")
        out.append([vocabulary[i] for i in decode(scores, transitions)])
        local.append([vocabulary[i] for i in scores.argmax(axis=1)])
    return out, local


def main():
    source = read(Path("he.transfer-source.json"))
    panels = {
        k: prepare(Path(f"he.transfer-{k}.jsonl"), p)
        for k, p in source["panels"].items()
    }
    old = read(DOCS / "historical-validation.json")["source"]["partitions"]["test"]
    panels["rashi-maharil"] = [
        [r[0], r[1], r[3]] for r in prepare(Path("he.historical-test.jsonl"), old)
    ]
    dev = read(Path("he.specialist-source.json"))["partitions"]["dev"]
    panels["development"] = [
        [r[0], r[1], r[4]] for r in prepare(Path("he.specialist-dev.jsonl"), dev)
    ]
    models = {
        "biblical-clitics": Path("released.gguf"),
        "general-hebrew": Path("modern.gguf"),
        "general-adapted-split": Path("modern-adapted-split.gguf"),
        "sequence-local": Path("sequence-local/he-q8.gguf"),
        "sequence-crf-local": Path("sequence-crf/he-q8.gguf"),
    }
    card = read(V3.parents[3] / "examples/wasm-nlp/models.json")["he"]
    split = read(DOCS / "historical-specialist.json")["ablation"]["witnesses"][
        "modern-adapted-split"
    ]
    for k, sha in (
        ("biblical-clitics", read(DOCS / "pack.json")["sha256"]),
        ("general-hebrew", card["sha256"]),
        ("general-adapted-split", split["sha256"]),
    ):
        check(digest(models[k]) == sha, f"unexpected {k} model")
    transitions_path = Path("sequence-crf/transitions.json")
    fit = read(Path("sequence-crf/training.json"))
    check(digest(transitions_path) == fit["transition_sha256"], "wrong CRF transitions")
    transitions = read(transitions_path)
    report = dict(
        source=source,
        models={k: digest(v) for k, v in models.items()},
        transition_sha256=digest(transitions_path),
        panels={},
    )
    for panel, rows in panels.items():
        targets = [row[2] for row in rows]
        payload = "".join(" ".join(row[1]) + "\n" for row in rows).encode("utf-8")
        outputs = {
            k: predict(BINARY, model, "he", payload, targets)[0]
            for k, model in models.items()
        }
        outputs["sequence-crf"], local = structured(
            models["sequence-crf-local"], transitions, payload, targets
        )
        check(
            local == outputs["sequence-crf-local"],
            "native scores differ from local decoded tags",
        )
        table = {
            k: compare(targets, outputs["general-hebrew"], pred)
            for k, pred in outputs.items()
        }
        report["panels"][panel] = table
        print(
            panel,
            [(k, v["candidate_correct"], v["tokens"]) for k, v in table.items()],
            flush=True,
        )
    Path("he.transfer-native.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
