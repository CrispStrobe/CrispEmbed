"""Collect aggregate evidence and verify it against the compact baseline."""

import hashlib
import json
from pathlib import Path

from refine_pos import digest

V3 = Path(__file__).resolve().parents[2] / "docs/validation/nlp/v3"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def summarize(directory, lang, original, *, baseline_key=None):
    test = read(directory / "test.json")
    (key,) = test["models"]
    metrics = test["models"][key]
    spans = read(directory / "spans.json")["models"][key]
    paired = read(directory / "paired.json")
    parity = read(directory / "parity.json")
    panel = parity["models"]
    hashes = dict(
        line.split()[::-1]
        for line in (directory / "sha256.txt").read_text().splitlines()
    )
    check(set(panel) == set(hashes) == set(parity["diff"]), "incomplete parity record")
    for name, result in panel.items():
        path = directory / Path(name).name
        check(digest(path) == hashes[name], f"invalid model hash {name}")
        result.update(sha256=hashes[name], bytes=path.stat().st_size)
    published = original["panel"][
        baseline_key or f"compact/{lang}/{lang}_v3_md-q8_0.gguf"
    ]
    check(paired["sha256"]["baseline"] == published["sha256"], "wrong baseline")
    check(paired["sha256"]["candidate"] == hashes[key], "wrong candidate")
    check(
        paired["tokens"] == original["scored"] == metrics["pos_tokens"],
        "denominator changed",
    )
    check(paired["baseline_correct"] == original["hits"], "baseline not reproduced")
    check(paired["candidate_correct"] == metrics["pos_correct"], "scores differ")
    return dict(
        paired=paired,
        pos=metrics["pos_accuracy"],
        per_tag=metrics["per_tag"],
        span_pos=spans["span_pos"],
        pretokenized=spans["pretokenized"],
        panel=panel,
        q8=key,
    )


def main():
    report = {}
    original = read(V3 / "scorecard.json")
    pins = dict(
        row.split()[::-1] for row in (V3 / "train.sha256").read_text().splitlines()
    )
    for lang in ("ar", "he", "fa", "grc", "la"):
        directory = Path("refined") / lang
        run = read(directory / f"{lang}.refined.json")
        check(run["parent"] == pins[f"{lang}.pos.pt"], "wrong parent")
        if run["splitter"]:
            check(run["splitter"] == pins[f"{lang}.split.pt"], "wrong splitter")
        old_receipt = read(V3 / f"{lang}.expand.jsonl.receipt.json")
        check(
            digest(Path(f"{lang}.raw")) == old_receipt["input_sha256"],
            "raw data changed",
        )
        rows = Path(
            f"{lang}.components.jsonl" if run["splitter"] else f"{lang}.expand.jsonl"
        )
        check(run["input"] == digest(rows), "training data changed")
        if run["splitter"]:
            projected = hashlib.sha256()
            with rows.open(encoding="utf-8") as lines:
                for line in lines:
                    item = json.loads(line)
                    check(
                        len(item) == (7 if item[0] == "train" else 6),
                        "wrong component split",
                    )
                    projected.update(
                        (json.dumps(item[:6], ensure_ascii=False) + "\n").encode()
                    )
            run["projected_sha256"] = projected.hexdigest()
        else:
            run["projected_sha256"] = run["input"]
        run["same_projected_rows"] = (
            run["projected_sha256"] == old_receipt["output_sha256"]
        )
        if run["selected"]:
            run["evaluation"] = summarize(directory, lang, original[lang]["compact"])
        report[lang] = run
    wider = Path("wider")
    report["expanded_greek"] = dict(
        training=read(wider / "grc.pos.json"),
        counts=read(wider / "grc.expand.jsonl.receipt.json")["counts"],
        evaluation=summarize(wider, "grc", original["grc"]["compact"]),
    )
    control = Path("control")
    if (control / "coverage.json").is_file():
        training = read(control / "grc.pos.json")
        expanded = report["expanded_greek"]
        check(training["source"] == report["grc"]["input"], "wrong control sample")
        check(
            training["seed"] == expanded["training"]["seed"]
            and len(training["dev"]) == len(expanded["training"]["dev"]) == 14,
            "Greek training schedules differ",
        )
        evaluation = summarize(control, "grc", original["grc"]["compact"])
        coverage = read(control / "coverage.json")
        for key, result in (
            ("baseline", evaluation),
            ("candidate", expanded["evaluation"]),
        ):
            pair = result["paired"]
            check(
                coverage["sha256"][key] == pair["sha256"]["candidate"]
                and coverage["sha256"]["data"] == pair["sha256"]["data"]
                and coverage["tokens"] == pair["tokens"]
                and coverage[key + "_correct"] == pair["candidate_correct"],
                "Greek comparison mismatch",
            )
        report["control_greek"] = dict(
            training=training, evaluation=evaluation, coverage=coverage
        )
    plain = Path("plain")
    if plain.exists():
        receipt = read(plain / "ar.expand.jsonl.receipt.json")
        check(receipt["source"] == report["ar"]["input"], "wrong Arabic components")
        check(
            receipt["output_sha256"] == digest(plain / "ar.expand.jsonl"),
            "Arabic data changed",
        )
        report["expanded_arabic"] = dict(
            training=read(plain / "ar.pos.json"),
            receipt=receipt,
            evaluation=summarize(plain, "ar", original["ar"]["compact"]),
        )
    Path("refinement.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
