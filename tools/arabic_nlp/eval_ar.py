"""Measure native decoded predictions against held-out surface-token annotations."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

from train import POS, REL, NER


@dataclass
class Scores:
    sentences: int = 0
    tokens: int = 0
    pos_n: int = 0
    pos_hits: int = 0
    uas_n: int = 0
    uas_hits: int = 0
    las_n: int = 0
    las_hits: int = 0
    ner_n: int = 0
    gold_entities: int = 0
    predicted_entities: int = 0
    correct_entities: int = 0

    def update(self, labels, line):
        self.sentences += 1
        self.tokens += len(labels)
        for i, (gold, predicted) in enumerate(zip(labels, line.split(), strict=True)):
            pos, rel, ner, head = gold
            p, r, e, h = predicted.split("/")
            if pos != -100:
                self.pos_n += 1
                self.pos_hits += p == POS[pos]
            if head != -100 or rel != -100:
                # The native root points to itself. Unannotated rows have
                # neither a head nor a relation and never count as roots.
                correct = int(h) == (i if head == -100 else head)
                self.uas_n += 1
                self.uas_hits += correct
                if rel != -100:
                    self.las_n += 1
                    self.las_hits += correct and r == REL[rel]
            if ner != -100:
                self.ner_n += 1
                self.gold_entities += ner != 0
                self.predicted_entities += e != "O"
                self.correct_entities += ner != 0 and e == NER[ner]

    def report(self):
        def ratio(a, b):
            return a / b if b else None

        return {
            **vars(self),
            "pos": ratio(self.pos_hits, self.pos_n),
            "uas": ratio(self.uas_hits, self.uas_n),
            "las": ratio(self.las_hits, self.las_n),
            "ner_f1": ratio(
                2 * self.correct_entities, self.gold_entities + self.predicted_entities
            ),
        }


def evaluate(binary, model, payload, rows, language):
    result = subprocess.run(
        [binary, model, language], input=payload, stdout=subprocess.PIPE, check=True
    )
    domains = defaultdict(Scores)
    total = Scores()
    for (domain, labels), line in zip(
        rows, result.stdout.decode("ascii").splitlines(), strict=True
    ):
        domains[domain].update(labels, line)
    for scores in domains.values():
        for key, value in vars(scores).items():
            setattr(total, key, getattr(total, key) + value)
    return {
        "total": total.report(),
        "domains": {k: s.report() for k, s in sorted(domains.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument(
        "--language", choices=["ar", "he", "fa", "grc", "la"], default="ar"
    )
    args = parser.parse_args()
    lines, rows = [], []
    with args.data.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            split, domain, words, labels = json.loads(line)
            if split != "test":
                continue
            sentence = " ".join(words)
            if not words or sentence.split() != words or len(words) != len(labels):
                raise ValueError(f"{args.data}:{i}: invalid token boundaries")
            lines.append(sentence + "\n")
            rows.append((domain, labels))
    if not rows:
        raise ValueError("No test sentences")
    payload = "".join(lines).encode("utf-8")
    report = {}
    for model in args.models:
        if model.name in report:
            raise ValueError(f"Duplicate model basename: {model.name}")
        scores = evaluate(args.binary.resolve(), model, payload, rows, args.language)
        report[model.name] = scores
        print(model.name, scores["total"], flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
