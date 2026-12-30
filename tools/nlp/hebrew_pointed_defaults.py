"""Verify the general Hebrew POS normalization through native inference and spans."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
from unicodedata import combining

import gguf

from eval_spans import dataset, parse_spans
from eval_v3 import predict
from hebrew_clitic_prior import prepare
from paired_pos import compare
from prepare_ud import MANIFEST, read_pinned
from report_refinement import V3, check, digest, read

DOCS = V3.parent / "hebrew-clitics"
MARKS = re.compile(r"[\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7]")
LETTERS = re.compile(r"[\u05d0-\u05ea]")
PARENT = "fd17e87ce1cd50d77aa498cb1f76a1e1fa784cef02513e86c022f2a2a3dc265f"


def unpoint(word):
    return MARKS.sub("", word) if LETTERS.search(word) else word


def run(binary, model, text, mode="--logits"):
    return subprocess.check_output([binary, model, "he", mode], input=text)


def payload(rows, column=1):
    return "".join(" ".join(row[column]) + "\n" for row in rows).encode("utf-8")


def spans(binary, model, rows):
    raw = payload(rows)
    decoded = run(binary, model, raw, "--component-spans").decode().splitlines()
    pieces = 0
    reproduced = 0
    for row, output in zip(rows, decoded, strict=True):
        sentence = " ".join(row[1])
        values = sorted(parse_spans(output, sentence))
        i = 0
        start = 0
        for word in row[1]:
            end = start + len(word.encode())
            consumed = start
            count = 0
            while i < len(values) and values[i][0] < end:
                a, b, _ = values[i]
                check(
                    a == consumed and a < b <= end,
                    "component crossed a surface byte boundary",
                )
                text = sentence.encode()[a:b].decode("utf-8")
                check(
                    text and not combining(text[0]), "component detached a Hebrew mark"
                )
                consumed = b
                i += 1
                count += 1
            check(consumed == end, "component skipped source bytes")
            if count > 1:
                reproduced += 1
            pieces += count
            start = end + 1
        check(i == len(values), "extra native component span")
    return dict(pieces=pieces, split_words=reproduced)


def tracked_cli(binary, model, sentence):
    doc = json.loads(
        subprocess.check_output(
            [binary, "--language", "he", "--model", model, sentence]
        )
    )
    check(doc["text"] == sentence, "CLI returned rewritten text")
    buf = sentence.encode("utf-8")
    counts = Counter()
    for token in doc["tokens"]:
        form = buf[token["start"] : token["end"]].decode("utf-8")
        check(token["text"] == form, "CLI token offset mismatch")
        if token.get("segments") and LETTERS.search(form) and MARKS.search(form):
            check(
                "".join(token["segments"]) == form,
                "CLI split did not preserve the source spelling",
            )
            counts["pointed_splits"] += 1
        counts["tokens"] += 1
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("patched", type=Path)
    parser.add_argument("cli", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    base, patched = args.baseline.resolve(), args.patched.resolve()
    model, biblical = Path("modern.gguf"), Path("released.gguf")
    card = read(V3.parents[3] / "examples/wasm-nlp/models.json")["he"]
    check(
        digest(model) == card["sha256"]
        and digest(biblical) == read(DOCS / "pack.json")["sha256"],
        "wrong Hebrew model input",
    )
    check(
        gguf.GGUFReader(model).get_field("pos.sha256").contents() == PARENT,
        "unexpected general Hebrew POS training digest",
    )
    source = read(Path("he.transfer-source.json"))["panels"]
    bare = prepare(Path("he.transfer-shaarei-bare.jsonl"), source["shaarei-bare"])
    marked = prepare(
        Path("he.transfer-shaarei-pointed.jsonl"), source["shaarei-pointed"]
    )
    check(
        all(
            [unpoint(w) for w in m[1]] == b[1]
            for b, m in zip(bare, marked, strict=True)
        ),
        "transfer spellings differ beyond Hebrew marks",
    )
    raw, pointed = payload(bare), payload(marked)
    gold = [r[2] for r in bare]
    original = predict(base, model, "he", pointed, gold)[0]
    corrected = predict(patched, model, "he", pointed, gold)[0]
    reference = predict(base, model, "he", raw, gold)[0]
    check(
        corrected == reference, "pointed POS differs from the original bare decisions"
    )
    # Both diagnostics use the native POS vectors and measure an identical execution path.
    expected = run(base, model, raw)
    check(run(patched, model, raw) == expected, "bare audit logits changed")
    check(
        run(patched, model, pointed) == expected,
        "marked default does not reproduce bare logits",
    )

    spec = read(MANIFEST)["iahlt-knesset"]
    knesset = dataset(read_pinned(Path("data"), spec["splits"]["test"])[".conllu"])[0]
    prose = "".join(" ".join(map(unpoint, s.forms)) + "\n" for s in knesset).encode()
    check(
        run(base, model, prose, "--audit") == run(patched, model, prose, "--audit"),
        "bare modern POS, dependency or entity output changed",
    )

    pins = read(DOCS / "source.json")["partitions"]
    old_rows = [
        r
        for key in ("dev", "jonah", "esther")
        for r in prepare(Path(f"he.clitics-{key}.jsonl"), pins[key])
    ]
    biblical_input = payload(old_rows, 2)
    check(
        run(base, biblical, biblical_input, "--audit")
        == run(patched, biblical, biblical_input, "--audit"),
        "pointed Biblical output changed",
    )

    part_check = spans(patched, model, marked)
    check(part_check["split_words"] > 0, "no marked splits exercised")
    examples = " ".join(marked[0][1]) + "׃ " + " ".join(marked[1][1]) + " — abc"
    cli_result = tracked_cli(args.cli.resolve(), model, examples)
    check(cli_result.get("pointed_splits", 0) > 0, "no marked CLI splits exercised")
    rate = compare(gold, original, corrected)
    report = dict(
        model=card["sha256"],
        pos_checkpoint=PARENT,
        baseline_sha256=digest(base),
        patched_sha256=digest(patched),
        shaarei=rate,
        identical_bare_logits=True,
        identical_pointed_and_bare_logits=True,
        identical_knesset_bare_audit=dict(
            sentences=len(knesset), words=sum(len(r.forms) for r in knesset)
        ),
        identical_biblical_pointed_audit=dict(
            verses=len(old_rows), words=sum(len(r[2]) for r in old_rows)
        ),
        component_spans=part_check,
        cli=cli_result,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
