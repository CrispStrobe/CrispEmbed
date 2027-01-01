"""Score native Arabic clitics on the QCRI WikiNews evaluation release."""

import argparse
from collections import Counter
import json
from pathlib import Path
from urllib.request import urlretrieve

from arabic_split_choice import BINARY, MODELS, ROOT, screen
from cheikho_clitic_projection import trace_rows
from eval_spans import Sentence, align
from report_refinement import check, digest, read

SOURCE = "https://raw.githubusercontent.com/kdarwish/Farasa/d1fa27050cee4af81b47b6f39ac671cefb22e049/WikiNews.pos.ref"
SHA = "49e91338219d395ec2cd538fe21c071f45239079fdf15eae18d8aa3b5a7d429b"
TAGS = {
    "NOUN": {"NOUN", "PROPN"}, "ADJ": {"ADJ"}, "V": {"VERB", "AUX"}, "PREP": {"ADP"},
    "DET": {"DET"}, "PRON": {"PRON"}, "CONJ": {"CCONJ", "SCONJ"}, "PART": {"PART"},
    "FUT_PART": {"PART", "AUX"}, "NUM": {"NUM"}, "ADV": {"ADV"},
}
INFLECTION = {"NSUFF", "CASE"}


def load(path):
    check(digest(path) == SHA, "wrong QCRI WikiNews reference")
    records = path.read_text(encoding="utf-8").splitlines()
    check(len(records) == 18301 and records[0] == "refTok(Farasa)\trefPOS(Farasa)",
          "unexpected WikiNews schema")
    groups, group, counts = [], [], Counter()
    for line in records[1:]:
        split, labels = line.split("\t")
        pieces, tags = split.split("+"), labels.split("+")
        whole = "".join(pieces) or split
        gold = []
        if not all(pieces) or len(pieces) != len(tags):
            counts["incompatible_split"] += 1
        elif any(tag not in TAGS and tag not in INFLECTION for tag in tags):
            counts["outside_projection"] += 1
        else:
            for piece, tag in zip(pieces, tags, strict=True):
                if tag in INFLECTION and gold:
                    previous, previous_tag = gold[-1]
                    gold[-1] = (previous + piece, previous_tag)
                else:
                    gold.append((piece, tag))
            if any(tag in INFLECTION for _, tag in gold):
                counts["leading_inflection"] += 1
                gold = []
        group.append((whole, gold))
        if whole in {".", "؟", "!", "#"} or len(group) >= 48:
            groups.append(group)
            group = []
    if group:
        groups.append(group)
    return groups, counts


def component_offsets(surface_start, components):
    offsets = {}
    start = surface_start
    for form, tag in components:
        end = start + len(form.encode())
        offsets[start, end] = tag
        start = end
    return offsets


def evaluate(groups, texts, raw, excluded):
    counts = Counter()
    for i, (group, text, trace) in enumerate(zip(groups, texts, raw, strict=True)):
        if i in excluded:
            continue
        forms = [form for form, _ in group]
        spans = align(text, forms)
        check(spans is not None, "unable to align reconstructed WikiNews references")
        encoded = text.encode()
        prediction = {}
        for (start, end), token in trace.items():
            parts = token.components if token.literal else [(encoded[start:end].decode(), token.tag)]
            prediction.update(component_offsets(start, parts))
        for (start, end), (_, components) in zip(spans, group, strict=True):
            if not components:
                continue
            reference = component_offsets(start, components)
            found = {span: prediction[span] for span in offsets_between(prediction, start, end)}
            aligned = found.keys() & reference.keys()
            tagged = sum(found[span] in TAGS[reference[span]] for span in aligned)
            counts.update(words=1, split_words=len(reference) > 1, predicted_split_words=len(found) > 1,
                          gold_components=len(reference), predicted_components=len(found),
                          boundary_hits=len(aligned), tag_hits=tagged,
                          words_with_correct_boundaries=found.keys() == reference.keys(),
                          words_with_correct_tags=found.keys() == reference.keys() and tagged == len(reference))
    total = counts["gold_components"] + counts["predicted_components"]
    return dict(counts, boundary_f1=2 * counts["boundary_hits"] / total,
                span_and_tag_f1=2 * counts["tag_hits"] / total)


def offsets_between(prediction, start, end):
    return (span for span in prediction if start <= span[0] < span[1] <= end)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    groups, omitted = load(args.reference)
    forms = [[form for form, _ in group] for group in groups]
    texts = [" ".join(words) for words in forms]
    excluded, overlap = screen([Sentence(words, [], None, None, "wikinews") for words in forms], {"train", "dev"})
    spec = read(ROOT / "examples/wasm-nlp/variants.json")["ar-tafsir-encoder"]
    contextual = Path("baseline/ar-contextual.gguf")
    if not contextual.exists():
        urlretrieve(spec["url"], contextual)
    release = read(ROOT / "examples/wasm-nlp/models.json")["ar"]
    report = dict(source=SOURCE, source_sha256=SHA, words=sum(map(len, groups)), groups=len(groups),
                  omitted=dict(omitted), overlap=overlap, models={})
    for name, path, sha in (("general", MODELS["released"], release["sha256"]),
                            ("contextual", contextual, spec["sha256"])):
        check(digest(path) == sha, f"wrong {name} Arabic model")
        traces = trace_rows(BINARY, path, texts, raw=True)
        report["models"][name] = dict(sha256=sha, all=evaluate(groups, texts, traces, set()),
                                      screened=evaluate(groups, texts, traces, excluded))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
