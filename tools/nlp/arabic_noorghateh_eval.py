"""Score literal Arabic clitic spans on the public NoorGhateh sample."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import unicodedata
from urllib.request import urlretrieve
from xml.etree import ElementTree

from arabic_split_choice import BINARY, MODELS, ROOT, screen
from cheikho_clitic_projection import trace_rows
from eval_spans import Sentence, align
from report_refinement import check, digest, read

SOURCE = "https://zenodo.org/api/records/18138582/files/NoorGhateh_wordsxml.xml/content"
SHA = "16b696705414824b230225d51b48b1e36fbbe7fcc9b7843150e65a3e41a5cadd"
FOLIO_SHA = "58b34467a95d9eb52b810881615b8b043f402c0cf409b33429e9ac99172e5837"
FOLIO_ID = "0676IbnHasanMuhaqqiqHilli.SharaicIslam.Shia000057Vols-ara1"
COARSE = {pos: tag for tag, parts in {
    "nominal": ("NOUN", "PROPN", "ADJ", "PRON", "NUM", "ADV"),
    "verbal": ("VERB", "AUX"),
    "particle": ("ADP", "CCONJ", "SCONJ", "PART", "DET"),
}.items() for pos in parts}
ANNOTATED = {"اسم": "nominal", "فعل": "verbal", "حرف": "particle"}
CHUNK = 32


def load(path):
    check(digest(path) == SHA, "wrong NoorGhateh XML source")
    rows = []
    errors = Counter()
    for element in ElementTree.parse(path).getroot().findall("item"):
        form = element.attrib["NoorWords"]
        slices = [part.attrib["Slice"] for part in element.findall("word")]
        tags = [ANNOTATED[part.attrib["Pos"]] for part in element.findall("word")]
        parts = None
        if not slices:
            errors["no_parsed_annotation"] += 1
        elif "".join(slices) != form:
            errors["spelling_difference"] += 1
        else:
            parts = list(zip(slices, tags, strict=True))
        rows.append((form, parts))
    check(len(rows) == 313, "source sample size changed")
    return rows, errors


def score(chunks, traces, excluded=()):
    counts = Counter()
    for i, (chunk, trace) in enumerate(zip(chunks, traces, strict=True)):
        if i in excluded:
            continue
        forms = [form for form, _ in chunk]
        text = " ".join(forms)
        spans = align(text, forms)
        for (_, gold), span in zip(chunk, spans, strict=True):
            if gold is None:
                continue
            counts["scored_words"] += 1
            counts["gold_split_words"] += len(gold) > 1
            counts["gold_components"] += len(gold)
            token = trace.get(span)
            if token is None:
                continue
            if token.literal:
                predicted = [(word, COARSE.get(tag)) for word, tag in token.components]
            else:
                predicted = [(text.encode()[span[0]:span[1]].decode(), COARSE.get(token.tag))]
            counts["predicted_split_words"] += len(predicted) > 1
            counts["predicted_components"] += len(predicted)
            counts["whole_boundary_correct"] += [word for word, _ in predicted] == [word for word, _ in gold]
            counts["whole_coarse_correct"] += predicted == gold

            def component_spans(sequence):
                offset = 0
                spans = {}
                for word, tag in sequence:
                    end = offset + len(word.encode())
                    spans[offset, end] = tag
                    offset = end
                return spans

            predicted_spans = component_spans(predicted)
            gold_spans = component_spans(gold)
            shared = predicted_spans.keys() & gold_spans.keys()
            counts["component_boundaries_correct"] += len(shared)
            counts["component_coarse_correct"] += sum(predicted_spans[s] == gold_spans[s] for s in shared)
    total = counts["gold_components"] + counts["predicted_components"]
    return dict(counts, component_boundary_f1=2 * counts["component_boundaries_correct"] / total if total else None,
                component_coarse_f1=2 * counts["component_coarse_correct"] / total if total else None)


def witness_overlap(path, sample):
    check(digest(path) == FOLIO_SHA, "wrong CrispFolio OpenITI witness")
    translation = str.maketrans("آأإٱىیک", "ااااييك")

    def tokens(text):
        text = "".join(c for c in unicodedata.normalize("NFC", text)
                       if not unicodedata.combining(c) and c != "ـ")
        return re.findall(r"[ء-ي]+", text.translate(translation))

    body = path.read_text(encoding="utf-8").split("#META#Header#End#", 1)[1]
    witness = tokens(body)
    forms = [tokens(form) for form, _ in sample]
    check(all(len(form) == 1 for form in forms), "unexpected normalized NoorGhateh word")
    words = [form[0] for form in forms]
    results = {}
    for length in (5, 8, 12):
        queries = [tuple(words[i:i + length]) for i in range(len(words) - length + 1)]
        wanted = set(queries)
        counts = Counter(key for i in range(len(witness) - length + 1)
                         if (key := tuple(witness[i:i + length])) in wanted)
        matches = [i for i, query in enumerate(queries) if counts[query]]
        coverage = {offset for i in matches for offset in range(i, i + length)}
        results[length] = dict(windows=len(queries), matched=len(matches), covered_words=len(coverage),
                               unique=sum(counts[queries[i]] == 1 for i in matches))
    return dict(witness=FOLIO_ID, sha256=FOLIO_SHA, windows=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--folio-witness", type=Path)
    args = parser.parse_args()
    words, omitted = load(args.xml)
    variants = read(ROOT / "examples/wasm-nlp/variants.json")
    spec = variants["ar-tafsir-encoder"]
    model = Path("baseline/ar-contextual.gguf")
    if not model.exists():
        urlretrieve(spec["url"], model)
    check(digest(model) == spec["sha256"], "wrong Arabic contextual model")
    release = read(ROOT / "examples/wasm-nlp/models.json")["ar"]
    check(digest(MODELS["released"]) == release["sha256"], "wrong released Arabic model")
    chunks = [words[i:i + CHUNK] for i in range(0, len(words), CHUNK)]
    sentences = [Sentence([form for form, _ in chunk], [], None, None, "noorghateh") for chunk in chunks]
    excluded, overlap = screen(sentences, {"train", "dev"})
    texts = [" ".join(row.forms) for row in sentences]
    report = dict(source=SOURCE, source_sha256=SHA, words=len(words), omitted=dict(omitted),
                  chunks=len(chunks), chunk_size=CHUNK, overlap=overlap, models={})
    for name, path in (("general", MODELS["released"]), ("contextual", model)):
        traces = trace_rows(BINARY, path, texts, raw=True)
        report["models"][name] = dict(sha256=digest(path), all=score(chunks, traces),
                                      screened=score(chunks, traces, excluded))
    if args.folio_witness is not None:
        report["folio_overlap"] = witness_overlap(args.folio_witness, words)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
